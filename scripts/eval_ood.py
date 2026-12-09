"""
Evaluate a trained IsaacLab locomotion policy under conditions it never saw in training (out-of-distribution, OOD).

One process = one checkpoint x one condition, because a new terrain needs a new simulation. Each of `num_envs` robots
runs ONE episode (20 s, 1000 policy steps) from the same reset, with the deterministic policy (as in
play_isaaclab.py). Only that first episode counts: a robot that falls is reset by IsaacLab, and its later steps are
ignored. One JSON line per run is appended to --out.

Conditions for the velocity tasks (see CONDITIONS below). The G1 rough task trains on 6 terrain types (stairs up to
0.23 m, boxes up to 0.20 m, rough ground, slopes up to 0.4), with friction 0.8/0.6, no pushes, no added mass,
nominal PD gains, and commands of 0-1 m/s forward, no sideways, +-1 rad/s yaw. Every OOD condition changes exactly one
of these and keeps the observation space, so the same policy runs unchanged. `train` is the in-distribution
reference: the training terrains, with the terrain curriculum off (robots spread over all difficulty levels).

Metrics per run (means over robots, first episode only):
  fall_rate    robots terminated by torso contact before the 20 s timeout
  return_mean  episode return (IsaacLab's reward, the same one used in training)
  lin_err      |commanded - actual| planar base velocity (m/s), over the steps the robot is up
  yaw_err      |commanded - actual| yaw rate (rad/s), over the same steps

usage: python scripts/eval_ood.py --run_dir results/<member>/<method>/<task>/<seedX_time> \
           --checkpoint_path models/.../<seedX-time>/step48829 --condition stairs_tall \
           [--label 1_wide_critic] [--num_envs 1024] [--seed 0] [--out results/ood/eval.jsonl]
`run_dir` holds the run's config.yaml (the agent is rebuilt from it). Batch driver: scripts/run_ood.sh.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import argparse
import json
import random
import sys
import time
from typing import Any, Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for `flash_rl`

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from flash_rl.agents import create_agent
from flash_rl.envs.isaaclab import make_isaaclab_env


# --------------------------------------------------------------------------------------------------------------------
# Conditions. Each takes the parsed IsaacLab env config and changes it in place. They run after Isaac Sim has started,
# so they may import isaaclab.
# --------------------------------------------------------------------------------------------------------------------
def _eval_terrain(cfg: Any, seed: int) -> None:
    """Terrain curriculum off: robots start anywhere on the grid, and each tile gets a random difficulty."""
    if getattr(cfg, "curriculum", None) is not None and hasattr(cfg.curriculum, "terrain_levels"):
        cfg.curriculum.terrain_levels = None
    terrain = cfg.scene.terrain
    terrain.max_init_terrain_level = None
    if terrain.terrain_generator is not None:
        terrain.terrain_generator.curriculum = False
        terrain.terrain_generator.seed = seed  # the same terrain for every policy


def _set_terrains(cfg: Any, sub_terrains: dict) -> None:
    assert cfg.scene.terrain.terrain_generator is not None, "this condition needs a generated (rough) terrain"
    cfg.scene.terrain.terrain_generator.sub_terrains = sub_terrains


def stairs_tall(cfg: Any) -> None:
    """Stairs of 0.24-0.30 m steps, up and down (training: 0.05-0.23 m)."""
    import isaaclab.terrains as tg

    kw = dict(proportion=0.5, step_height_range=(0.24, 0.30), step_width=0.3, platform_width=3.0, border_width=1.0)
    _set_terrains(
        cfg,
        {
            "stairs": tg.MeshPyramidStairsTerrainCfg(holes=False, **kw),
            "stairs_inv": tg.MeshInvertedPyramidStairsTerrainCfg(holes=False, **kw),
        },
    )


def slopes_steep(cfg: Any) -> None:
    """Slopes of 0.45-0.60 (rise/run), up and down (training: 0-0.4)."""
    import isaaclab.terrains as tg

    kw = dict(proportion=0.5, slope_range=(0.45, 0.60), platform_width=2.0, border_width=0.25)
    _set_terrains(
        cfg,
        {"slope": tg.HfPyramidSlopedTerrainCfg(**kw), "slope_inv": tg.HfInvertedPyramidSlopedTerrainCfg(**kw)},
    )


def waves(cfg: Any) -> None:
    """Rolling waves, 0.05-0.20 m amplitude: a terrain type not in training."""
    import isaaclab.terrains as tg

    wave = tg.HfWaveTerrainCfg(proportion=1.0, amplitude_range=(0.05, 0.20), num_waves=4, border_width=0.25)
    _set_terrains(cfg, {"waves": wave})


def obstacles(cfg: Any) -> None:
    """Scattered blocks 0.25-0.75 m wide, 0.05-0.20 m high, with flat ground between: a type not in training."""
    import isaaclab.terrains as tg

    _set_terrains(
        cfg,
        {
            "obstacles": tg.HfDiscreteObstaclesTerrainCfg(
                proportion=1.0,
                obstacle_height_mode="choice",
                obstacle_width_range=(0.25, 0.75),
                obstacle_height_range=(0.05, 0.20),
                num_obstacles=40,
                platform_width=2.0,
                border_width=0.25,
            )
        },
    )


def friction_low(cfg: Any) -> None:
    """Foot friction 0.4 static / 0.3 dynamic (training: 0.8 / 0.6)."""
    cfg.events.physics_material.params["static_friction_range"] = (0.4, 0.4)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.3, 0.3)


def payload(cfg: Any) -> None:
    """+5 kg on the torso (training: no added mass)."""
    import isaaclab.envs.mdp as mdp
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    body = cfg.scene.height_scanner.prim_path.rsplit("/", 1)[-1] if cfg.scene.height_scanner is not None else "base"
    cfg.events.add_base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=body),
            "mass_distribution_params": (5.0, 5.0),
            "operation": "add",
        },
    )


def pushes(cfg: Any) -> None:
    """Random velocity kicks of up to 0.5 m/s every 4-6 s (training: none)."""
    import isaaclab.envs.mdp as mdp
    from isaaclab.managers import EventTermCfg

    cfg.events.push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 6.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


def weak_motors(cfg: Any) -> None:
    """Joint PD stiffness and damping x0.8 (training: nominal)."""
    import isaaclab.envs.mdp as mdp
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    cfg.events.actuator_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 0.8),
            "damping_distribution_params": (0.8, 0.8),
            "operation": "scale",
            "distribution": "uniform",
        },
    )


def fast(cfg: Any) -> None:
    """Forward speed commands of 1.0-1.5 m/s (training: 0-1.0)."""
    cfg.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.5)


def sideways(cfg: Any) -> None:
    """Sideways speed commands of -0.5 to 0.5 m/s (training: 0)."""
    cfg.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)


CONDITIONS: dict[str, Callable[[Any], None]] = {
    "train": lambda cfg: None,
    "stairs_tall": stairs_tall,
    "slopes_steep": slopes_steep,
    "waves": waves,
    "obstacles": obstacles,
    "friction_low": friction_low,
    "payload": payload,
    "pushes": pushes,
    "weak_motors": weak_motors,
    "fast": fast,
    "sideways": sideways,
}


def build_cfg(run_dir: str) -> Any:
    """The current default config with the run's saved agent settings on top, set up for acting only."""
    saved = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    OmegaConf.register_new_resolver("eval", lambda s: eval(s), replace=True)
    hydra.initialize(version_base=None, config_path="../configs")
    cfg = hydra.compose(
        config_name="flashSAC_base",
        overrides=["env=isaaclab", f"env.env_name={saved.env.env_name}", "agent=flashSAC", f"seed={saved.seed}"],
    )
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    # Older runs lack newer keys; those keep their defaults, which reproduce the older behaviour.
    cfg.agent = OmegaConf.merge(cfg.agent, saved.agent)
    cfg.env = OmegaConf.merge(cfg.env, saved.env)
    # Acting only: a small replay buffer (it is never filled) and the plain uniform sampler. `use_compile` stays as the
    # run had it: a checkpoint saved from a compiled network names its weights `_orig_mod.*` and loads only into one.
    cfg.agent.sampler = "uniform"
    cfg.agent.buffer_max_length = 10_000
    cfg.agent.buffer_min_length = 1_000
    return cfg


def evaluate(args: argparse.Namespace) -> dict:
    cfg = build_cfg(args.run_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    condition = CONDITIONS[args.condition]

    def hook(env_cfg: Any) -> None:
        if env_cfg.scene.terrain.terrain_generator is not None:
            _eval_terrain(env_cfg, args.seed)
        condition(env_cfg)

    privileged = bool(cfg.env.get("privileged_critic", False)) or bool(cfg.agent.get("asymmetric_observation", False))
    env = make_isaaclab_env(
        env_name=cfg.env.env_name,
        num_envs=args.num_envs,
        seed=args.seed,
        headless=True,
        privileged_critic=privileged,
        env_cfg_hook=hook,
    )
    _, env_info = env.reset(random_start_init=False)
    agent = create_agent(
        observation_space=env.observation_space, action_space=env.action_space, env_info=env_info, cfg=cfg.agent
    )
    agent.load(args.checkpoint_path)

    un = env.envs.unwrapped
    robot = un.scene["robot"]
    n = args.num_envs
    steps = int(env.max_episode_steps)
    alive = np.ones(n, dtype=bool)  # still in its first episode
    fell = np.zeros(n, dtype=bool)
    ret = np.zeros(n)
    lin_err_sum = np.zeros(n)
    yaw_err_sum = np.zeros(n)
    up_steps = np.zeros(n)

    t0 = time.time()
    observations, _ = env.reset(random_start_init=False)
    prev_transition = {"next_observation": observations}
    for _ in range(steps):
        # tracking error of the state the action is chosen in
        cmd = un.command_manager.get_command("base_velocity")
        lin = torch.linalg.norm(cmd[:, :2] - robot.data.root_lin_vel_b[:, :2], dim=-1).cpu().numpy()
        yaw = torch.abs(cmd[:, 2] - robot.data.root_ang_vel_b[:, 2]).cpu().numpy()
        lin_err_sum += np.where(alive, lin, 0.0)
        yaw_err_sum += np.where(alive, yaw, 0.0)
        up_steps += alive

        actions = np.array(agent.sample_actions(interaction_step=0, prev_transition=prev_transition, training=False))
        observations, rewards, terminateds, truncateds, _ = env.step(actions)
        ret += np.where(alive, rewards, 0.0)
        done = np.logical_or(terminateds, truncateds)
        fell |= alive & terminateds.astype(bool) & ~truncateds.astype(bool)
        alive &= ~done
        prev_transition = {"next_observation": observations}
        if not alive.any():
            break

    result = {
        "label": args.label,
        "task": cfg.env.env_name,
        "condition": args.condition,
        "run_dir": os.path.normpath(args.run_dir),
        "checkpoint_path": os.path.normpath(args.checkpoint_path),
        "train_seed": int(cfg.seed),
        "eval_seed": args.seed,
        "num_envs": n,
        "fall_rate": float(fell.mean()),
        "return_mean": float(ret.mean()),
        "return_sd": float(ret.std()),
        "lin_err": float((lin_err_sum / np.maximum(up_steps, 1)).mean()),
        "yaw_err": float((yaw_err_sum / np.maximum(up_steps, 1)).mean()),
        "still_running": int(alive.sum()),  # should be 0: every robot reaches its timeout or falls
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result))
    env.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="results/<member>/<method>/<task>/<run>/ with config.yaml")
    parser.add_argument("--checkpoint_path", required=True, help="checkpoint folder (actor.pt, critic.pt, ...)")
    parser.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    parser.add_argument("--label", default=None, help="method name in the output; default: the run's exp_name")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0, help="eval seed: terrain, commands and resets")
    parser.add_argument("--out", default="results/ood/eval.jsonl")
    args = parser.parse_args()
    if args.label is None:
        args.label = str(OmegaConf.load(os.path.join(args.run_dir, "config.yaml")).exp_name)
    evaluate(args)
