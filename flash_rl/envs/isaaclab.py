import copy
from typing import Any, Callable, Optional, Union, cast

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import VectorEnv
from gymnasium.vector.utils import batch_space

from ..types import F32NDArray, NDArray

# NOTE: There is no way to get the action bounds from the env, so we hardcode them here following FastTD3
ACTION_BOUNDS = {
    "Isaac-Repose-Cube-Shadow-Direct-v0": 1.0,
    "Isaac-Repose-Cube-Allegro-Direct-v0": 1.0,
    "Isaac-Velocity-Flat-G1-v0": 1.0,
    "Isaac-Velocity-Rough-G1-v0": 1.0,
    "Isaac-Velocity-Flat-H1-v0": 1.0,
    "Isaac-Velocity-Rough-H1-v0": 1.0,
    "Isaac-Lift-Cube-Franka-v0": 3.0,
    "Isaac-Open-Drawer-Franka-v0": 3.0,
    "Isaac-Velocity-Flat-Anymal-C-v0": 1.0,
    "Isaac-Velocity-Rough-Anymal-C-v0": 1.0,
    "Isaac-Velocity-Flat-Anymal-D-v0": 1.0,
    "Isaac-Velocity-Rough-Anymal-D-v0": 1.0,
}


def recursive_to_numpy(
    data: Union[torch.Tensor, dict[str, Any], list[Any], tuple[Any, ...], NDArray],
) -> Union[NDArray, dict[str, Any], list[Any], tuple[Any, ...]]:
    if isinstance(data, torch.Tensor):
        return data.cpu().numpy()
    elif isinstance(data, dict):
        return {k: recursive_to_numpy(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(recursive_to_numpy(v) for v in data)
    else:
        return data


def add_privileged_critic_group(env_cfg: Any) -> None:
    """
    Add a `critic` observation group to a manager-based IsaacLab env config: a copy of the `policy` group with
    observation noise turned off (IsaacLab corrupts the policy observations, e.g. joint velocities and height scan).

    The env then returns [policy obs, critic obs]. With `agent.asymmetric_observation=true` the actor reads only the
    noisy policy part and the critic reads both, so the trained policy needs nothing extra at deployment.
    """
    observations = env_cfg.observations
    if getattr(observations, "critic", None) is not None:
        raise ValueError("The env config already has a `critic` observation group.")
    critic = copy.deepcopy(observations.policy)
    critic.enable_corruption = False
    observations.critic = critic


class IsaacLabVectorEnv(
    VectorEnv[Union[torch.Tensor, F32NDArray], Union[torch.Tensor, F32NDArray], Union[torch.Tensor, F32NDArray]]
):
    """
    Gymnasium "SyncVectorEnv" implementation for IsaacLab environments.

    As all jax-based env does, IsaacLab does not internally store the 'state' of the env.

    Args:
        env_name (str): The environment name registered in IsaacLab.
        num_envs (int): The number of parallel environments. This is only used if the env argument is a string
        device (str):
        seed (int):
        action_bounds (float):
        to_numpy (bool): If True, will convert all outputs from jnp.ndarray to np.array.
        video_dir (str): If given, the first `video_length` steps are recorded to an mp4 file in this directory.
            Works headless (off-screen rendering).
        video_length (int): Number of steps to record.
        follow_robot (bool): If True, the camera follows the robot of the first environment.
        privileged_critic (bool): If True, add a noise-free `critic` observation group (see
            `add_privileged_critic_group`). Use together with `agent.asymmetric_observation=true`.
        env_cfg_hook (callable): Optional. Called with the parsed env config before the env is made, to change it
            (e.g. held-out terrain or dynamics in scripts/eval_ood.py). None leaves the config as registered.
    """

    def __init__(
        self,
        env_name: str,
        num_envs: int,
        seed: int,
        device: str,
        action_bounds: float,
        to_numpy: bool = True,
        headless: bool = True,
        video_dir: Optional[str] = None,
        video_length: int = 500,
        follow_robot: bool = False,
        privileged_critic: bool = False,
        env_cfg_hook: Optional[Callable[[Any], None]] = None,
    ):
        from isaaclab.app import AppLauncher

        record_video = video_dir is not None
        app_launcher = AppLauncher(headless=headless, device=device, enable_cameras=record_video or not headless)
        self.simulation_app = app_launcher.app

        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        env_cfg = parse_env_cfg(
            env_name,
            device=device,
            num_envs=num_envs,
        )
        if privileged_critic:
            add_privileged_critic_group(env_cfg)
        env_cfg.seed = seed
        # Debug-visualization markers (e.g. the velocity-command arrows) only appear in rendered frames, and creating
        # their materials can hang on headless servers. Skip them unless a video is recorded.
        commands_cfg = getattr(env_cfg, "commands", None)  # direct-workflow envs have no command manager
        if headless and not record_video and commands_cfg is not None:
            for term_cfg in vars(commands_cfg).values():
                if hasattr(term_cfg, "debug_vis"):
                    term_cfg.debug_vis = False
        self.seed = seed
        self.device = device
        if follow_robot:
            env_cfg.viewer.origin_type = "asset_root"
            env_cfg.viewer.asset_name = "robot"
            env_cfg.viewer.env_index = 0
        if env_cfg_hook is not None:
            env_cfg_hook(env_cfg)
        self.envs = gym.make(env_name, cfg=env_cfg, render_mode="rgb_array" if record_video else None)

        self._video_recorder: Optional[Any] = None
        if video_dir is not None:
            self._video_recorder = gym.wrappers.RecordVideo(
                self.envs,
                video_folder=video_dir,
                step_trigger=lambda step: step == 0,
                video_length=video_length,
                disable_logger=True,
            )
            self.envs = self._video_recorder

        self.num_envs = cast(Any, self.envs.unwrapped).num_envs
        self.max_episode_steps = cast(Any, self.envs.unwrapped).max_episode_length
        self.to_numpy = to_numpy

        # Get observation/action spaces
        # NOTE: Action range: [-1, 1] * action_bounds (https://github.com/google-deepmind/mujoco_playground/issues/19)
        self.obs_size = cast(Any, self.envs.unwrapped).single_observation_space["policy"].shape
        # NOTE: `"critic" in <gym.spaces.Dict>` asks whether the string is a sample of the space, which is always
        # False, so check the keys. The critic group is used only when it was requested: tasks that ship their own
        # critic group keep their previous (symmetric) behavior.
        self.asymmetric_obs = (
            privileged_critic and "critic" in cast(Any, self.envs.unwrapped).single_observation_space.spaces
        )
        if self.asymmetric_obs:
            # NOTE: Env will treat concatenate actor & critic states as the observation,
            # but will give 'actual' observation size in the info.
            self.critic_obs_size = cast(Any, self.envs.unwrapped).single_observation_space["critic"].shape
            # NOTE: setting to [0, 0] since we only need the shape and dtype.
            # The sizes are shape tuples: add their last dimensions (concatenating the tuples gives a 2-D shape).
            self.single_observation_space = gym.spaces.Box(
                low=0.0, high=0.0, shape=(self.obs_size[-1] + self.critic_obs_size[-1],), dtype=np.float32
            )
            self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        else:
            self.critic_obs_size = 0
            self.single_observation_space = gym.spaces.Box(low=0.0, high=0.0, shape=self.obs_size, dtype=np.float32)
            self.observation_space = batch_space(self.single_observation_space, self.num_envs)

        self.action_bounds = action_bounds
        self.action_size = cast(Any, self.envs.unwrapped).single_action_space.shape
        self.single_action_space = gym.spaces.Box(
            low=-1.0 * self.action_bounds, high=1.0 * self.action_bounds, shape=self.action_size, dtype=np.float32
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        random_start_init: bool = True,
    ) -> tuple[Union[torch.Tensor, F32NDArray], dict[str, Any]]:
        obs_dict, infos = self.envs.reset()
        obs = obs_dict["policy"]
        if self.asymmetric_obs:
            critic_obs = obs_dict["critic"]
            obs = torch.cat((obs, critic_obs), dim=-1)
        else:
            critic_obs = None
        # NOTE: decorrelate episode horizons like RSL‑RL
        # In IsaacLab, `dones` is computed as follows:
        # `time_out = self.episode_length_buf >= self.max_episode_length - 1`
        # While training, this code spreads out the resets to avoid spikes
        # when many environments reset at a similar time.
        if random_start_init:
            # step in current episode (per env)
            cast(Any, self.envs.unwrapped).episode_length_buf = torch.randint_like(
                cast(Any, self.envs.unwrapped).episode_length_buf, high=int(self.max_episode_steps)
            )
        if self.to_numpy:
            obs = obs.cpu().numpy()
            infos = recursive_to_numpy(infos)  # type: ignore
        infos.update({"actor_observation_size": self.obs_size, "asymmetric_obs": self.asymmetric_obs})
        return obs, infos

    def step(self, actions: Union[torch.Tensor, F32NDArray]) -> tuple[
        Union[torch.Tensor, F32NDArray],
        Union[torch.Tensor, F32NDArray],
        Union[torch.Tensor, F32NDArray],
        Union[torch.Tensor, F32NDArray],
        dict[str, Any],
    ]:
        if isinstance(actions, torch.Tensor):
            torch_actions = actions.to(self.device)
        else:
            torch_actions = torch.from_numpy(actions).to(self.device)

        if self.action_bounds is not None:
            torch_actions = torch.clamp(torch_actions, -1.0, 1.0) * self.action_bounds
        obs_dict, rew, terminations, truncations, infos = cast(Any, self.envs.step(torch_actions))
        obs = obs_dict["policy"]
        if self.asymmetric_obs:
            critic_obs = obs_dict["critic"]
            obs = torch.cat((obs, critic_obs), dim=-1)
        else:
            critic_obs = None
        infos = {"time_outs": truncations, "observations": {"critic": critic_obs}}
        # NOTE: There's really no way to get the raw observations from IsaacLab
        # We just use the 'reset_obs' as next_obs, unfortunately.
        # See https://github.com/isaac-sim/IsaacLab/issues/1362
        infos["final_obs"] = obs

        if self.to_numpy:
            obs = obs.cpu().numpy()
            rew = rew.cpu().numpy()
            terminations = terminations.cpu().numpy()
            truncations = truncations.cpu().numpy()
            infos = recursive_to_numpy(infos)
        return obs, rew, terminations, truncations, infos

    def close(self, **kwargs: Any) -> None:
        # self.envs.close(**kwargs)
        # self.simulation_app.close()
        return

    def render(self) -> None:
        raise NotImplementedError("We don't support rendering for IsaacLab environments")

    def finish_video(self) -> None:
        """Write the video file if it is still being recorded (fewer than `video_length` steps were taken)."""
        if self._video_recorder is not None and self._video_recorder.recording:
            self._video_recorder.stop_recording()


def make_isaaclab_env(
    env_name: str,
    num_envs: int,
    seed: int,
    headless: bool = True,
    video_dir: Optional[str] = None,
    video_length: int = 500,
    follow_robot: bool = False,
    privileged_critic: bool = False,
    env_cfg_hook: Optional[Callable[[Any], None]] = None,
) -> IsaacLabVectorEnv:
    if env_name not in ACTION_BOUNDS:
        print(f"Action bounds not defined for {env_name}; using default value 1.0.")
    action_bounds = ACTION_BOUNDS.get(env_name, 1.0)
    env = IsaacLabVectorEnv(
        env_name=env_name,
        num_envs=num_envs,
        seed=seed,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        action_bounds=action_bounds,
        to_numpy=True,
        headless=headless,
        video_dir=video_dir,
        video_length=video_length,
        follow_robot=follow_robot,
        privileged_critic=privileged_critic,
        env_cfg_hook=env_cfg_hook,
    )
    return env
