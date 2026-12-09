#!/bin/bash
# Demo combo (crossq_1q_w360_asym) on ANYmal-C/D rough, 3 seeds, seed by seed. Self-stopping: the instance shuts
# down when the job ends, on OOM, or at the 8-hour safety stop set outside this script.
cd ~/16831FinalProject
export PATH="$HOME/.local/bin:$PATH" OMNI_KIT_ACCEPT_EULA=YES
command -v uv >/dev/null || { echo "uv not found" >> stdout_logs/sweep_anymal.log; sudo shutdown -h +2; exit 1; }
exp=crossq_1q_w360_asym
LOG=stdout_logs/sweep_anymal.log
mkdir -p stdout_logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 60 > stdout_logs/nvidia_smi_anymal.csv 2>&1 &
smi=$!
for seed in 0 1000 2000; do
  for env in Isaac-Velocity-Rough-Anymal-C-v0 Isaac-Velocity-Rough-Anymal-D-v0; do
    for attempt in 1 2; do
      echo "[$(date -u)] start $env seed$seed attempt$attempt" >> $LOG
      run_log=stdout_logs/anymal_${env}_seed${seed}_a${attempt}.log
      SEEDS=$seed ENVS=$env timeout --kill-after=5m 3h bash scripts/run_humanoid.sh $exp --asym \
        agent.critic_target=online agent.critic_num_qs=1 agent.critic_hidden_dim=360 > $run_log 2>&1
      rc=$?
      if grep -qs "^50000896," logs/humanoid/$exp/$env/seed${seed}_*/metrics.csv; then
        echo "[$(date -u)] end $env seed$seed exit=$rc complete=yes" >> $LOG; break
      fi
      echo "[$(date -u)] end $env seed$seed exit=$rc complete=no" >> $LOG
      if grep -qi "out of memory" $run_log; then echo "OOM: $env seed$seed" >> $LOG; break 3; fi
    done
  done
done
kill $smi
tar czf anymal_results.tar.gz logs/humanoid/$exp/Isaac-Velocity-Rough-Anymal-* models/humanoid/$exp/Isaac-Velocity-Rough-Anymal-* stdout_logs 2>/dev/null
touch ANYMAL_DONE
echo "[$(date -u)] done; shutting down" >> $LOG
sudo shutdown -h +2
