#!/bin/bash
##################################################################################
# Out-of-distribution evaluation of trained policies: every method x training seed x condition, one process each
# (scripts/eval_ood.py). Results are appended to $OUT, one JSON line per run; a run already in $OUT is skipped.
#
# usage: TASK=Isaac-Velocity-Rough-G1-v0 CONDITIONS="train stairs_tall ..." OUT=results/ood/eval.jsonl SHUTDOWN=0 \
#        scripts/run_ood.sh <label>=<results_dir>=<models_dir> [...]
#   <results_dir>/<task>/<seedX_time>/config.yaml  is a run's saved config (results/<member>/<method>/)
#   <models_dir>/<task>/<seedX-time>/step*/        is its checkpoint (the newest step is used)
# example:
#   scripts/run_ood.sh \
#     baseline=results/jaehoon/baseline=models/humanoid/uniform_d2 \
#     1_wide_critic=results/nish/baseline_1q_w360=models/humanoid/baseline_1q_w360
##################################################################################
set -u
cd "$(dirname "$0")/.."
export UV_NO_SYNC=1 OMNI_KIT_ACCEPT_EULA=YES

task=${TASK:-Isaac-Velocity-Rough-G1-v0}
read -r -a conditions <<< "${CONDITIONS:-train stairs_tall slopes_steep waves obstacles friction_low payload pushes weak_motors fast sideways}"
out=${OUT:-results/ood/eval.jsonl}
mkdir -p "$(dirname "${out}")" stdout_logs
log=stdout_logs/ood_$(date +%m%d-%H%M).log
{ date; git rev-parse HEAD; git status --short; nvidia-smi; } > "stdout_logs/provenance_ood.txt" 2>&1

for entry in "$@"; do
    label=${entry%%=*}; rest=${entry#*=}; results_dir=${rest%%=*}; models_dir=${rest#*=}
    for run_dir in "${results_dir}/${task}"/seed*; do
        [ -f "${run_dir}/config.yaml" ] || continue
        stamp=$(basename "${run_dir}" | tr _ -)  # seed0_1115_172333 -> seed0-1115-172333
        ckpt=$(ls -d "${models_dir}/${task}/${stamp}"/step* 2>/dev/null | sort -V | tail -1)
        if [ -z "${ckpt}" ]; then echo "[$(date)] no checkpoint for ${run_dir}" | tee -a "${log}"; continue; fi
        for cond in "${conditions[@]}"; do
            if grep -qs "\"label\": \"${label}\", \"task\": \"${task}\", \"condition\": \"${cond}\", \"run_dir\": \"${run_dir}\"" "${out}"; then
                echo "[$(date)] skip ${label} ${stamp} ${cond}" | tee -a "${log}"; continue
            fi
            echo "[$(date)] start ${label} ${stamp} ${cond}" | tee -a "${log}"
            before=$(cat "${out}" 2>/dev/null | wc -l)
            timeout --kill-after=1m 20m uv run --no-sync python scripts/eval_ood.py --label "${label}" \
                --run_dir "${run_dir}" --checkpoint_path "${ckpt}" --condition "${cond}" --out "${out}" \
                >> "${log}" 2>&1
            rc=$?
            # Isaac Sim can crash and still exit with 0: a run is complete only if it wrote its result line
            complete=no; [ "$(cat "${out}" 2>/dev/null | wc -l)" -gt "${before}" ] && complete=yes
            echo "[$(date)] end ${label} ${stamp} ${cond} exit=${rc} complete=${complete}" | tee -a "${log}"
        done
    done
done

tar czf "ood_results_$(date +%m%d-%H%M).tar.gz" "$(dirname "${out}")" stdout_logs 2>/dev/null
[ "${SHUTDOWN:-0}" = 1 ] && sudo shutdown -h now
exit 0
