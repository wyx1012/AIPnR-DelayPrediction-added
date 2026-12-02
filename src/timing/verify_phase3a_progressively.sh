#!/usr/bin/env bash
set -euo pipefail

cd /home/yxwang1/AIPnR/CLDRoute
root=reproduction/timing/phase3_zero_riscy/runs
python=.venv-gpu03/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
controller=$1

wait_and_check() {
    local group=$1 state
    local dir="$root/$group"
    while [[ ! -s "$dir/test/timing_summary.json" ]]; do
        state=$(ps -p "$controller" -o stat=) || return 0
        if [[ "$state" == Z* ]]; then return 0; fi
        sleep 12
    done
    "$python" -u -m src.timing.phase3a_verify --run "$group" > "$dir/verification.log" 2>&1
}
for name in route/A route/B route/C route/D_c64 route/D_all route/D_shuffled place/B; do
    wait_and_check "$name" &
done
wait
