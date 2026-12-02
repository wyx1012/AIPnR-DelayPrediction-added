#!/usr/bin/env bash
set -euo pipefail
cd /home/yxwang1/AIPnR/CLDRoute
root=reproduction/timing/phase3_zero_riscy
python=.venv-gpu03/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
controller=$1
wait_for() {
    local file=$1 state
    while [[ ! -s "$file" ]]; do
        state=$(ps -p "$controller" -o stat=)
        if [[ -z "$state" || "$state" == Z* ]]; then
            return 1
        fi
        sleep 15
    done
}
wait_for "$root/cache/layouts_train.json"
"$python" -u -m src.timing.phase3a_audit frames
if wait_for "$root/git_diff_exit.txt"; then
    "$python" -u -m src.timing.phase3a_audit gpu
    git diff --exit-code HEAD --
fi
"$python" -u -m src.timing.phase3a_report
