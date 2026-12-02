#!/usr/bin/env bash
set -euo pipefail

cd /home/yxwang1/AIPnR/CLDRoute
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
root="$PWD/reproduction/timing/phase3_preflight"
runs="$root/gpu1"
python="$PWD/.venv-gpu03/bin/python"
checkpoint="$PWD/reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
mkdir -p "$runs"
for file in "$root/vortex_pilots.csv" "$root/nvdla_pilots.csv"; do
    while [[ ! -s "$file" ]]; do sleep 3; done
done
test -s "$PWD/reproduction/timing/n14_verify/phase3_coordinate_audit.json"
git diff --exit-code HEAD --
test ! -e "$runs/jobs.tsv"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name --format=csv,noheader > "$runs/gpu_identities.csv"

snapshot() {
    local now
    now=$(date -u +'%Y-%m-%dT%H:%M:%S.%NZ')
    printf '%s\n' "$now" >> "$runs/gpu_snapshot_times.txt"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name --format=csv,noheader,nounits \
        | awk -v now="$now" 'NF {print now ", " $0}' >> "$runs/gpu_compute.csv"
}
snapshot
(
    while true; do sleep 1; snapshot; done
) &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; snapshot' EXIT

run_gpu() {
    local log=$1 pid
    shift
    "$python" -u "$@" > "$log" 2>&1 &
    pid=$!
    {
        printf '%s\t%s\t' "$pid" "$log"
        printf '%q ' "$python" "$@"
        printf '\n'
    } >> "$runs/jobs.tsv"
    wait "$pid"
}

common=(--manifest "$root/vortex_pilots.csv" --manifest "$root/nvdla_pilots.csv"
        --device cuda --seed 42 --batch_edges 4096)
for mode in same cross; do
    if [[ "$mode" == same ]]; then
        graph=route
        epochs=15
        models=(graph_only raw_raster conditioner)
    else
        graph=place
        epochs=2
        models=(graph_only conditioner)
    fi
    for model in "${models[@]}"; do
        dir="$runs/$mode/$model"
        mkdir -p "$dir"/{train,test}
        context=()
        if [[ "$model" == conditioner ]]; then
            context=(--context_scales c64,c32,c16 --context_checkpoint "$checkpoint"
                     --context_cache_dir "$root/cache")
        fi
        echo "Starting $mode $model train"
        run_gpu "$dir/train.log" -m src.timing.train "${common[@]}" --model "$model" \
            --graph_stage "$graph" --label_stage route --target_transform log1p \
            --train-split val --no-validation --cache-layouts --epochs "$epochs" \
            --output-dir "$dir/train" "${context[@]}"
        echo "Starting $mode $model test"
        run_gpu "$dir/test.log" -m src.timing.evaluate "${common[@]}" --model "$model" \
            --graph_stage "$graph" --label_stage route --split test --checkpoint "$dir/train/checkpoint.pt" \
            --output-dir "$dir/test" "${context[@]}"
    done
done
git diff --exit-code HEAD -- > "$runs/git-diff.log"
printf '0\n' > "$runs/git-diff-exit.txt"
