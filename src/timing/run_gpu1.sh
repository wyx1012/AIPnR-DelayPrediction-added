#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p="$PWD/.venv-gpu03/bin/python"
base="$PWD/reproduction/timing/phase2"
phase="$1"
dir="$base/$phase"
mkdir "$dir"
nvidia-smi > "$dir/gpu_before.txt"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name --format=csv,noheader > "$dir/gpu_identities.csv"

monitor() {
    while :; do
        now=$(date +%s.%N)
        printf '%s\n' "$now" >> "$dir/gpu_snapshot_times.txt"
        nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name --format=csv,noheader,nounits |
            while IFS= read -r row; do printf '%s,%s\n' "$now" "$row"; done >> "$dir/gpu_compute.csv"
        sleep 0.5
    done
}
monitor &
monitor_pid=$!
finish() {
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    nvidia-smi > "$dir/gpu_after.txt"
}
trap finish EXIT

run() {
    local logfile="$1"
    shift
    "$p" "$@" > "$logfile" 2>&1 &
    local job=$!
    printf '%s\t%s\t' "$job" "$logfile" >> "$dir/jobs.tsv"
    printf '%q ' "$p" "$@" >> "$dir/jobs.tsv"
    printf '\n' >> "$dir/jobs.tsv"
    wait "$job"
}

if [ "$phase" = n28 ]; then
    manifest="$base/n28_smoke_manifest.csv"
    ctrl="$PWD/reproduction/test_eval/checkpoints/n28_cong_control"
    sample=7100-zero-riscy-a-1-c2-u0.7-m1-p4-f0
    run "$dir/equivalence.log" -m src.timing.verify_context --manifest "$manifest" --checkpoint "$ctrl/ldm_Cong_control_best_gen.pt" --output-dir "$dir" --device cuda:0
    for group in graph_only raw_raster conditioner_c64 conditioner_multiscale; do
        mkdir "$dir/$group"
        options=()
        model="$group"
        case "$group" in
            conditioner_c64) model=conditioner; options=(--context_checkpoint "$ctrl" --context_scales c64);;
            conditioner_multiscale) model=conditioner; options=(--context_checkpoint "$ctrl" --context_scales c64,c32,c16);;
        esac
        run "$dir/$group/train.log" -m src.timing.train --manifest "$manifest" --output-dir "$dir/$group" \
            --model "$model" "${options[@]}" --target_transform log1p --zero_policy keep --missing-positions mask \
            --loss huber --seed 42 --device cuda:0 --epochs 80 --lr 0.001 --batch_edges 4096 --smoke-sample "$sample"
        run "$dir/$group/evaluate.log" -m src.timing.evaluate --manifest "$manifest" \
            --checkpoint "$dir/$group/checkpoint.pt" --output-dir "$dir/$group" --model "$model" \
            "${options[@]}" --device cuda:0 --batch_edges 4096
    done
elif [ "$phase" = n14 ]; then
    manifest="$base/n14_smoke_manifest.csv"
    ctrl="$PWD/reproduction/test_eval/checkpoints/n14_cong_control"
    run "$dir/equivalence.log" -m src.timing.verify_context --manifest "$manifest" --checkpoint "$ctrl/ldm_Cong_control_best_gen.pt" --output-dir "$dir" --device cuda:0
    run "$dir/forward_backward.log" -m src.timing.verify_n14_smoke --manifest "$manifest" \
        --context_checkpoint "$ctrl" --output-dir "$dir" --device cuda:0
else
    exit 2
fi

