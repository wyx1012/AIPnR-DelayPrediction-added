#!/usr/bin/env bash
set -euo pipefail

cd /home/yxwang1/AIPnR/CLDRoute
root="$PWD/reproduction/timing/phase3_zero_riscy"
python="$PWD/.venv-gpu03/bin/python"
checkpoint="$PWD/reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 HF_ENDPOINT=https://hf-mirror.com
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1

exec 9>"$root/controller.lock"
flock -n 9
trap 'code=$?; printf "%s\n" "$code" > "$root/controller_exit.txt"' EXIT
step() { printf '%s %s\n' "$(date -Is)" "$*"; }

wait_for() {
    local file=$1 pid=$2 status
    while [[ ! -s "$file" ]]; do
        status=$(ps -p "$pid" -o stat=)
        if [[ -z "$status" || "$status" == Z* ]]; then
            echo "Required upstream process $pid exited before publishing $file" >&2
            return 1
        fi
        sleep 10
    done
}

git diff --exit-code HEAD -- > "$root/git_diff_before.log"
step waiting-for-archive
wait_for "$root/timing_download.json" "$1"
if [[ ! -s "$root/train_manifest.csv" ]]; then
    step audit-and-extract-train
    env CUDA_VISIBLE_DEVICES='' "$python" -u -m src.timing.phase3a_data train > "$root/train_assembly.log" 2>&1
fi
wait_for "$root/cache/layouts_val_test.json" "$2"
if [[ ! -s "$root/cache/layouts_train.json" ]]; then
    step decode-train
    env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$python" -u -m src.timing.phase3a_cache \
        --phase layout --splits train --layout_workers 8 > "$root/cache/train_layouts.log" 2>&1
fi

mkdir -p "$root/runs"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name --format=csv,noheader > "$root/runs/gpu_identities.csv"
snapshot() {
    local now
    now=$(date -u +'%Y-%m-%dT%H:%M:%S.%NZ')
    printf '%s\n' "$now" >> "$root/runs/gpu_snapshot_times.txt"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name --format=csv,noheader,nounits \
        | awk -v now="$now" 'NF {print now ", " $0}' >> "$root/runs/gpu_compute.csv"
}
snapshot
(
    while true; do sleep 1; snapshot; done
) &
monitor=$!
finish() {
    local code=$?
    if [[ -n "${monitor:-}" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        snapshot
    fi
    printf '%s\n' "$code" > "$root/controller_exit.txt"
}
trap finish EXIT

run_gpu() {
    local log=$1 pid
    shift
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$python" -u "$@" > "$log" 2>&1 &
    pid=$!
    {
        printf '%s\t%s\t' "$pid" "$log"
        printf '%q ' env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$python" "$@"
        printf '\n'
    } >> "$root/runs/jobs.tsv"
    wait "$pid"
}

if [[ ! -s "$root/cache/conditioner_summary.json" ]]; then
    step conditioner
    run_gpu "$root/cache/conditioner.log" -m src.timing.phase3a_cache --phase conditioner --splits train val test \
        --context_checkpoint "$checkpoint" --context_cache_dir "$root/cache/conditioner" --context_scales c64,c32,c16
fi

common=(--manifest "$root/train_manifest.csv" --manifest "$root/val_manifest.csv" --manifest "$root/test_manifest.csv"
        --device cuda --seed 42 --batch_edges 32768 --label_stage route --export_format npz
        --layout_cache_dir "$root/cache/layouts" --context_cache_dir "$root/cache/conditioner")
benchmark() {
    local stage=$1 group=$2 model=$3 scales=${4:-}
    local dir="$root/runs/$stage/$group"
    local contextual=()
    mkdir -p "$dir"/{train,test}
    if [[ "$model" == conditioner ]]; then
        contextual=(--context_checkpoint "$checkpoint" --context_scales "$scales" --cache_context_in_memory)
    elif [[ "$model" == raw_raster ]]; then
        contextual=(--cache_context_in_memory)
    fi
    if [[ ! -s "$dir/train/run_metadata.json" ]]; then
        step training "$stage/$group"
        run_gpu "$dir/train.log" -m src.timing.train "${common[@]}" "${contextual[@]}" \
            --model "$model" --graph_stage "$stage" --width 64 --layers 2 --lr 0.001 --epochs 15 \
            --loss huber --target_transform log1p --zero_policy keep --missing-positions mask \
            --cache-layouts --shuffle-layouts --output-dir "$dir/train"
    fi
    if [[ ! -s "$dir/test/timing_summary.json" ]]; then
        step testing "$stage/$group"
        run_gpu "$dir/test.log" -m src.timing.evaluate "${common[@]}" "${contextual[@]}" \
            --model "$model" --graph_stage "$stage" --split test --checkpoint "$dir/train/checkpoint.pt" \
            --output-dir "$dir/test"
    fi
}

benchmark route A geometry_mlp
benchmark route B graph_only
benchmark route C raw_raster
benchmark route D_c64 conditioner c64
benchmark route D_all conditioner c64,c32,c16
if [[ ! -s "$root/runs/route/D_shuffled/test/timing_summary.json" ]]; then
    step testing route/D_shuffled
    mkdir -p "$root/runs/route/D_shuffled"
    run_gpu "$root/runs/route/D_shuffled/test.log" -m src.timing.evaluate "${common[@]}" \
        --model conditioner --graph_stage route --split test --shuffle_context \
        --checkpoint "$root/runs/route/D_all/train/checkpoint.pt" --output-dir "$root/runs/route/D_shuffled/test"
fi
benchmark place B graph_only
benchmark place D_all conditioner c64,c32,c16

kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
monitor=
snapshot
step independent-npz-verification
env CUDA_VISIBLE_DEVICES='' "$python" -u -m src.timing.phase3a_verify > "$root/verify.log" 2>&1
git diff --exit-code HEAD -- > "$root/git_diff_after.log"
printf '0\n' > "$root/git_diff_exit.txt"
step complete
