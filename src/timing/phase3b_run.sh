#!/usr/bin/env bash
set -euo pipefail
cd /home/yxwang1/AIPnR/CLDRoute
root="$PWD/reproduction/timing/phase3_multifamily"
python="$PWD/.venv-gpu03/bin/python"
checkpoint="$PWD/reproduction/test_eval/checkpoints/n14_cong_control/ldm_Cong_control_best_gen.pt"
export PYTHONDONTWRITEBYTECODE=1 HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=
mkdir -p "$root"/{cache,runs}
exec 9>"$root/controller.lock"
flock -n 9

monitor=
snapshot() {
    local stamp records
    stamp=$(date -u +'%Y-%m-%dT%H:%M:%S.%NZ')
    records=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name --format=csv,noheader,nounits)
    printf '%s\n' "$stamp" >> "$root/runs/gpu_snapshot_times.txt"
    if [[ -n "$records" ]]; then
        awk -v stamp="$stamp" 'NF {print stamp ", " $0}' <<< "$records" >> "$root/runs/gpu_compute.csv"
    fi
}
stop_monitor() {
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
        snapshot
    fi
}
finish() {
    local status=$?
    trap - EXIT
    stop_monitor
    printf '%s\n' "$status" > "$root/controller_exit.txt"
    exit "$status"
}
trap finish EXIT
step() { printf '%s %s\n' "$(date -Is)" "$*"; }

wait_for() {
    local path=$1 pid=$2 status
    while [[ ! -s "$path" ]]; do
        status=$(ps -p "$pid" -o stat= || true)
        if [[ -z "$status" || "$status" == Z* ]]; then
            echo "Upstream PID $pid ended before publishing $path" >&2
            return 1
        fi
        sleep 5
    done
}
run_gpu() {
    local log=$1 pid
    shift
    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$python" -u "$@" > "$log" 2>&1 &
    pid=$!
    {
        printf '%s\t%s\t' "$pid" "$log"
        printf '%q ' env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$python" "$@"
        printf '\n'
    } >> "$root/runs/jobs.tsv"
    wait "$pid"
}

git diff --exit-code HEAD -- > "$root/git_diff_before.log"
step waiting-for-archive-and-held-out-data
wait_for "$root/test_all58_manifest.csv" "$2"
if [[ ! -s "$root/cache/layouts_held_out.json" ]]; then
    OMP_NUM_THREADS=1 "$python" -u -m src.timing.phase3b_cache held_out > "$root/cache/held_out_layouts.log" 2>&1 &
    held=$!
fi
wait_for "$root/timing_download.json" "$1"
if [[ ! -s "$root/train_manifest.csv" ]]; then
    step audit-and-extract-train
    "$python" -u -m src.timing.phase3b_data train > "$root/train_assembly.log" 2>&1
fi
if [[ ! -s "$root/input_sha256_audit.json" ]]; then
    step independent-input-verification
    "$python" -u -m src.timing.phase3b_verify inputs > "$root/input_sha256_audit.log" 2>&1 &
    inputs=$!
fi
if [[ ! -s "$root/cache/layouts_train.json" ]]; then
    step decode-train-stages
    OMP_NUM_THREADS=1 "$python" -u -m src.timing.phase3b_cache train > "$root/cache/train_layouts.log" 2>&1
fi
if [[ -n "${held:-}" ]]; then
    wait "$held"
fi
if [[ ! -s "$root/train_preprocessing.json" ]]; then
    step train-only-preprocessing
    "$python" -u -m src.timing.phase3b_cache preprocess > "$root/train_preprocessing.log" 2>&1
fi
if [[ ! -s "$root/coordinate_audit.json" ]]; then
    step coordinate-audit
    "$python" -u -m src.timing.phase3b_cache coordinates > "$root/coordinate_audit.log" 2>&1
fi
if [[ -n "${inputs:-}" ]]; then
    wait "$inputs"
fi

nvidia-smi --query-gpu=index,uuid,pci.bus_id,name --format=csv,noheader > "$root/runs/gpu_identities.csv"
touch "$root/runs/gpu_compute.csv"
snapshot
( while true; do sleep 1; snapshot; done ) > "$root/runs/gpu_monitor.log" 2>&1 &
monitor=$!
if [[ ! -s "$root/cache/conditioner_summary.json" ]]; then
    step frozen-n14-conditioner
    run_gpu "$root/cache/conditioner.log" -m src.timing.phase3b_cache conditioner \
        --context_checkpoint "$checkpoint" --context_cache_dir "$root/cache/conditioner" --context_scales c64,c32,c16
fi

common=(--manifest "$root/train_manifest.csv" --manifest "$root/val_manifest.csv" --manifest "$root/test_manifest.csv"
        --device cuda --batch_edges 32768 --label_stage route --export_format npz
        --layout_cache_dir "$root/cache/layouts" --context_cache_dir "$root/cache/conditioner")

test_model() {
    local seed=$1 stage=$2 group=$3 model=$4 trained=$5 module=$6
    shift 6
    local dir="$root/runs/$seed/$stage/$group"
    mkdir -p "$dir"
    if [[ ! -s "$dir/test/timing_summary.json" ]]; then
        step testing "$seed/$stage/$group"
        run_gpu "$dir/test.log" -m "$module" "${common[@]}" --seed "$seed" --graph_stage "$stage" \
            --model "$model" --split test --checkpoint "$trained" --output-dir "$dir/test" "$@"
    fi
    touch "$dir/test.complete"
}
train_model() {
    local seed=$1 stage=$2 group=$3 model=$4 scales=${5:-}
    local dir="$root/runs/$seed/$stage/$group"
    local contextual=()
    mkdir -p "$dir"
    if [[ "$model" == conditioner ]]; then
        contextual=(--context_checkpoint "$checkpoint" --context_scales "$scales" --cache_context_in_memory)
    elif [[ "$model" == raw_raster ]]; then
        contextual=(--cache_context_in_memory)
    fi
    if [[ ! -s "$dir/train/run_metadata.json" ]]; then
        step training "$seed/$stage/$group"
        run_gpu "$dir/train.log" -m src.timing.train "${common[@]}" "${contextual[@]}" \
            --seed "$seed" --model "$model" --graph_stage "$stage" --width 64 --layers 2 \
            --lr 0.001 --epochs 15 --loss huber --target_transform log1p --zero_policy keep \
            --missing-positions mask --cache-layouts --shuffle-layouts --output-dir "$dir/train"
    fi
    test_model "$seed" "$stage" "$group" "$model" "$dir/train/checkpoint.pt" src.timing.evaluate "${contextual[@]}"
}

"$python" -u -m src.timing.phase3b_verify follow "$$" > "$root/verify_exports.log" 2>&1 &
verifier=$!
for seed in 17 42 2026; do
    train_model "$seed" route A geometry_mlp
    train_model "$seed" route B graph_only
    train_model "$seed" route C raw_raster
    train_model "$seed" route D_c64 conditioner c64
    train_model "$seed" route D_all conditioner c64,c32,c16
    test_model "$seed" route D_shuffled conditioner "$root/runs/$seed/route/D_all/train/checkpoint.pt" \
        src.timing.evaluate --shuffle_context
    train_model "$seed" place B graph_only
    train_model "$seed" place D_all conditioner c64,c32,c16
    if [[ "$seed" == 42 ]]; then
        test_model 42 route B_all58 graph_only "$root/runs/42/route/B/train/checkpoint.pt" \
            src.timing.phase3b_sensitivity --sensitivity-manifest "$root/test_all58_manifest.csv"
        test_model 42 route D_all58 conditioner "$root/runs/42/route/D_all/train/checkpoint.pt" \
            src.timing.phase3b_sensitivity --sensitivity-manifest "$root/test_all58_manifest.csv"
    fi
done
stop_monitor
wait "$verifier"
step protocol-and-resource-verification
"$python" -u -m src.timing.phase3b_verify finish > "$root/verify_protocol.log" 2>&1
step statistical-report
"$python" -u -m src.timing.phase3b_report > "$root/report.log" 2>&1
git diff --exit-code HEAD -- > "$root/git_diff_after.log"
printf '0\n' > "$root/git_diff_exit.txt"
step phase-3b-complete
