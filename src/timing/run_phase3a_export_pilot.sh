#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2
run=reproduction/timing/phase3_zero_riscy
prior=reproduction/timing/phase3_preflight
python=.venv-gpu03/bin/python
common=(--manifest "$prior/vortex_pilots.csv" --manifest "$prior/nvdla_pilots.csv"
        --checkpoint "$prior/gpu1/same/graph_only/train/checkpoint.pt" --split test
        --sample_id nvdla-small_freq_500_mp_1_fpu_55_fpa_1.0_p_1_fi_ar
        --device cpu --batch_edges 32768 --layout_cache_dir "$run/export_pilot/layout_cache")
for format in npz csv_gz; do
    "$python" -u -m src.timing.evaluate "${common[@]}" --export_format "$format" --output-dir "$run/export_pilot/$format"
done
"$python" -u -m src.timing.phase3a_verify --pilot
