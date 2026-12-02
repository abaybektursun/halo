#!/usr/bin/env bash
# Reproduce Muse-Glimmer-30B LoRA SFT step-time benchmark on a single GPU.
# Renders the ${REF_*} placeholders in the base-commit-compatible YAML and launches scripts/training/sft.py,
# so the exact same command runs cleanly on both base_commit (e4048dd7...) and opt-meta-glimmer.
set -euo pipefail

CONFIG="${1:-scripts/benchmarks/meta/muse-glimmer-30b-sft-lora-1gpu.yaml}"
export REF_SEQ="${REF_SEQ:-4096}"
export REF_BATCH="${REF_BATCH:-1}"
export REF_STEPS="${REF_STEPS:-25}"
export REF_DATA="${REF_DATA:-HuggingFaceH4/ultrachat_200k@train_sft}"
export REF_OUTPUT_DIR="${REF_OUTPUT_DIR:-/tmp/halo-muse-glimmer-bench}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RENDERED="$(mktemp "${TMPDIR:-/tmp}/muse-glimmer-bench.XXXXXX.yaml")"
trap 'rm -f "${RENDERED}"' EXIT

python3 - "${CONFIG}" "${RENDERED}" <<'PY'
import os, string, sys
with open(sys.argv[1], encoding="utf-8") as src:
    rendered = string.Template(src.read()).substitute(os.environ)
with open(sys.argv[2], "w", encoding="utf-8") as dst:
    dst.write(rendered)
PY

python scripts/training/sft.py "${RENDERED}" --report_to=none
