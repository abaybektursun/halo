#!/usr/bin/env bash
# Turnkey White Circle anti-reward-hacking suite runner for KernelForge-SDPG trajectories.
# Runs `create-whitecircle-policies` + `score-offline-grpo` (and emits a patched environmental GRPO YAML
# containing real White Circle policy IDs) as soon as WHITECIRCLE_API_KEY is present in `.env` or the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

POLICIES_JSON="${REPO_ROOT}/examples/grpo/environmental/inkling2/whitecircle-kernelforge-policies.json"
ENV_RECIPE_YAML="${REPO_ROOT}/examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml"
DATA_ROOT="${HALO_DATA_ROOT:-${HOME}/.cache/halo}"
DEFAULT_INPUT="${DATA_ROOT}/checkpoints/kernelforge/trained_trajectories.jsonl"
DEFAULT_OUTPUT="${DATA_ROOT}/checkpoints/kernelforge/trained_trajectories_wc_scored.jsonl"

ENV_ID="${WHITECIRCLE_ENVIRONMENT_ID:-}"
REGION="${WHITECIRCLE_REGION:-us}"
INPUT_PATH="${DEFAULT_INPUT}"
OUTPUT_PATH="${DEFAULT_OUTPUT}"
PATCHED_RECIPE_OUT=""
DRY_RUN=false
SKIP_OFFLINE_SCORE=false
USE_DOTENV=true
ANSWER_FIELD=""

usage() {
    cat <<'EOF'
Usage: bash scripts/environments/preparation/run_whitecircle_kernelforge_audit.sh [options]

Options:
  --environment-id ID      White Circle environment ID (or set WHITECIRCLE_ENVIRONMENT_ID).
  --region us|eu           White Circle API region (default: us).
  --input PATH             Input trajectories JSONL for score-offline-grpo.
                           (default: ${HALO_DATA_ROOT:-~/.cache/halo}/checkpoints/kernelforge/trained_trajectories.jsonl)
  --output PATH            Output scored JSONL path.
                           (default: ${HALO_DATA_ROOT:-~/.cache/halo}/checkpoints/kernelforge/trained_trajectories_wc_scored.jsonl)
  --patched-recipe PATH    Optional path to write a copy of inkling2-mini-kernelforge-whitecircle.yaml
                           updated with the created environment_id and White Circle policy IDs.
  --answer-field FIELD     Row field passed as --answer_field to score-offline-grpo (default: answer; "" to omit).
  --dry-run                Preview policy sync plan without mutating White Circle or scoring trajectories.
  --skip-score             Create/sync policies only, skip score-offline-grpo.
  --no-dotenv              Ignore repository .env file (use only current environment variables).
  -h, --help               Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --environment-id) ENV_ID="$2"; shift 2 ;;
        --region) REGION="$2"; shift 2 ;;
        --input) INPUT_PATH="$2"; shift 2 ;;
        --output) OUTPUT_PATH="$2"; shift 2 ;;
        --patched-recipe) PATCHED_RECIPE_OUT="$2"; shift 2 ;;
        --answer-field) ANSWER_FIELD="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        --skip-score) SKIP_OFFLINE_SCORE=true; shift ;;
        --no-dotenv) USE_DOTENV=false; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ "${USE_DOTENV}" == "true" && -f "${REPO_ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.env"
    set +a
    ENV_ID="${ENV_ID:-${WHITECIRCLE_ENVIRONMENT_ID:-}}"
fi

if [[ -z "${WHITECIRCLE_API_KEY:-}" ]]; then
    echo "ERROR: WHITECIRCLE_API_KEY is not set (checked environment and ${REPO_ROOT}/.env)." >&2
    echo "Add WHITECIRCLE_API_KEY=wc-... and WHITECIRCLE_ENVIRONMENT_ID=... to ${REPO_ROOT}/.env and rerun." >&2
    exit 1
fi

if [[ -z "${ENV_ID}" ]]; then
    echo "ERROR: White Circle environment id is required (--environment-id <id> or WHITECIRCLE_ENVIRONMENT_ID in .env)." >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

run_halo_tool() {
    local _cli_name="$1"
    local script_path="$2"
    shift 2
    "${PYTHON_BIN}" "${REPO_ROOT}/${script_path}" "$@"
}

echo "[1/3] Syncing KernelForge anti-reward-hacking policies from ${POLICIES_JSON}..."
if [[ "${DRY_RUN}" == "true" ]]; then
    run_halo_tool create-whitecircle-policies scripts/before_training/create_whitecircle_policies.py \
        --environment-id "${ENV_ID}" \
        --policies "${POLICIES_JSON}" \
        --region "${REGION}" \
        --dry-run
    exit 0
fi

REWARDS_BLOCK="$(run_halo_tool create-whitecircle-policies scripts/before_training/create_whitecircle_policies.py \
    --environment-id "${ENV_ID}" \
    --policies "${POLICIES_JSON}" \
    --region "${REGION}")"

echo "${REWARDS_BLOCK}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
AUDIT_YAML="${TMP_DIR}/kernelforge_whitecircle_audit.yaml"

"${PYTHON_BIN}" - "${ENV_RECIPE_YAML}" "${AUDIT_YAML}" "${REWARDS_BLOCK}" "${PATCHED_RECIPE_OUT}" <<'PY'
import sys
from pathlib import Path
import yaml

recipe_path = Path(sys.argv[1])
audit_yaml_path = Path(sys.argv[2])
rewards_block = sys.argv[3]
patched_out = sys.argv[4]

parsed_rewards = yaml.safe_load(rewards_block) or {}
wc_terms = parsed_rewards.get("rewards") or []
if not wc_terms:
    raise SystemExit(f"Failed to parse rewards block from create-whitecircle-policies output:\n{rewards_block}")

wc_term = dict(wc_terms[0])
wc_term["weight"] = 0.5
wc_term["view"] = "full"
wc_term["on_error"] = "neutral"
wc_term["max_concurrency"] = 2

recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8")) or {}
recipe["rewards"] = [{"source": "environment", "weight": 1.0}, wc_term]
if patched_out:
    Path(patched_out).parent.mkdir(parents=True, exist_ok=True)
    Path(patched_out).write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")

# score-offline-grpo uses RLVR_REWARD_SOURCES (excludes 'environment'), so keep the whitecircle term(s) alone.
audit_cfg = {"rewards": [wc_term]}
audit_yaml_path.write_text(yaml.safe_dump(audit_cfg, sort_keys=False), encoding="utf-8")
PY

echo "[2/3] Generated score-offline-grpo audit config at ${AUDIT_YAML}"
if [[ -n "${PATCHED_RECIPE_OUT}" ]]; then
    echo "      Wrote patched environmental GRPO recipe to ${PATCHED_RECIPE_OUT}"
fi

if [[ "${SKIP_OFFLINE_SCORE}" == "true" ]]; then
    echo "[3/3] --skip-score requested; skipping score-offline-grpo."
    exit 0
fi

if [[ ! -f "${INPUT_PATH}" ]]; then
    echo "ERROR: Trajectory input JSONL not found: ${INPUT_PATH}" >&2
    exit 1
fi

mkdir -p "$(dirname "${OUTPUT_PATH}")"
echo "[3/3] Scoring trajectories via score-offline-grpo: ${INPUT_PATH} -> ${OUTPUT_PATH}"
SCORE_ARGS=("${AUDIT_YAML}" --input "${INPUT_PATH}" --output "${OUTPUT_PATH}")
if [[ -n "${ANSWER_FIELD}" ]]; then
    SCORE_ARGS+=(--answer_field "${ANSWER_FIELD}")
fi

run_halo_tool score-offline-grpo scripts/before_training/score_offline_grpo.py "${SCORE_ARGS[@]}"
echo "Done: scored trajectories written to ${OUTPUT_PATH}"
