#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Checking Mathlib v4.36.0 .lake/packages cache ==="
if ! command -v lake >/dev/null 2>&1; then
  echo "ERROR: 'lake' (Lean 4 / elan) not found in PATH. Install elan (https://github.com/leanprover/elan) first."
  exit 1
fi
MATHLIB_OLEAN=".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean"
if [ -e "$MATHLIB_OLEAN" ]; then
  echo "CACHE PASS (fast-path): prebuilt Mathlib v4.36.0 cache present at $(readlink -f .lake/packages)"
elif [ -n "${HALO_LEAN_PACKAGES_CACHE:-}" ] && [ -e "${HALO_LEAN_PACKAGES_CACHE}/mathlib/.lake/build/lib/lean/Mathlib.olean" ]; then
  echo "Linking prebuilt Mathlib cache from HALO_LEAN_PACKAGES_CACHE=${HALO_LEAN_PACKAGES_CACHE}"
  mkdir -p .lake
  ln -sfn "${HALO_LEAN_PACKAGES_CACHE}" .lake/packages
  echo "CACHE PASS (env fast-path): prebuilt Mathlib v4.36.0 cache linked at $(readlink -f .lake/packages)"
else
  echo "Cold clone detected ($MATHLIB_OLEAN absent): fetching prebuilt Mathlib v4.36.0 oleans via 'lake exe cache get'..."
  lake exe cache get
  if [ ! -e "$MATHLIB_OLEAN" ]; then
    echo "ERROR: Prebuilt Mathlib cache still missing at $MATHLIB_OLEAN after 'lake exe cache get'."
    exit 1
  fi
  echo "CACHE PASS (cold-clone): fetched prebuilt Mathlib v4.36.0 oleans via lake exe cache get"
fi

echo "=== [2/4] Running lake build HaloUnified ==="
T0=$(date +%s%3N)
lake build HaloUnified
T1=$(date +%s%3N)
echo "lake build completed in $((T1 - T0)) ms"

echo "=== [3/4] Running static hygiene grep (zero forbidden tokens) ==="
FORBIDDEN_REGEX='(\bsorry\b|\badmit\b|\baxiom[[:space:]]|\bunsafe\b|\bpartial\b|implemented_by|native_decide|ofReduceBool|trustCompiler|sorryAx)'
if grep -rnE "$FORBIDDEN_REGEX" HaloUnified.lean HaloUnified/Wave1 HaloUnified/Wave2 HaloUnified/Wave3; then
  echo "HYGIENE FAIL: forbidden token detected!"
  exit 1
fi
echo "HYGIENE PASS: zero forbidden tokens in HaloUnified.lean, Wave1/, Wave2/, and Wave3/"

echo "=== [4/4] Running unified 49-theorem spec match & axiom audit ==="
AUDIT_OUT="$(lake env lean HaloUnified/Audit/CheckSpecs.lean 2>&1)"
echo "$AUDIT_OUT"

SPEC_PASS_COUNT="$(printf '%s\n' "$AUDIT_OUT" | grep -cE '(^|info: )SPEC PASS:' || true)"
AUDIT_PASS_COUNT="$(printf '%s\n' "$AUDIT_OUT" | grep -cE '(^|info: )AUDIT PASS:' || true)"
FAIL_COUNT="$(printf '%s\n' "$AUDIT_OUT" | grep -cE '(SPEC FAIL|AUDIT FAIL|(^|: )error:)' || true)"

echo "Summary: SPEC PASS = ${SPEC_PASS_COUNT}/49 | AUDIT PASS = ${AUDIT_PASS_COUNT}/49 | FAIL = ${FAIL_COUNT}"
if [ "$SPEC_PASS_COUNT" -ne 49 ] || [ "$AUDIT_PASS_COUNT" -ne 49 ] || [ "$FAIL_COUNT" -ne 0 ]; then
  echo "VERIFICATION FAIL: expected 49/49 SPEC PASS, 49/49 AUDIT PASS, 0 FAIL"
  exit 1
fi
echo "=== ALL 49/49 UNIFIED LEAN 4.36 VERIFICATION GATES PASSED ==="
