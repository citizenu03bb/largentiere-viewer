#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ART="$ROOT/docs/review/artifacts"
mkdir -p "$ART"

echo "=================================================================="
echo "largentiere-viewer Full Offline Audit Verification"
echo "UTC Start : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Git HEAD  : $(git -C "$ROOT" rev-parse --short HEAD) ($(git -C "$ROOT" rev-parse --abbrev-ref HEAD))"
echo "=================================================================="

echo ""
echo "--- [0] PRE-RUN GIT CHECK ---"
git -C "$ROOT" diff --quiet
git -C "$ROOT" diff --cached --quiet
git -C "$ROOT" status --porcelain

echo ""
echo "--- [1] BASELINE SUITE: pipeline/ pytest ---"
(cd "$ROOT/pipeline" && uv run --offline pytest -v)

echo ""
echo "--- [2] BASELINE SUITE: ask/ pytest ---"
(cd "$ROOT/ask" && uv run --offline pytest -v)

echo ""
echo "--- [3] BASELINE SUITE: web/ vitest + tsc + build ---"
(cd "$ROOT/web" && npx vitest run && npx tsc -b && npm run build)

echo ""
echo "--- [4] M1: verify_pipeline_docs_ci.py ---"
(cd "$ROOT/pipeline" && uv run --offline python ../docs/review/verify_pipeline_docs_ci.py) | tee "$ART/m1_pipeline_docs.log"

echo ""
echo "--- [5] M2: recompute_prospectivity.py ---"
(cd "$ROOT/pipeline" && uv run --offline python ../docs/review/recompute_prospectivity.py) | tee "$ART/m2_recompute.log"

echo ""
echo "--- [6] M2: ablate_prospectivity.py (with fixed LODO bg filter) ---"
(cd "$ROOT/pipeline" && uv run --offline python ../docs/review/ablate_prospectivity.py) | tee "$ART/m2_ablations.log"

echo ""
echo "--- [7] M3: redteam_ask_and_parity.py ---"
(cd "$ROOT/ask" && uv run --offline python ../docs/review/redteam_ask_and_parity.py) | tee "$ART/m3_ask_redteam.log"

echo ""
echo "--- [8] M3: redteam_web_parity.mjs ---"
(cd "$ROOT" && node docs/review/redteam_web_parity.mjs) | tee "$ART/m3_web_parity.log"

echo ""
echo "--- [9] WAVE 2: verify_wave2_additions.py ---"
(cd "$ROOT/pipeline" && uv run --offline python ../docs/review/verify_wave2_additions.py) | tee "$ART/m4_wave2_additions.log"

echo ""
echo "--- [10] WAVE 2: verify_wave2_ask.py ---"
(cd "$ROOT/ask" && uv run --offline python ../docs/review/verify_wave2_ask.py) | tee "$ART/m4_wave2_ask.log"

echo ""
echo "--- [11] WAVE 2: verify_wave2_locate.mjs ---"
(cd "$ROOT" && node docs/review/verify_wave2_locate.mjs) | tee "$ART/m4_wave2_locate.log"

echo ""
echo "--- [12] POST-RUN GIT CHECK ---"
git -C "$ROOT" diff --quiet
git -C "$ROOT" diff --cached --quiet
git -C "$ROOT" status --porcelain

echo ""
echo "=================================================================="
echo "ALL SUITES & VERIFICATION SCRIPTS PASSED (UTC End: $(date -u +%Y-%m-%dT%H:%M:%SZ))"
echo "=================================================================="
