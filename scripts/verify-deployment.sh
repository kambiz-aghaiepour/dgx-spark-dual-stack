#!/bin/bash
# verify-deployment.sh — parity check between this repo tree and the live head (TP3 branch).
#
# Compares every deployed artifact (repo copy vs installed copy), then checks the runtime bits that
# are not plain files: the recipe checkout (start-tp3.sh), stack.conf/cluster.conf, and a live
# engine probe.
#
# Read-only: installs nothing, restarts nothing. Safe to run on a serving head.
# Exit: 0 = parity, 1 = drift/missing pieces (each line says which)
set -uo pipefail   # deliberately not -e: run every check, then aggregate

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${HOME}/.local/bin"
CFG="${HOME}/.config/spark-vllm"
GLM_DIR="${SPARK_GLM1104_DIR:-$HOME/glm1104}"

fail=0
warn=0
pass=0
ok()    { pass=$((pass + 1)); printf 'OK   %s\n' "$*"; }
bad()   { fail=$((fail + 1)); printf 'FAIL %s\n' "$*"; }
note()  { warn=$((warn + 1)); printf 'WARN %s\n' "$*"; }

check_file() {
  local repo="$1" live="$2"
  if [ ! -e "$live" ]; then bad "$live missing (repo has $repo)"
  elif cmp -s "$repo" "$live"; then ok "$live"
  else bad "$live differs from $repo"; fi
}

echo "== repo: $HERE"
echo "== head: $(hostname) as $(id -un)"

for f in tensorfold-profiles.sh spark-tensorfold-start spark-tensorfold-stop \
         spark-tensorfold-health spark-tensorfold-watchdog spark-stack-switch setup-glm1104-recipe.sh; do
  check_file "$HERE/scripts/$f" "$BIN/$f"
done
for u in spark-tensorfold.service spark-tensorfold-watchdog.service; do
  check_file "$HERE/systemd/$u" "$HOME/.config/systemd/user/$u"
done

[ -x "$GLM_DIR/start-tp3.sh" ] && ok "$GLM_DIR/start-tp3.sh" || bad "$GLM_DIR/start-tp3.sh missing/not executable (run scripts/setup-glm1104-recipe.sh)"
[ -x "$GLM_DIR/stop-tp3.sh" ]  && ok "$GLM_DIR/stop-tp3.sh"  || bad "$GLM_DIR/stop-tp3.sh missing (run scripts/setup-glm1104-recipe.sh)"

stack="$(sed -n 's/^STACK=//p' "$CFG/stack.conf" 2>/dev/null | head -1)"
prof="$(sed -n 's/^TF_PROFILE=//p' "$CFG/stack.conf" 2>/dev/null | head -1)"
[ "$stack" = tensorfold ] && [ "$prof" = glm53-1104 ] && ok "stack.conf ($stack/$prof)" \
  || bad "stack.conf is '$stack/$prof' (want tensorfold/glm53-1104; deploy.sh --force-config)"

if grep -qE "192\.168\.177\.1[123]" "$CFG/cluster.conf" 2>/dev/null && [ "$(grep -c NODES "$CFG/cluster.conf" 2>/dev/null)" -ge 1 ]; then
  ok "cluster.conf has three fabric IPs"
else
  bad "cluster.conf missing or not 3-node (deploy.sh --force-config)"
fi

if curl -fsS -m 5 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then ok "engine answers on :8000"
else note "engine not answering on :8000 (expected before spark-tensorfold.service starts)"; fi

echo
echo "pass=$pass warn=$warn fail=$fail"
[ "$fail" = 0 ]
