#!/bin/bash
# Clone (or refresh) the pinned GLM-5.3-Flash *1104* recipe
# (MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104) and point it at this three-Spark cluster.
# The recipe is third-party and lives outside this repo, next to ~/glm1104.
# The pin is our fork's tp3-support branch (TP=3 on a switch, scripts/tp3.sh + start-tp3.sh /
# stop-tp3.sh + tests; rootful podman, upstream PR MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104#88).
#
# Profile glm53-1104 serves GLM-5.3-Flash-EXL3 (Ablit) on port 8000 as TP=3; the same unit
# spark-tensorfold.service runs it, and spark-stack-switch keeps boot enablement in step.
#
#   scripts/setup-glm1104-recipe.sh                    # clone/checkout the pin, write local.sh + token file
#   GLM_DIR=/path scripts/setup-glm1104-recipe.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
GLM_DIR="${SPARK_GLM1104_DIR:-$HOME/glm1104}"
GLM_REPO="${GLM1104_REPO:-git@github.com:kambiz-aghaiepour/GLM-5.3-Flash-DGX-Sparks-1104.git}"
# tp3-support: 96f0867 (TP=3 on a switch: scripts/tp3.sh, start-tp3.sh, stop-tp3.sh, tests)
GLM_REF="${GLM1104_REF:-96f0867}"
ENV_EXAMPLE="$ROOT/config/glm53-1104.env.example"

if [ -d "$GLM_DIR/.git" ]; then
  have=$(git -C "$GLM_DIR" remote get-url origin 2>/dev/null || true)
  if [ "$have" != "$GLM_REPO" ]; then
    echo "==> origin: $have -> $GLM_REPO"
    git -C "$GLM_DIR" remote set-url origin "$GLM_REPO"
  fi
  echo "==> updating $GLM_DIR"
  git -C "$GLM_DIR" fetch -q origin
else
  echo "==> cloning $GLM_REPO -> $GLM_DIR"
  git clone -q "$GLM_REPO" "$GLM_DIR"
fi
git -C "$GLM_DIR" checkout -q "$GLM_REF"

if [ ! -f "$GLM_DIR/scripts/local.sh" ]; then
  install -m 0644 "$ENV_EXAMPLE" "$GLM_DIR/scripts/local.sh"
  echo "==> wrote $GLM_DIR/scripts/local.sh (edit WORKER / WORKER2 / FABRIC_PEER / dirs)"
else
  echo "==> keeping existing $GLM_DIR/scripts/local.sh"
fi

if [ -f "$GLM_DIR/scripts/runtime.sh" ] && grep -q "CONTAINER_RT" "$GLM_DIR/scripts/runtime.sh"; then
  echo "==> runtime switch present (rootful podman via CONTAINER_RT/SUDO)"
else
  echo "==> note: recipe runtime.sh without the CONTAINER_RT switch — pin a podman-support commit"
fi

# The gated Ablit weights need a HF token even when they are on disk (start.sh refuses ABLIT=1
# without it). Kept outside the checkout, 0600, loaded by spark-tensorfold-start.
TOKEN_FILE="$HOME/.config/spark/glm53-1104.env"
if [ ! -f "$TOKEN_FILE" ]; then
  mkdir -p "$(dirname "$TOKEN_FILE")"
  cat > "$TOKEN_FILE" <<EOF
# HF token for the gated Ablit weights (Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold-Ablit).
HF_TOKEN=
EOF
  chmod 600 "$TOKEN_FILE"
  echo "==> wrote $TOKEN_FILE — put your HF_TOKEN in it (exported by spark-tensorfold-start)"
else
  echo "==> keeping $TOKEN_FILE"
fi

echo "==> next: edit $GLM_DIR/scripts/local.sh (WORKER, WORKER2, FABRIC_PEER*), then ./start-tp3.sh"
