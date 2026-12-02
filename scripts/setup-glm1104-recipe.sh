#!/bin/bash
# Clone (or refresh) the pinned GLM-5.3-Flash *1104* recipe (MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104) and point it at
# this cluster. The recipe is third-party and lives outside this repo, next to ~/glm53 (the frozen 2x recipe, PR #246).
# The pin is our fork's podman-support branch (upstream PR MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104#88): same
# CONTAINER_RT switch the whole family runs on, rootful podman.
#
# Profile glm53-1104 serves the SAME model id (GLM-5.3-Flash-EXL3) and the SAME port (8000) as profile glm53, so a
# switch between them (<GLM_DIR>/scripts/local.sh notwithstanding) needs no client, proxy or Hermes change. It runs
# under the same one unit, spark-tensorfold.service; spark-stack-switch picks the live profile and boot enablement.
#
#   scripts/setup-glm1104-recipe.sh                    # clone/checkout the pin, write local.sh + token file
#   GLM_DIR=/path scripts/setup-glm1104-recipe.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
GLM_DIR="${SPARK_GLM1104_DIR:-$HOME/glm1104}"
GLM_REPO="${GLM1104_REPO:-https://github.com/kambiz-aghaiepour/GLM-5.3-Flash-DGX-Sparks-1104.git}"
# podman-support: 11d0668 (runtime switch; upstream PR MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104#88)
GLM_REF="${GLM1104_REF:-11d0668}"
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
  echo "==> wrote $GLM_DIR/scripts/local.sh (edit WORKER / FABRIC_PEER / dirs)"
else
  echo "==> keeping existing $GLM_DIR/scripts/local.sh"
fi

# The Ablit weights are gated, and the recipe refuses to start without HF_TOKEN in its environment even when they are
# already on disk. Keep it out of the checkout (a git clone) and the unit file: the start wrapper loads this 0600
# file for the glm53-1104 profile only.
ENVF="${SPARK_GLM1104_ENV:-$HOME/.config/spark/glm53-1104.env}"
if [ ! -f "$ENVF" ]; then
  if tok=$(cat "$HOME/.cache/huggingface/token" 2>/dev/null) && [ -n "$tok" ]; then
    mkdir -p "$(dirname "$ENVF")"
    (umask 077 && printf 'HF_TOKEN=%s\n' "$tok" > "$ENVF")
    echo "==> wrote $ENVF (0600, from ~/.cache/huggingface/token)"
  else
    echo "==> no ~/.cache/huggingface/token: write HF_TOKEN=hf_... into $ENVF before the first start" >&2
  fi
else
  echo "==> keeping existing $ENVF"
fi

echo
echo "Next: edit $GLM_DIR/scripts/local.sh (WORKER / FABRIC_PEER / SERVED_NAME / PORT), then:"
echo "  cd $GLM_DIR && ./scripts/prepare.sh     # builds the native image and downloads the gated ~176 GiB checkpoint"
echo "  cd ~/dgx-spark-dual-stack && spark-stack-switch tensorfold glm53-1104 --apply"
echo "  # (with the old stack still live, benchmark first; the switcher stops the watchdog + old stack for you)"
