#!/bin/bash
# migrate-spark-names-once.sh — one-time on-host rename: spark-model-* -> spark-model-*.
#
# Run ONCE on the head node (gx10-01) from a fresh checkout of this repo:
#   ./scripts/migrate-spark-names-once.sh
#
# What it does, without touching any running service:
#   1. installs the renamed bins from this checkout into ~/.local/bin
#   2. renames the old spark-model-* bins to <name>.vllm.bak (nothing deletes them)
#   3. moves the selector venv ~/.local/share/vllm-tui -> spark-tui (fallback kept)
#   4. writes ~/.config/spark/cluster.conf from the template when absent
#   5. seeds ~/.config/spark-vllm/pairs.conf with the currently parked vLLM model
#   6. rewrites node.conf NODE=worker -> the TP2 worker hostname (legacy values keep working)
#   7. copies the archive helper to the TP2/TP3 workers so cross-node ops keep resolving
#   8. syntax-checks every installed python/bash entry
#
# Idempotent: re-running is a no-op. No systemd unit is stopped or restarted; the
# running TensorFold stack and its watchdog are untouched.
set -euo pipefail

HERE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
BIN="$HOME/.local/bin"
WORKERS="${SPARK_MIGRATE_WORKERS:-gx10-02 gx10-03}"

echo "==> 1. installing renamed bins from $HERE"
install -m 0755 "$HERE"/scripts/spark-model-set "$BIN/"
install -m 0755 "$HERE"/scripts/spark-model-archive "$BIN/"
install -m 0755 "$HERE"/scripts/spark-model-archive.py "$BIN/"
install -m 0644 "$HERE"/scripts/spark-model-select.py "$BIN/"
install -m 0644 "$HERE"/scripts/spark-model-add.py "$BIN/"
rm -f "$BIN/spark-model-select"
install -m 0755 "$HERE"/scripts/spark-model-select "$BIN/spark-model-select"

echo "==> 2. backing up legacy names"
for f in spark-model-add.py spark-model-archive spark-model-archive.py \
         spark-model-select spark-model-select.py spark-model-set; do
  old="$BIN/${f/spark-model/vllm-model}"
  [ -e "$old" ] && ! [ -e "$old.vllm.bak" ] && { mv "$old" "$old.vllm.bak"; echo "    $old -> $old.vllm.bak"; } || true
done

echo "==> 3. selector venv"
if [ -d "$HOME/.local/share/vllm-tui" ] && ! [ -e "$HOME/.local/share/spark-tui" ]; then
  mv "$HOME/.local/share/vllm-tui" "$HOME/.local/share/spark-tui"
  echo "    vllm-tui -> spark-tui"
fi

echo "==> 4. cluster.conf"
if [ ! -e "$HOME/.config/spark/cluster.conf" ]; then
  mkdir -p "$HOME/.config/spark"
  install -m 0644 "$HERE"/config/cluster.conf.template "$HOME/.config/spark/cluster.conf"
  echo "    written from template - EDIT the node names to this site's hosts"
else
  echo "    keeping existing"
fi

echo "==> 5. pairs.conf seed"
PAIRS="$HOME/.config/spark-vllm/pairs.conf"
if [ ! -e "$PAIRS" ] && [ -f "$HOME/.config/spark-vllm/model.conf" ]; then
  id=$(sed -n 's/^MODEL_ID=//p' "$HOME/.config/spark-vllm/model.conf" | head -1)
  if [ -n "$id" ]; then
    eng=b12x; case "$id" in *Qwen3.8-Flash-Next-NVFP4*) eng=miaai ;; esac
    install -m 0600 /dev/null "$PAIRS"
    printf "# seeded by migrate-spark-names-once.sh\n[%s]\nengine=%s\ntp=2\n" "$id" "$eng" >> "$PAIRS"
    echo "    $id engine=$eng tp=2"
  fi
fi

echo "==> 6. node.conf legacy values"
NC="$HOME/.config/spark-vllm/node.conf"
if [ -f "$NC" ] && grep -q '^NODE=worker$' "$NC"; then
  sed -i 's/^NODE=worker$/NODE=gx10-02/' "$NC"; echo "    NODE=worker -> gx10-02"
fi

echo "==> 7. helper on workers"
for w in $WORKERS; do
  if ssh -o BatchMode=yes -o ConnectTimeout=6 "$w" true 2>/dev/null; then
    scp -q "$HERE/scripts/spark-model-archive.py" "$w:.local/bin/spark-model-archive.py" \
      && echo "    $w: spark-model-archive.py installed"
  else
    echo "    $w unreachable - run step 7 there later or use deploy.sh --all" >&2
  fi
done

echo "==> 8. syntax gates"
python3 -m py_compile "$BIN/spark-model-archive.py" "$BIN/spark-model-select.py" "$BIN/spark-model-add.py"
for s in spark-model-set spark-model-archive spark-model-select; do bash -n "$BIN/$s"; done
echo "    all installed entries parse"

echo "DONE - spark-model-* are now spark-model-*; old names remain as *.vllm.bak"
echo "No service was stopped; the running stack keeps serving."
