#!/bin/bash
# deploy.sh — install the TP3 TensorFold (glm53-1104) orchestration onto the head node.
#
# Usage:
#   ./deploy.sh                 # this node (head): scripts + user units, tensorfold stack
#   ./deploy.sh --all           # also sync the exporter units + GPU clock cap to the workers
#   ./deploy.sh --force-config  # write cluster.conf / stack.conf from the templates
#
# Runtime state is never clobbered silently: an existing ~/.config/spark-vllm/stack.conf or
# cluster.conf is kept unless --force-config is given.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF_DIR="$HOME/.config/spark-vllm"
CLUSTER_CONF="$CONF_DIR/cluster.conf"
STACK_CONF="$CONF_DIR/stack.conf"

# Workers, in rank order (from cluster.conf when present; else the two usual aliases).
if [ -f "$CLUSTER_CONF" ]; then
  # shellcheck source=/dev/null
  . "$CLUSTER_CONF"
  NODES=("${NODES[@]:-gx10-02 gx10-03}")
else
  NODES=(gx10-02 gx10-03)
fi
WORKERS=("${NODES[@]:1}")

ALL=0
FORCE_CONFIG=0
for arg in "$@"; do
  case "$arg" in
    --all) ALL=1 ;;
    --force-config) FORCE_CONFIG=1 ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "deploy.sh: unknown argument: $arg (try --help)" >&2; exit 2 ;;
  esac
done

echo "==> installing scripts -> ~/.local/bin"
install -m 0755 "$HERE"/scripts/{tensorfold-profiles.sh,spark-tensorfold-start,spark-tensorfold-stop,spark-tensorfold-health,spark-tensorfold-watchdog,spark-stack-switch,setup-glm1104-recipe.sh,spark-model-set,spark-model-archive,spark-model-archive.py,migrate-spark-names-once.sh} \
  "$HOME/.local/bin/"
install -m 0755 "$HERE"/scripts/dgx-engine-info.py "$HOME/.local/bin/"

echo "==> installing systemd user units"
mkdir -p "$HOME/.config/systemd/user"
for u in spark-tensorfold.service spark-tensorfold-watchdog.service; do
  install -m 0644 "$HERE/systemd/$u" "$HOME/.config/systemd/user/"
done
systemctl --user daemon-reload
systemctl --user enable spark-tensorfold.service spark-tensorfold-watchdog.service

echo "==> GPU clock cap (system unit, this node)"
sudo -n install -m 0644 "$HERE"/systemd/nvidia-clock-lock.service /etc/systemd/system/ || die "cannot install nvidia-clock-lock.service (needs passwordless sudo)"
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now nvidia-clock-lock.service || echo "==> note: clock lock enable failed (no GPU on this host?)"

if [ "$FORCE_CONFIG" = 1 ]; then
  echo "==> writing $CLUSTER_CONF and $STACK_CONF from templates"
  mkdir -p "$CONF_DIR"
  install -m 0644 "$HERE/config/cluster.conf.template" "$CLUSTER_CONF"
  install -m 0644 "$HERE/config/stack.conf.template" "$STACK_CONF"
fi
if [ ! -e "$CONF_DIR/pairs.conf" ] && [ -e "$HERE/config/pairs.conf.example" ]; then
  install -m 0600 "$HERE/config/pairs.conf.example" "$CONF_DIR/pairs.conf"
  echo "    pairs.conf seeded (engine/TP registry; spark-model-set maintains it)"
fi
[ -f "$CLUSTER_CONF" ] || echo "==> note: no $CLUSTER_CONF (deploy --force-config)"
[ -f "$STACK_CONF" ] || echo "==> note: no $STACK_CONF (deploy --force-config)"

if [ "$ALL" = 1 ]; then
  for w in "${WORKERS[@]}"; do
    echo "==> worker $w: exporter units"
    ssh -o BatchMode=yes -o ConnectTimeout=8 -- "$w" 'mkdir -p ~/.config/systemd/user' || die "cannot reach $w"
    scp -o BatchMode=yes -o ConnectTimeout=8 "$HERE"/systemd/{node-exporter.service,nvidia-gpu-exporter.service} \
      "$w":~/.config/systemd/user/ || die "cannot copy to $w"
    ssh -o BatchMode=yes -o ConnectTimeout=8 -- "$w" \
      'systemctl --user daemon-reload; systemctl --user enable --now node-exporter.service nvidia-gpu-exporter.service' \
      || echo "==> note: enable exporters on $w failed (rootless unit?)"
    echo "==> worker $w: GPU clock cap"
    scp -o BatchMode=yes -o ConnectTimeout=8 "$HERE"/systemd/nvidia-clock-lock.service "$w":/tmp/ || die "cannot copy clock-lock unit to $w"
    ssh -o BatchMode=yes -o ConnectTimeout=8 -- "$w" \
      'sudo -n install -m 0644 /tmp/nvidia-clock-lock.service /etc/systemd/system/ && sudo -n systemctl daemon-reload && sudo -n systemctl enable --now nvidia-clock-lock.service' \
      || echo "==> note: clock lock on $w failed (passwordless sudo there?)"
    ssh -o BatchMode=yes -o ConnectTimeout=8 -- "$w" 'rm -f /tmp/nvidia-clock-lock.service'
  done
  echo "==> note: the recipe itself provisions the ranks (image push + weights over the link) on first start-tp3.sh"
fi

echo "==> done. Then: $(basename "$HERE")/scripts/setup-glm1104-recipe.sh, spark-stack-switch tensorfold --apply"
