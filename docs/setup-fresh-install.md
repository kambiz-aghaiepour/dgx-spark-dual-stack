# Fresh install — 3-node DGX Spark, TensorFold glm53-1104, TP=3 (from scratch)

Reproduce the TP3 setup exactly. Assumes three GB10 boxes (DGX Spark / ASUS
Ascent GX10), 128 GB unified memory each, DGX OS 24.04, and a switch with three
200 GbE RoCE-capable legs (MikroTik CRS812/CRS804 class with QSFP-DD cages, or
similar) — one leg per Spark. **No ring**: TP=3 on three Sparks requires every
pair to share a RoCE subnet, i.e. a switch (`FABRIC_EXPECT=mesh`).

## 0. Node layout

| | head (rank 0 + API) | worker (rank 1) | worker (rank 2) |
|---|---|---|---|
| hostname | gx10-01 | gx10-02 | gx10-03 |
| CX7 fabric IP | 192.168.177.11 (+ .178.11 second rail) | 192.168.177.12 (+ .178.12) | 192.168.177.13 (+ .178.13) |
| ConnectX-7 ports | enp1s0f1np1 / enP2p1s0f1np1 (RoCE rocep1s0f1 / roceP2p1s0f1) | same naming | same naming |
| user | kambiz (rootful podman, systemd user units, Linger=yes) | kambiz | kambiz |

## 1. Networking (every Spark on the switch)

One 200 GbE QSFP cable per Spark from the switch leg into the ConnectX-7
(each physical port exposes two PCIe functions: `enp1s0f1np1` + RoCE
`rocep1s0f1`; a second cable on QSFP-B adds `enP2p1s0f1np1` /
`roceP2p1s0f1` — optional rail; both are wired below).

Per node `/etc/netplan/40-cx7.yaml` (`renderer: NetworkManager`; node 3:

```yaml
network:
  version: 2
  ethernets:
    enp1s0f1np1:
      dhcp4: no
      dhcp6: no
      link-local: []
      mtu: 9000
      addresses: [192.168.177.13/24]
    enP2p1s0f1np1:
      dhcp4: no
      dhcp6: no
      link-local: []
      mtu: 9000
      addresses: [192.168.178.13/24]
```

(`.11` head, `.12` worker1). CX-7 hotplug: after the ConnectX-7 is inserted or
after every boot, run the documented plug-in sequence — the udev rule
`90-mtk-hotplug.rules` (package `dgx-spark-mlnx-hotplug`) fires on the platform
controller, but on GB10 the proven requirement is:

```bash
echo 1 > /sys/devices/platform/MTKP0001:00/pcie_hotplug/debug_state
sleep 3
echo 1 > /sys/bus/pci/devices/0000:00:00.0/rescan
echo 1 > /sys/bus/pci/devices/0002:00:00.0/rescan
```

Verify per node: `ls /sys/class/infiniband` (rocep1s0f1, roceP2p1s0f1),
`ip -4 addr`, `ping -c2 192.168.177.11`, `ethtool enp1s0f1np1` (Speed:
200000Mb/s, Link detected: yes).

## 2. Software baseline (all three nodes)

```bash
sudo apt-get install -y podman git ssh ubuntu-drivers   # DGX OS: already present
# ssh keys + passwordless across the cluster:
ssh-keygen -t ed25519 -N ''            # head; copy the pubkey into each worker's authorized_keys
ssh-copy-id gx10-02 gx10-03            # from the head
loginctl enable-linger kambiz          # all three (user units at boot)
# rootful podman + the slice the ranks join:
sudo mkdir -p /etc/systemd/system/tensorfold.slice.d
# (the recipe's docs/PODMAN.md explains the runtime switch; CONTAINER_RT_SUDO=1 needs passwordless sudo -n)
```

### GPU clock cap (cluster policy, all three nodes)

`deploy.sh` installs `nvidia-clock-lock.service` (system unit) on every node; it
pins the GPU graphics clock at **2300 MHz** on boot. Measured A/B on this stack
(2026-12-14): load power 44–48 W → 33–35 W (−25%), peak temp −7 °C, sustained
single-stream decode 57.5 → 60.1 tok/s and 8K prefill unchanged — GB10 decode is
memory-bound, so the ~8% lower core clock is perf-free. All TP ranks must run
the same clock, hence a per-node unit rather than a per-stack flag. Manual
equivalent: `sudo nvidia-smi --lock-gpu-clocks=2300`.

## 3. Archive disk (one 2 TB USB per node, optional but recommended)

The recipe keeps weights in `/srv/mia/glm53-1104` (~176 GiB on each Spark);
give each node an external disk for spare checkpoints. Same procedure as the
2-node setup — short version, per node (after `sudo wipefs -a /dev/sda`):

```bash
sudo pvcreate /dev/sda && sudo vgcreate archive /dev/sda
sudo lvcreate -y -l 100%FREE -n archive archive
sudo mkfs.ext4 -F /dev/mapper/archive-archive
sudo mkdir -p /archive
echo "UUID=$(sudo blkid -s UUID -o value /dev/mapper/archive-archive)  /archive  ext4  defaults,noatime,nofail,x-systemd.device-timeout=10  0  2" | sudo tee -a /etc/fstab
sudo mount /archive && sudo chown kambiz:kambiz /archive
```

ext4 is required (HF cache is symlink-based). `nofail` keeps the nodes booting
with the disk unplugged.

## 4. Head: repo, deploy, recipe

```bash
git clone git@github.com:kambiz-aghaiepour/dgx-spark-dual-stack.git -b tp3 ~/dgx-spark-dual-stack
cd ~/dgx-spark-dual-stack
./scripts/deploy.sh --all --force-config
# cluster.conf now says 3 nodes (.11/.12/.13); stack.conf -> STACK=tensorfold TF_PROFILE=glm53-1104
./scripts/setup-glm1104-recipe.sh      # pins GLM-5.3-Flash-DGX-Sparks-1104 @ 96f0867 (tp3-support)
```

Then edit (both files were written by the setup script):

- `~/glm1104/scripts/local.sh` — `WORKER=kambiz@gx10-02`, `WORKER2=kambiz@gx10-03`,
  `FABRIC_PEER=192.168.177.12`, `FABRIC_PEER2=192.168.177.13` (or leave the peers
  empty: the TP=3 mesh probe finds them from the routes), plus
  `DATA_DIR=/srv/mia/glm53-1104 create it on all three nodes`.
- `~/.config/spark/glm53-1104.env` — `HF_TOKEN=...` (gated Ablit weights;
  `start.sh` refuses `ABLIT=1` without it even when the weights are on disk).

## 5. First start (TP=3, on the switch)

```bash
spark-stack-switch tensorfold --apply
# or watch it directly:
~/glm1104/start-tp3.sh          # DRY_RUN=1 prints the links every rank will use
```

What happens: check both Sparks, build the engine image and send it to each
worker, check the weights (first start downloads ~176 GiB to
`/srv/mia/glm53-1104` on the head and rsyncs a copy to each worker), start one
rank per Spark (rank 0 = head/API), wait for the API and smoke-test it.
`spark-tensorfold-health` (the unit's ExecStartPost) then requires `:8000/v1/models`
**and** a ping to both worker IPs — 30 min budget.

Verify:

```bash
~/glm1104/scripts/tests/tp3.sh            # recipe-side TP=3 checks (offline)
systemctl --user status spark-tensorfold spark-tensorfold-watchdog
curl -s localhost:8000/v1/models
podman ps                                  # glm53-spark on every Spark
./scripts/verify-deployment.sh
```

## 6. Supervision

- Watchdog: `spark-tensorfold-watchdog.service` probes `:8000` (chat completion
  round trip) and restarts the stack after repeated failures; a `~/.spark-vllm-maintenance`
  flag suspends it.
- Stack switch / status: `spark-stack-switch --status`.
- Exporters: `node-exporter.service`, `nvidia-gpu-exporter.service` as user
  units on all three nodes (`deploy.sh --all` installs and enables them on the
  workers).
- GPU clock cap: `nvidia-clock-lock.service` (system unit, every node) holds
  2300 MHz; `systemctl status nvidia-clock-lock` /
  `nvidia-smi --query-gpu=clocks.current.graphics` to check.
