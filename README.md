# DGX Spark — 3-node TensorFold TP=3 (glm53-1104)

Three NVIDIA DGX Spark units (ASUS Ascent GX10, GB10 Superchip, 128 GB unified
memory each) running **one** serving stack: GLM-5.3-Flash-EXL3 (Ablit) on
MiaAI-Lab's TensorFold native-Zig engine, **TP=3 over the switch fabric**.

> This branch is the 3-node fresh-install setup. The other stacks this repo
> used to ship (vLLM/b12x, MiaAI-native Qwen, the mia-dsv41 and frozen glm53
> TensorFold profiles) were built for the 2-node pair and are **not** included —
> use the `main` branch for those.

| | |
|---|---|
| Engine | `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104` — our fork, branch `tp3-support` (pin `96f0867`) |
| Profile | `glm53-1104`: GLM-5.3-Flash-EXL3 (gated Ablit weights), 1M context (auto), port **8000** |
| Topology | TP=3: rank 0 = head (API), ranks 1-2 = workers on the switch (`WORKER`, `WORKER2`) |
| Fabric | one 200 GbE RoCE rail per Spark on a switch (FABRIC_EXPECT=mesh; a ring is TP=4-only) |
| Runtime | rootful podman ranks under `tensorfold.slice` (CONTAINER_RT=podman) |
| Supervision | `spark-tensorfold.service` + `spark-tensorfold-watchdog.service` (user units, head) |

## Quickstart (head node)

```bash
# 1. repo → head ($HOME/dgx-spark-dual-stack), then:
./scripts/deploy.sh --all --force-config     # scripts, user units, cluster.conf + stack.conf
./scripts/setup-glm1104-recipe.sh            # clone the pinned recipe, write local.sh + token file
$EDITOR ~/glm1104/scripts/local.sh           # WORKER / WORKER2 / FABRIC_PEER(P2)
$EDITOR ~/.config/spark/glm53-1104.env       # HF_TOKEN (gated Ablit weights)
spark-stack-switch tensorfold --apply        # write stack.conf, start engine + watchdog
# first start hashes the checkpoint once (~minutes), then loads; ~30 min budget in the unit
```

Full procedure: [docs/setup-fresh-install.md](docs/setup-fresh-install.md).

## Layout

```
config/
  cluster.conf.template     three Sparks: NODE_IPS .11/.12/.13, TP=3, GLM_WORKERS='1 2'
  stack.conf.template       STACK=tensorfold, TF_PROFILE=glm53-1104
  glm53-1104.env.example    recipe local.sh: WORKER, WORKER2, podman, serving settings
scripts/
  deploy.sh                 head install + worker exporter sync + config templates
  setup-glm1104-recipe.sh   clone/pin the recipe, write local.sh and the token file
  tensorfold-profiles.sh    the one profile (glm53-1104) + its start/stop scripts
  spark-tensorfold-{start,stop,health,watchdog}   stack wrappers (health pings both workers)
  spark-stack-switch        tensorfold selection + unit enablement
  verify-deployment.sh      repo ⇄ live parity check
systemd/
  spark-tensorfold{,-watchdog}.service   user units (head)
  node-exporter.service, nvidia-gpu-exporter.service   exporter units (all nodes)
tools/                      stack-sweep.py, sustained-tps-test.py (unchanged)
dashboards/                 Grafana dashboards (instances: nodes 1-3)
```

The recipe itself ships the TP=3 machinery under `scripts/`:
`tp3.sh` (worker list, mesh probe), `start-tp3.sh` / `stop-tp3.sh` (three
ranks on a switch) and `scripts/tests/tp3.sh`.

## Switching / supervision

- `spark-stack-switch tensorfold --apply` writes `~/.config/spark-vllm/stack.conf`
  (`STACK=tensorfold TF_PROFILE=glm53-1104`), enables and starts
  `spark-tensorfold.service`; the watchdog's readiness gate is `:8000` +
  ping on both worker fabric IPs.
- `systemctl --user status spark-tensorfold spark-tensorfold-watchdog`
- `./scripts/verify-deployment.sh` — parity of the deployed set.
