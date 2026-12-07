# TensorFold stack — glm53-1104, TP=3 on a switch

The only stack this branch ships: GLM-5.3-Flash-EXL3 (gated Ablit weights) on
MiaAI-Lab's native-Zig TensorFold engine, TP=3 across three Sparks. The other
engine deployments (b12x/vLLM DeepSeek, MiaAI-native Qwen, the mia-dsv41 and
frozen glm53 profiles) were 2-node setups and live on the `main` branch.

## Architecture

```
head gx10-01 (rank 0 + API, :8000) ── switch (RoCE, one 200G rail per Spark) ──┐
   │  engine image + weights (rsync)                                           │
worker gx10-02 (rank 1, glm53-spark container) ────────────────────────────────┤
worker gx10-03 (rank 2, glm53-spark container) ────────────────────────────────┘
spark-tensorfold.service (user unit, oneshot) ── start-tp3.sh
spark-tensorfold-watchdog.service (probes :8000, restarts the unit)
```

One systemd user unit (`spark-tensorfold.service`) runs the profile
`stack.conf` names; `spark-stack-switch` keeps boot enablement in step. The
watchdog is stack-aware and only acts while `STACK=tensorfold`.

## The recipe and the TP=3 machinery

The recipe is our fork
[`kambiz-aghaiepour/GLM-5.3-Flash-DGX-Sparks-1104`](https://github.com/kambiz-aghaiepour/GLM-5.3-Flash-DGX-Sparks-1104),
pinned at `96f0867` (branch `tp3-support`). TP=3 support in it:

- `scripts/tp3.sh` — the TP=3 library (worker list `GLM_WORKERS='1 2'`,
  `tp3_validate()` requires TP=3 + `FABRIC_EXPECT=mesh` + two workers);
  sourced on top of the TP=4 machinery.
- `start-tp3.sh` / `stop-tp3.sh` — the three-rank start/stop on a switch
  (rank 0 = head, ranks 1-2 = `WORKER` / `WORKER2`); they run the proven TP=4
  path with TP=3, `FABRIC_EXPECT=mesh` (no ring at three ranks).
- `scripts/tests/tp3.sh` — offline checks of the worker lists, stop order and
  script wiring.

Engine support for world size 3 is built in (TP=3 kernel paths and tests in the
recipe's engine sources). The recipe remains "experimental, not yet run" for
TP=3 — benchmark before promoting: fit math (`CONTEXT=auto`, `PARALLEL=4`,
`MEMORY_RESERVE_GIB=6.5`) now spans three 128 GB units.

## Files (this branch)

| File | Role |
|---|---|
| `config/cluster.conf.template` | 3 IPs, TP=3, GLM_WORKERS |
| `config/stack.conf.template` | `STACK=tensorfold TF_PROFILE=glm53-1104` |
| `config/glm53-1104.env.example` | → recipe `scripts/local.sh` (WORKER, WORKER2, podman, DRAFTER=mtp) |
| `scripts/tensorfold-profiles.sh` | the single profile + its start/stop script names |
| `scripts/spark-tensorfold-start|stop` | wrappers that exec `start-tp3.sh` / `stop-tp3.sh` |
| `scripts/spark-tensorfold-health` | gates on `:8000` + ping both workers (`.12` `.13`) |
| `scripts/spark-tensorfold-watchdog` | probes `:8000` chat completions, restarts the unit |
| `scripts/setup-glm1104-recipe.sh` | pin the fork, write `local.sh` + token file |
| `systemd/spark-tensorfold*.service` | the user unit + watchdog |

Serving details: `SERVED_NAME=GLM-5.3-Flash-EXL3`, port 8000, no API key by
default (LAN exposure deliberate), `ABLIT=1` (gated weights),
`DATA_DIR=/srv/mia/glm53-1104`, `WORKER_WEIGHTS=rsync`, `DRAFTER=mtp`.
