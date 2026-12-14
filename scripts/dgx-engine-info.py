#!/usr/bin/env python3
"""Publish the active DGX inference engine and model as a Prometheus textfile metric.

Runs from the dgx-engine-info systemd user timer. Probes the local engine endpoints
(vLLM/TensorFold 8000, llama.cpp 8080, SGLang 30000, Ollama 11434), detects the
metric family and reads /v1/models, then atomically writes

    dgx_inference_engine_info{engine,model,endpoint} 1

to ~/dgx-metrics/dgx-engine-info.prom, where the node_exporter textfile collector
picks it up. Writes engine="none" (value 0) when nothing answers.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

PORTS = (8000, 8080, 30000, 11434)
FAMILIES = (
    ("tensorfold:", "tensorfold"),
    ("vllm:", "vllm"),
    ("sglang:", "sglang"),
    ("llamacpp:", "llamacpp"),
    ("ollama:", "ollama"),
)
TIMEOUT = 1.5
OUT_DIR = Path.home() / "dgx-metrics"
OUT_FILE = OUT_DIR / "dgx-engine-info.prom"


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
        return response.read().decode("utf-8", "replace")


def detect() -> tuple[str, str, str]:
    for port in PORTS:
        base = f"http://127.0.0.1:{port}"
        try:
            metrics = fetch(f"{base}/metrics")
        except OSError:
            continue
        engine = next((name for prefix, name in FAMILIES if prefix in metrics), "")
        if not engine:
            continue
        model = ""
        try:
            payload = json.loads(fetch(f"{base}/v1/models"))
            entries = payload.get("data") or []
            if entries:
                model = str(entries[0].get("id") or "")
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        if not model and engine == "ollama":
            try:
                payload = json.loads(fetch(f"{base}/api/tags"))
                entries = payload.get("models") or []
                if entries:
                    model = str(entries[0].get("name") or "")
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        return engine, model, base
    return "none", "", ""


def label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def main(argv: list[str]) -> int:
    engine, model, endpoint = detect()
    body = (
        "# HELP dgx_inference_engine_info Active inference engine and model on the DGX head.\n"
        "# TYPE dgx_inference_engine_info gauge\n"
        f'dgx_inference_engine_info{{engine="{label(engine)}",model="{label(model)}",endpoint="{label(endpoint)}"}} '
        f"{0 if engine == 'none' else 1}\n"
    )
    if "--dry-run" in argv:
        sys.stdout.write(body)
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=OUT_DIR, prefix=".dgx-engine-info.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(body)
    os.replace(tmp, OUT_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
