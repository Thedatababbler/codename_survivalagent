#!/usr/bin/env python3
"""Fill the slurm templates (deploy/slurm/*.tmpl) from configs/site.yaml. Submits nothing.

    uv run python scripts/slurm_render.py --out outputs/slurm          # writes serve.sbatch, run.sbatch, judge.sbatch

Layouts of the serving job (``slurm.serve.layout``; at most two GPUs):

    one_model_two_gpus   the executor's model on both GPUs (tensor parallel 2), one port
    two_replicas         the executor's model twice, one GPU each, on the ports of backends ``vllm`` and ``vllm_b``
    two_models           the executor's model on GPU 0 (backend ``vllm``) and the judge's on GPU 1 (backend ``vllm_b``)

Job name, partition, time and memory come from the configuration; a model name that is still empty is an error.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra import site as SITE  # noqa: E402

TEMPLATES = ROOT / "deploy" / "slurm"
LAYOUTS = ("one_model_two_gpus", "two_replicas", "two_models")


def render(site: dict | None = None) -> dict[str, str]:
    cfg = site or SITE.load()
    sl, model = cfg["slurm"], cfg["model"]
    serve = sl["serve"]
    gpus = int(serve["gpus"])
    if not 1 <= gpus <= 2 or int(sl["judge"]["gpus"]) > 2:
        raise SystemExit("slurm: at most 2 GPUs")
    if serve["layout"] not in LAYOUTS:
        raise SystemExit(f"slurm.serve.layout: one of {', '.join(LAYOUTS)}")
    ex, ju = model["roles"]["executor"], model["roles"]["judge"]
    for name, r in (("executor", ex), ("judge", ju)):
        if not str(r.get("model") or "").strip():
            raise SystemExit(f"model.roles.{name}.model is empty: the model is the user's to name")
    port = lambda b: int(model["backends"][b]["port"])  # noqa: E731
    if serve["layout"] == "one_model_two_gpus":
        starts = [f'start main "{ex["model"]}" {port("vllm")} {",".join(str(i) for i in range(gpus))} {gpus}']
        ports = [port("vllm")]
    elif gpus != 2:
        raise SystemExit(f"layout {serve['layout']} needs 2 GPUs")
    elif serve["layout"] == "two_replicas":
        starts = [f'start replica0 "{ex["model"]}" {port("vllm")} 0 1', f'start replica1 "{ex["model"]}" {port("vllm_b")} 1 1']
        ports = [port("vllm"), port("vllm_b")]
    else:
        starts = [f'start executor "{ex["model"]}" {port("vllm")} 0 1', f'start judge "{ju["model"]}" {port("vllm_b")} 1 1']
        ports = [port("vllm"), port("vllm_b")]
    common = [f"#SBATCH --{k}={sl[k]}" for k in ("account", "partition", "qos") if str(sl.get(k) or "").strip()]
    flat = {"repo": str(ROOT), "log_dir": str(ROOT / "outputs" / "slurm" / "logs"), "state_dir": str(ROOT / "outputs" / "slurm" / "state"),
            "env_setup": str(sl.get("env_setup") or ""), "sbatch_common": "\n".join(common), "serve_starts": "\n".join(starts),
            "serve_ports": " ".join(str(p) for p in ports), "judge_model": str(ju["model"]),
            "judge_port": str(port(ju["backend"]))}
    for block in ("serve", "run", "judge"):
        for k, v in sl[block].items():
            flat[f"{block}.{k}"] = str(v)
    out = {}
    for t in sorted(TEMPLATES.glob("*.tmpl")):
        text = t.read_text(encoding="utf-8")
        missing = [m for m in re.findall(r"\{\{([\w.]+)\}\}", text) if m not in flat]
        if missing:
            raise SystemExit(f"{t.name}: no value for {', '.join(sorted(set(missing)))}")
        out[t.name.removesuffix(".tmpl")] = re.sub(r"\{\{([\w.]+)\}\}", lambda m: flat[m.group(1)], text)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "slurm"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "state").mkdir(parents=True, exist_ok=True)
    for name, text in render().items():
        (out / name).write_text(text, encoding="utf-8")
        print("wrote", out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
