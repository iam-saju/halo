"""Launch a looptrace job on Modal instead of HuggingFace Jobs, with the same job names and commands.

  python looptrace/modal_launch.py <job> [--gpu=RTX-PRO-6000] [--dry-run] [-- <script options>]

Every job in hf_launch.JOBS runs here unchanged: the same image, the same bash or `python -c` command, the same
environment. Only the backend differs. The run is detached, so it keeps going after this script exits; follow it
with `modal app logs <app id>` or on modal.com, and stop it with `modal app stop <app id>`.

GPU: RTX-PRO-6000 by default, the card every earlier run used (Blackwell, 96 GB), so the Halo blackwell image and
the batch sizes hold as they are. The local HF token goes in as a Modal secret built in memory at launch; it is
never written to disk or printed. Outputs still go to the private HF repos named in the job table.
"""

from __future__ import annotations

import re
import sys

import modal
from huggingface_hub import get_token

from hf_launch import HALO_IMAGE, HERE, JOBS, script, sft_command, stepwise_command

DEFAULT_GPU = "RTX-PRO-6000"
USD_PER_HOUR = {"RTX-PRO-6000": 3.39, "H100": 4.29, "H200": 4.99, "B200": 7.49}  # modal.com/pricing, Dec 2026


def seconds(timeout: str) -> int:
    m = re.fullmatch(r"(\d+)([hm])", timeout)
    if not m:
        raise SystemExit(f"bad timeout {timeout!r}")
    return int(m.group(1)) * (3600 if m.group(2) == "h" else 60)


def build(which: str, passed: list[str]) -> tuple[dict, list[str]]:
    spec = dict(JOBS[which])
    if "config" in spec:
        if passed:
            raise SystemExit(f"{which} takes no script options")
        if "stages" in spec:
            command = stepwise_command(HERE / spec["config"], spec["repo"], spec["stages"], spec.get("wrapper"))
        else:
            command = sft_command(HERE / spec["config"], spec["repo"], spec.get("wrapper"),
                                  spec.get("script", "scripts/training/sft.py"))
    else:
        code = script(*spec["source"])
        compile(code, f"<{which}>", "exec")  # fail here, not on a paid GPU
        command = ["python3", "-c", code, *passed]
    return spec, command


app = modal.App("looptrace")


def run(command: list[str], env: dict[str, str]) -> None:
    import os
    import subprocess

    subprocess.run(command, env={**os.environ, **env}, check=True)


if __name__ == "__main__":
    ours, passed = sys.argv[1:], []
    if "--" in ours:
        ours, passed = ours[: ours.index("--")], ours[ours.index("--") + 1 :]
    which, *flags = ours
    gpu, dry_run = DEFAULT_GPU, False
    for f in flags:
        if f.startswith("--gpu="):
            gpu = f.split("=", 1)[1]
        elif f == "--dry-run":
            dry_run = True
        else:
            raise SystemExit(f"unknown flag {f}; script options go after `--`")
    spec, command = build(which, passed)
    limit = seconds(spec["timeout"])
    rate = USD_PER_HOUR.get(gpu)
    cap = f"${rate * limit / 3600:.0f}" if rate else "unknown"
    print(f"{which}: {gpu}, image {spec['image']}, timeout {spec['timeout']} (worst case {cap})")
    if dry_run:
        print(command[2] if command[0] == "python3" else command[-1], *passed)
        raise SystemExit

    image = modal.Image.from_registry(spec["image"]).entrypoint([])
    secrets = [modal.Secret.from_dict({"HF_TOKEN": get_token()})] if spec["image"] == HALO_IMAGE else []
    fn = app.function(image=image, gpu=gpu, timeout=limit, secrets=secrets, serialized=True,
                      name=f"looptrace-{which}")(run)
    with modal.enable_output(), app.run(detach=True):
        call = fn.spawn(command, spec.get("env") or {})
        print(f"spawned {call.object_id}; app {app.app_id}")
