"""Run looptrace/probe.py on one Modal H100, in Halo's Hopper image.

Usage (from the repository root, after `modal setup`):
  modal run looptrace/modal_probe.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

app = modal.App("looptrace-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({"HF_HOME": "/cache/hf", "HALO_IN_CONTAINER": "1"})
    .add_local_file(Path(__file__).parent / "probe.py", "/root/probe.py")
)
cache = modal.Volume.from_name("looptrace-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=60 * 60)
def probe():
    subprocess.run(["python", "/root/probe.py"], check=True)


@app.local_entrypoint()
def main():
    probe.remote()
