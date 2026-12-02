"""Run looptrace/probe.py on one HuggingFace Jobs RTX PRO 6000, in Halo's Blackwell image, and print the job's address.

Usage (after `hf auth login` with a token that has job.write):
  python looptrace/hf_probe.py
  hf jobs logs <job id>
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import run_job

job = run_job(
    image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    command=["python", "-c", (Path(__file__).parent / "probe.py").read_text()],
    flavor="rtx-pro-6000",
    timeout="1h",
    name="looptrace-probe",
)
print(job.id, job.url)
