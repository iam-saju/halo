"""Launch a looptrace job on HuggingFace Jobs and print its id.

  python looptrace/hf_launch.py trace   # idea C baseline (baseline_trace.py), Halo image, RTX PRO 6000
  python looptrace/hf_launch.py loops   # idea A reproduction (repro_loops.py), vLLM image, H200
  python looptrace/hf_launch.py smoke   # Halo SFT on configs/sft_smoke.yaml, adapter pushed to a private repo

A script job runs a single `python -c` script, so local imports are pasted in: for `trace`, gen_programs.py goes
above baseline_trace.py with its command-line entry point removed. An SFT job downloads Halo's public source at
HALO_COMMIT (this branch's base, which matches the image version), runs scripts/training/sft.py on the inlined
config, and uploads the output directory to a private model repo. The job gets the local HF token as a secret,
since the dataset and the output repo are private.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from huggingface_hub import get_token, run_job

HERE = Path(__file__).parent
FUTURE = "from __future__ import annotations\n"
MAIN_GUARD = 'if __name__ == "__main__":\n    main()\n'
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"


def script(*names: str) -> str:
    parts = [(HERE / n).read_text().replace(FUTURE, "") for n in names]
    parts[:-1] = [p.replace(MAIN_GUARD, "") for p in parts[:-1]]
    return FUTURE + "\n\n".join(parts)


def sft_command(config: Path, repo: str) -> list[str]:
    text = config.read_text()
    out = re.search(r"^output_dir:\s*(\S+)", text, re.M)
    if not out or "HALO_EOF" in text:
        raise SystemExit(f"{config}: needs an output_dir line and must not contain the heredoc marker")
    fetch = ("import io, tarfile, urllib.request; "
             f"data = urllib.request.urlopen('https://codeload.github.com/whitecircle/halo/tar.gz/{HALO_COMMIT}').read(); "
             "tarfile.open(fileobj=io.BytesIO(data)).extractall('/tmp/src')")
    push = ("import sys; from huggingface_hub import HfApi; a = HfApi(); "
            "a.create_repo(sys.argv[2], private=True, exist_ok=True); "
            "assert a.repo_info(sys.argv[2]).private, 'output repo is public'; "
            "a.upload_folder(folder_path=sys.argv[1], repo_id=sys.argv[2], commit_message='looptrace sft output')")
    bash = f"""set -euo pipefail
python3 -c "{fetch}"
cd /tmp/src/halo-{HALO_COMMIT}
cat > /tmp/run.yaml <<'HALO_EOF'
{text}HALO_EOF
nvidia-smi --query-gpu=name,memory.total --format=csv
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \\
    python scripts/training/sft.py /tmp/run.yaml
find {out.group(1)} -maxdepth 2 -type f -printf '%s %p\\n'
python3 -c "{push}" {out.group(1)} {repo}
echo "pushed to https://huggingface.co/{repo}"
"""
    return ["bash", "-c", bash]


JOBS = {
    "trace": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h", source=("gen_programs.py", "baseline_trace.py")),
    "loops": dict(image="vllm/vllm-openai:inkling-2-mini", flavor="rtx-pro-6000", timeout="100m",
                  source=("repro_loops.py",)),
    "smoke": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="90m", config="configs/sft_smoke.yaml",
                  repo="sajuofficial/looptrace-sft-smoke"),
}

if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv  # print the command, launch nothing
    which, *flavor = [a for a in sys.argv[1:] if a != "--dry-run"]
    spec = dict(JOBS[which])
    if flavor:  # optional GPU override, e.g. `loops rtx-pro-6000`
        spec["flavor"] = flavor[0]
    secrets = None
    if "config" in spec:
        command = sft_command(HERE / spec["config"], spec["repo"])
        secrets = {"HF_TOKEN": get_token()}
    else:
        code = script(*spec["source"])
        compile(code, f"<{which}>", "exec")  # fail here, not on a paid GPU
        command = ["python3", "-c", code]
    if dry_run:
        print(command[-1])
        raise SystemExit
    job = run_job(image=spec["image"], command=command, flavor=spec["flavor"], timeout=spec["timeout"],
                  secrets=secrets, name=f"looptrace-{which}")
    print(job.id, job.url)
