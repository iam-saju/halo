"""Launch a looptrace job on HuggingFace Jobs and print its id.

  python looptrace/hf_launch.py score [-- <score_trace.py options>]   # no-CoT tracing scores, Halo image
  python looptrace/hf_launch.py loops   # idea A reproduction (repro_loops.py), vLLM image
  python looptrace/hf_launch.py smoke   # Halo SFT on configs/sft_smoke.yaml, output pushed to a private repo
  python looptrace/hf_launch.py run1    # Halo SFT on configs/sft_run1.yaml, output pushed to a private repo
  python looptrace/hf_launch.py run2    # run1 with a random pass count per forward (sft_random_passes.py)
  python looptrace/hf_launch.py gates   # run2 plus full training of the message gates between passes
Flags before `--`: `--flavor=<gpu>` overrides the GPU, `--dry-run` prints the command and launches nothing.

A script job runs a single `python -c` script, so local imports are pasted in: for `score`, gen_programs.py goes
above score_trace.py with its command-line entry point removed. An SFT job downloads Halo's public source at
HALO_COMMIT (this branch's base, which matches the image version), runs scripts/training/sft.py on the inlined
config, and uploads the output directory to a private model repo. Halo-image jobs get the local HF token as a
secret, since the dataset, the adapters and the output repos are private.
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


def sft_command(config: Path, repo: str, wrapper: str | None = None) -> list[str]:
    text = config.read_text()
    wrapped = (HERE / wrapper).read_text() if wrapper else None
    out = re.search(r"^output_dir:\s*(\S+)", text, re.M)
    if not out or "HALO_EOF" in text or (wrapped and "HALO_EOF" in wrapped):
        raise SystemExit(f"{config}: needs an output_dir line, and no inlined file may contain the heredoc marker")
    launch = "scripts/training/sft.py /tmp/run.yaml"
    wrapper_file = ""
    if wrapped:
        wrapper_file = f"cat > /tmp/wrapper.py <<'HALO_EOF'\n{wrapped}HALO_EOF\n"
        launch = f"/tmp/wrapper.py {launch}"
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
{wrapper_file}nvidia-smi --query-gpu=name,memory.total --format=csv
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD \\
    python {launch}
find {out.group(1)} -maxdepth 2 -type f -printf '%s %p\\n'
python3 -c "{push}" {out.group(1)} {repo}
echo "pushed to https://huggingface.co/{repo}"
"""
    return ["bash", "-c", bash]


JOBS = {
    "score": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h", source=("gen_programs.py", "score_trace.py")),
    "loops": dict(image="vllm/vllm-openai:inkling-2-mini", flavor="rtx-pro-6000", timeout="100m",
                  source=("repro_loops.py",)),
    "smoke": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="90m", config="configs/sft_smoke.yaml",
                  repo="sajuofficial/looptrace-sft-smoke"),
    "run1": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="2h", config="configs/sft_run1.yaml",
                 repo="sajuofficial/looptrace-sft-run1"),
    "run2": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="2h", config="configs/sft_run2.yaml",
                 repo="sajuofficial/looptrace-sft-run2", wrapper="sft_random_passes.py"),
    "gates": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="2h", config="configs/sft_gates.yaml",
                  repo="sajuofficial/looptrace-sft-gates", wrapper="sft_random_passes.py"),
}

if __name__ == "__main__":
    ours, passed = sys.argv[1:], []
    if "--" in ours:
        ours, passed = ours[: ours.index("--")], ours[ours.index("--") + 1 :]
    which, *flags = ours
    spec = dict(JOBS[which])
    dry_run = "--dry-run" in flags
    for f in flags:
        if f.startswith("--flavor="):
            spec["flavor"] = f.split("=", 1)[1]
        elif f != "--dry-run":
            raise SystemExit(f"unknown flag {f}; script options go after `--`")
    if "config" in spec:
        if passed:
            raise SystemExit(f"{which} takes no script options")
        command = sft_command(HERE / spec["config"], spec["repo"], spec.get("wrapper"))
    else:
        code = script(*spec["source"])
        compile(code, f"<{which}>", "exec")  # fail here, not on a paid GPU
        command = ["python3", "-c", code, *passed]
    secrets = {"HF_TOKEN": get_token()} if spec["image"] == HALO_IMAGE else None
    if dry_run:
        print(command[2] if command[0] == "python3" else command[-1], *passed)
        raise SystemExit
    job = run_job(image=spec["image"], command=command, flavor=spec["flavor"], timeout=spec["timeout"],
                  secrets=secrets, name=f"looptrace-{which}")
    print(job.id, job.url)
