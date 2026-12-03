"""Launch a looptrace job on HuggingFace Jobs and print its id.

  python looptrace/hf_launch.py trace   # idea C baseline (baseline_trace.py), Halo image, RTX PRO 6000
  python looptrace/hf_launch.py loops   # idea A reproduction (repro_loops.py), vLLM image, H200

The job runs a single `python -c` script, so local imports are pasted in: for `trace`, gen_programs.py goes
above baseline_trace.py with its command-line entry point removed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import run_job

HERE = Path(__file__).parent
FUTURE = "from __future__ import annotations\n"
MAIN_GUARD = 'if __name__ == "__main__":\n    main()\n'


def script(*names: str) -> str:
    parts = [(HERE / n).read_text().replace(FUTURE, "") for n in names]
    parts[:-1] = [p.replace(MAIN_GUARD, "") for p in parts[:-1]]
    return FUTURE + "\n\n".join(parts)


JOBS = {
    "trace": dict(image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0", flavor="rtx-pro-6000", timeout="1h",
                  source=("gen_programs.py", "baseline_trace.py")),
    "loops": dict(image="vllm/vllm-openai:inkling-2-mini", flavor="rtx-pro-6000", timeout="100m",
                  source=("repro_loops.py",)),
}

if __name__ == "__main__":
    which = sys.argv[1]
    spec = dict(JOBS[which])
    if len(sys.argv) > 2:  # optional GPU override, e.g. `loops rtx-pro-6000`
        spec["flavor"] = sys.argv[2]
    code = script(*spec["source"])
    compile(code, f"<{which}>", "exec")  # fail here, not on a paid GPU
    job = run_job(image=spec["image"], command=["python3", "-c", code], flavor=spec["flavor"],
                  timeout=spec["timeout"], name=f"looptrace-{which}")
    print(job.id, job.url)
