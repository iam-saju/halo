"""Launch a looptrace job on HuggingFace Jobs and print its id.

  python looptrace/hf_launch.py score [-- <score_trace.py options>]   # no-CoT tracing scores, Halo image
  python looptrace/hf_launch.py patch -- --adapter R   # causal swap of the state between loop passes
  python looptrace/hf_launch.py sample -- --adapter R --push D   # RL groups sampled from an adapter
  python looptrace/hf_launch.py loops   # idea A reproduction (repro_loops.py), vLLM image
  python looptrace/hf_launch.py smoke   # Halo SFT on configs/sft_smoke.yaml, output pushed to a private repo
  python looptrace/hf_launch.py run1    # Halo SFT on configs/sft_run1.yaml, output pushed to a private repo
  python looptrace/hf_launch.py run2    # run1 with a random pass count per forward (sft_random_passes.py)
  python looptrace/hf_launch.py gates   # run2 plus full training of the message gates between passes
  python looptrace/hf_launch.py stepwise   # idea C: 4-stage stepwise internalisation, each stage warm-started
  python looptrace/hf_launch.py control4 | stepwise8 | stepwise_p5   # step 1: control, 8 stages, 5 passes
  python looptrace/hf_launch.py passsup_smoke | passsup   # pass-aligned step supervision
  python looptrace/hf_launch.py depth   # depth-matched passes: depth + 1 passes per program
  python looptrace/hf_launch.py frontier | grpo   # step 2 big SFT run, step 3 offline GRPO
  python looptrace/hf_launch.py iit   # pass supervision plus interchange intervention training (sft_iit.py)
  python looptrace/hf_launch.py iit2 | carry   # IIT on every forward; plus carry.py's gate
  python looptrace/hf_launch.py grpo_smoke   # 6 offline-GRPO steps on synthetic groups, warm-started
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


FETCH_HALO = ("import io, tarfile, urllib.request; "
              f"data = urllib.request.urlopen('https://codeload.github.com/whitecircle/halo/tar.gz/{HALO_COMMIT}').read(); "
              "tarfile.open(fileobj=io.BytesIO(data)).extractall('/tmp/src')")
PUSH = ("import sys; from huggingface_hub import HfApi; a = HfApi(); "
        "a.create_repo(sys.argv[2], private=True, exist_ok=True); "
        "assert a.repo_info(sys.argv[2]).private, 'output repo is public'; "
        "a.upload_folder(folder_path=sys.argv[1], repo_id=sys.argv[2], path_in_repo=sys.argv[3] or None, "
        "commit_message='looptrace sft output')")
RUN_SFT = "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD python"


def heredoc(path: str, text: str) -> str:
    if "HALO_EOF" in text:
        raise SystemExit(f"{path}: an inlined file may not contain the heredoc marker")
    return f"cat > {path} <<'HALO_EOF'\n{text}HALO_EOF\n"


def output_dir(text: str, config: Path) -> str:
    out = re.search(r"^output_dir:\s*(\S+)", text, re.M)
    if not out:
        raise SystemExit(f"{config}: needs an output_dir line")
    return out.group(1)


def sft_command(config: Path, repo: str, wrapper: str | tuple[str, ...] | None = None,
                script: str = "scripts/training/sft.py") -> list[str]:
    text = config.read_text()
    out = output_dir(text, config)
    launch = f"{script} /tmp/run.yaml"
    wrapper_file = ""
    names = [wrapper] if isinstance(wrapper, str) else list(wrapper or ())
    for i, name in enumerate(names):
        wrapper_file += heredoc(f"/tmp/wrapper{i}.py", (HERE / name).read_text())
    launch = " ".join(f"/tmp/wrapper{i}.py" for i in range(len(names))) + f" {launch}"
    if names:  # wrappers import these from their own folder
        for dep in ("chains.py", "gen_programs.py", "patch_passes.py", "carry.py"):
            wrapper_file += heredoc(f"/tmp/{dep}", (HERE / dep).read_text())
    bash = f"""set -euo pipefail
python3 -c "{FETCH_HALO}"
cd /tmp/src/halo-{HALO_COMMIT}
{heredoc("/tmp/run.yaml", text)}{wrapper_file}nvidia-smi --query-gpu=name,memory.total --format=csv
{RUN_SFT} {launch}
find {out} -maxdepth 2 -type f -printf '%s %p\\n'
python3 -c "{PUSH}" {out} {repo} ""
echo "pushed to https://huggingface.co/{repo}"
"""
    return ["bash", "-c", bash]


def stepwise_command(config: Path, repo: str, stages: int, wrapper: str | None = None) -> list[str]:
    """Stages s0..s{stages-1} of the stepwise curriculum in one job: `STAGE` in the config names the stage, every
    stage after s0 starts from the previous stage's adapter (sft_warm_start.py), and each pushes to repo/<stage>.
    A `wrapper` runs inside the warm start, around Halo's SFT script."""
    text = config.read_text()
    out = output_dir(text, config)
    if "STAGE" not in out:
        raise SystemExit(f"{config}: output_dir must contain STAGE")
    wrapper_file = heredoc("/tmp/wrapper.py", (HERE / wrapper).read_text()) if wrapper else ""
    sft = f"{'/tmp/wrapper.py ' if wrapper else ''}scripts/training/sft.py /tmp/run.yaml"
    bash = f"""set -euo pipefail
python3 -c "{FETCH_HALO}"
cd /tmp/src/halo-{HALO_COMMIT}
{heredoc("/tmp/template.yaml", text)}{heredoc("/tmp/warm_start.py", (HERE / "sft_warm_start.py").read_text())}{wrapper_file}nvidia-smi --query-gpu=name,memory.total --format=csv
for s in $(seq 0 {stages - 1}); do
  sed "s/STAGE/s$s/g" /tmp/template.yaml > /tmp/run.yaml
  echo "=== stage s$s ==="
  if [ "$s" = 0 ]; then
    {RUN_SFT} {sft}
  else
    WARM_START_ADAPTER={out.replace("STAGE", "s$((s - 1))")} {RUN_SFT} /tmp/warm_start.py {sft}
  fi
  find {out.replace("STAGE", "s$s")} -maxdepth 2 -type f -printf '%s %p\\n'
  python3 -c "{PUSH}" {out.replace("STAGE", "s$s")} {repo} s$s
  echo "pushed stage s$s to https://huggingface.co/{repo}"
done
"""
    return ["bash", "-c", bash]


JOBS = {
    "score": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h",
                  source=("gen_programs.py", "carry.py", "score_trace.py")),
    "patch": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h", source=("gen_programs.py", "carry.py", "patch_passes.py")),
    "general": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="4h", source=("general_check.py",)),
    "replay_data": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="4h", source=("build_replay_data.py",)),
    "sample": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h", source=("gen_programs.py", "sample_grpo.py")),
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
    "stepwise": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="5h", config="configs/sft_stepwise.yaml",
                     repo="sajuofficial/looptrace-sft-stepwise", stages=4),
    "control4": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="3h", config="configs/sft_control4.yaml",
                     repo="sajuofficial/looptrace-sft-control4"),
    "stepwise8": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="5h", config="configs/sft_stepwise8.yaml",
                      repo="sajuofficial/looptrace-sft-stepwise8", stages=8),
    "stepwise_p5": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="6h", config="configs/sft_stepwise_p5.yaml",
                        repo="sajuofficial/looptrace-sft-stepwise-p5", stages=4, wrapper="sft_random_passes.py",
                        env={"PASS_CHOICES": "5"}),
    "grpo_smoke": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h", config="configs/grpo_smoke.yaml",
                       repo="sajuofficial/looptrace-grpo-smoke-out", wrapper="sft_warm_start.py",
                       script="scripts/training/grpo/offline.py",
                       env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-stepwise:s3/checkpoint-229"}),
    # step 2: set PASS_CHOICES to "5" (and --flavor) after E3 if training at 5 passes wins
    "frontier": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="8h", config="configs/sft_frontier.yaml",
                     repo="sajuofficial/looptrace-sft-frontier", wrapper=("sft_warm_start.py", "sft_random_passes.py"),
                     env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-control4:checkpoint-916",
                          "PASS_CHOICES": "3"}),
    "replay": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="4h", config="configs/sft_replay.yaml",
                   repo="sajuofficial/looptrace-sft-replay", wrapper=("sft_warm_start.py", "sft_random_passes.py"),
                   env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-frontier:checkpoint-1562",
                        "PASS_CHOICES": "3"}),
    "depth": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="8h", config="configs/sft_depth.yaml",
                  repo="sajuofficial/looptrace-sft-depth", wrapper=("sft_warm_start.py", "sft_depth_passes.py"),
                  env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-frontier:checkpoint-1562"}),
    "passsup": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="10h", config="configs/sft_passsup.yaml",
                    repo="sajuofficial/looptrace-sft-passsup", wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                    env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-frontier:checkpoint-1562", "PASS_CAP": "9"}),
    "passsup_smoke": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h",
                          config="configs/sft_passsup_smoke.yaml", repo="sajuofficial/looptrace-sft-passsup-smoke",
                          wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                          env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-frontier:checkpoint-1562",
                               "CHECK_EQUIVALENCE": "1"}),
    "passsup2": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="12h", config="configs/sft_passsup2.yaml",
                     repo="sajuofficial/looptrace-sft-passsup2", wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                     env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825",
                              "WARM_START_NEW_MODULES_TO_SAVE": "1", "PASS_CAP": "16", "OVER_PASSES": "3",
                              "MESSAGE_NOISE": "0.02", "CHANNEL_LR_SCALE": "0.03",
                              "GROUP_CLIP": "1.0,0.5", "DETACH_EVERY": "3"}),
    "passsup2_smoke": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h",
                           config="configs/sft_passsup2_smoke.yaml", repo="sajuofficial/looptrace-sft-passsup2-smoke",
                           wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                           env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825",
                              "WARM_START_NEW_MODULES_TO_SAVE": "1", "PASS_CAP": "16", "OVER_PASSES": "3",
                              "MESSAGE_NOISE": "0.02", "CHANNEL_LR_SCALE": "0.03",
                              "GROUP_CLIP": "1.0,0.5", "DETACH_EVERY": "3"}),
    "passsup2_d8": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h", config="configs/sft_passsup2_d8.yaml",
                        repo="sajuofficial/looptrace-sft-passsup2-d8", wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                        env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825",
                             "WARM_START_NEW_MODULES_TO_SAVE": "1", "PASS_CAP": "12", "OVER_PASSES": "3",
                             "MESSAGE_NOISE": "0.02", "CHANNEL_LR_SCALE": "0.1", "GROUP_CLIP": "1.0,0.5",
                             "DETACH_EVERY": "3"}),
    "passsup_routers": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h",
                            config="configs/sft_passsup_routers.yaml", repo="sajuofficial/looptrace-sft-passsup-routers",
                            wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                            env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825",
                                 "WARM_START_NEW_MODULES_TO_SAVE": "1", "PASS_CAP": "9"}),
    "passsup_shared": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h",
                           config="configs/sft_passsup_shared.yaml", repo="sajuofficial/looptrace-sft-passsup-shared",
                           wrapper=("sft_warm_start.py", "sft_pass_supervision.py", "sft_shared_expert.py"),
                           env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825", "PASS_CAP": "9",
                                "SHARED_EXPERT_DIM": "512", "SHARED_EXPERT_LR_SCALE": "1"}),
    "passsup_control": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="1h",
                            config="configs/sft_passsup_control.yaml", repo="sajuofficial/looptrace-sft-passsup-control",
                            wrapper=("sft_warm_start.py", "sft_pass_supervision.py"),
                            env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825", "PASS_CAP": "9"}),
    "iit": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="2h", config="configs/sft_iit.yaml",
                repo="sajuofficial/looptrace-sft-iit",
                wrapper=("sft_warm_start.py", "sft_pass_supervision.py", "sft_iit.py"),
                env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825", "PASS_CAP": "9",
                     "IIT_PROB": "0.5", "IIT_MAX_DEPTH": "3"}),
    "iit2": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="4h", config="configs/sft_iit2.yaml",
                 repo="sajuofficial/looptrace-sft-iit2",
                 wrapper=("sft_warm_start.py", "sft_pass_supervision.py", "sft_iit.py"),
                 env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825", "PASS_CAP": "9",
                      "IIT_PROB": "1.0", "IIT_MAX_DEPTH": "3"}),
    "carry": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="4h", config="configs/sft_carry.yaml",
                  repo="sajuofficial/looptrace-sft-carry",
                  wrapper=("sft_warm_start.py", "sft_pass_supervision.py", "sft_iit.py"),
                  env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-passsup:checkpoint-825",
                       "WARM_START_NEW_MODULES_TO_SAVE": "1", "PASS_CAP": "9", "CARRY_GATE": "1", "HALO_ALLOW_MISSING_CHECKPOINT_KEYS": "1",
                       "CHANNEL_LR_SCALE": "100", "DETACH_EVERY": "3", "IIT_PROB": "1.0", "IIT_MAX_DEPTH": "3"}),
    "carry_hold": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="6h", config="configs/sft_carry_hold.yaml",
                       repo="sajuofficial/looptrace-sft-carry-hold",
                       wrapper=("sft_warm_start.py", "sft_pass_supervision.py", "sft_iit.py"),
                       env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-carry:checkpoint-400",
                            "PASS_CAP": "12", "OVER_PASSES": "3", "CARRY_GATE": "1", "CARRY_GATE_KEEP": "1",
                            "HALO_ALLOW_MISSING_CHECKPOINT_KEYS": "1", "CHANNEL_LR_SCALE": "100",
                            "DETACH_EVERY": "3", "IIT_PROB": "1.0", "IIT_MAX_DEPTH": "6"}),
    "grpo": dict(image=HALO_IMAGE, flavor="rtx-pro-6000", timeout="4h", config="configs/grpo_run1.yaml",
                 repo="sajuofficial/looptrace-grpo-run1", wrapper="sft_warm_start.py",
                 script="scripts/training/grpo/offline.py",
                 env={"WARM_START_ADAPTER": "sajuofficial/looptrace-sft-control4:checkpoint-916"}),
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
        if "stages" in spec:
            command = stepwise_command(HERE / spec["config"], spec["repo"], spec["stages"], spec.get("wrapper"))
        else:
            command = sft_command(HERE / spec["config"], spec["repo"], spec.get("wrapper"),
                                  spec.get("script", "scripts/training/sft.py"))
    else:
        code = script(*spec["source"])
        compile(code, f"<{which}>", "exec")  # fail here, not on a paid GPU
        command = ["python3", "-c", code, *passed]
    secrets = {"HF_TOKEN": get_token()} if spec["image"] == HALO_IMAGE else None
    if dry_run:
        print(command[2] if command[0] == "python3" else command[-1], *passed)
        raise SystemExit
    job = run_job(image=spec["image"], command=command, flavor=spec["flavor"], timeout=spec["timeout"],
                  secrets=secrets, env=spec.get("env"), name=f"looptrace-{which}")
    print(job.id, job.url)
