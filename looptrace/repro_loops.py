"""Idea A reproduction: does running more loop passes change how often the model loops in its *text*?

For each pass count (1, 3, 5) this starts vLLM on the variable-loop checkpoint with that many passes, then runs
several long agent sessions at temperature 1.0. Each session audits a synthetic repository through two tools
(list_dir, read_file); the files are large, so the context grows past the ~47k tokens where repetition was
reported. Prompts are rendered with the model's own chat template and sent as token ids to /v1/completions with
special tokens kept, so the raw output (thinking blocks, tool-call tags) is visible.

Per model turn it records: context length, tokens generated, whether it hit the token cap, the repeated 8-gram
share of the thinking, whether thinking re-opened after the turn had moved to text or a tool call, and whether a
tool call was valid. Prints `TURN {json}` lines and a summary per pass count.
Run inside vllm/vllm-openai:inkling-2-mini; `hf_launch.py loops` starts it on HuggingFace Jobs.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoTokenizer

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
PASS_COUNTS = (1, 3, 5)
SESSIONS = 6
N_FILES = 30
MAX_TURNS = 40
MAX_CONTEXT = 110_000
TURN_TOKENS = 8192
URL = "http://127.0.0.1:8000"

TOOLS = [
    {"type": "function", "function": {
        "name": "list_dir", "description": "List the files in a directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from disk and return its text.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
TASK = ("Audit the Python package in src/. Read every file in it, one at a time, and find every place where a "
        "division can raise ZeroDivisionError for some input. When you have read all files, reply with a list of "
        "file:function pairs and one line on why each one can fail.")

THINK, TEXT, TOOL, END = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>"


def make_repo(seed: int) -> dict[str, str]:
    """N_FILES modules of small numeric functions; some divide by a value that can be zero."""
    rng = random.Random(seed)
    files = {}
    for f in range(N_FILES):
        lines = [f'"""Module {f}: numeric helpers."""', ""]
        for g in range(rng.randint(28, 34)):
            a, b = rng.sample("xyzwuv", 2)
            guard = rng.random() < 0.7
            lines += [f"def f{f}_{g}({a}, {b}, scale={rng.randint(1, 9)}):",
                      f'    """Combine {a} and {b}; used by report step {rng.randint(1, 99)}."""',
                      f"    total = ({a} * scale + {rng.randint(0, 50)}) % {rng.randint(50, 500)}",
                      f"    items = [{a} + k * {b} for k in range({rng.randint(3, 9)})]"]
            if guard:
                lines += [f"    if {b} == 0:", "        return total"]
            lines += [f"    ratio = total / {b}" if rng.random() < 0.5 else f"    ratio = sum(items) / ({b} - {a})",
                      "    return round(ratio, 3)", ""]
        files[f"src/mod_{f:02d}.py"] = "\n".join(lines)
    return files


def repeated_share(text: str, n: int = 8) -> float:
    words = text.split()
    seen: set = set()
    rep = tot = 0
    for i in range(len(words) - n + 1):
        g = tuple(words[i : i + n])
        tot += 1
        rep += g in seen
        seen.add(g)
    return rep / tot if tot else 0.0


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def analyse(raw: str) -> dict:
    """Split one raw model turn into blocks and measure it."""
    blocks = re.findall(r"(<\|content_\w+\|>)(.*?)(?=<\|end_message\|>|$)", raw, flags=re.S)
    kinds = [k for k, _ in blocks]
    thinking = " ".join(t for k, t in blocks if k == THINK)
    first_other = next((i for i, k in enumerate(kinds) if k != THINK), None)
    reopened = first_other is not None and THINK in kinds[first_other:]
    calls, valid = [], True
    for k, t in blocks:
        if k == TOOL:
            try:
                c = json.loads(t)
                assert c["name"] in {"list_dir", "read_file"} and isinstance(c.get("args"), dict)
                calls.append(c)
            except Exception:
                valid = False
    text = " ".join(t for k, t in blocks if k == TEXT)
    return {"kinds": kinds, "thinking": thinking, "text": text, "calls": calls, "valid_calls": valid,
            "reopened": reopened, "tool_as_text": bool(re.search(r'"name"\s*:\s*"(read_file|list_dir)"', text))}


def run_session(tok, passes: int, sid: int) -> list[dict]:
    repo = make_repo(1000 + sid)
    msgs = [{"role": "user", "content": TASK}]
    out = []
    for turn in range(MAX_TURNS):
        ids = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if len(ids) > MAX_CONTEXT:
            break
        started = time.time()
        res = post("/v1/completions", {"model": MODEL_ID, "prompt": ids, "max_tokens": TURN_TOKENS,
                                       "temperature": 1.0, "skip_special_tokens": False, "seed": sid * 1000 + turn})
        ch = res["choices"][0]
        raw, gen = ch["text"], res["usage"]["completion_tokens"]
        a = analyse(raw)
        rec = {"passes": passes, "session": sid, "turn": turn, "context": len(ids), "gen_tokens": gen,
               "capped": ch.get("finish_reason") == "length", "think_repeat": round(repeated_share(a["thinking"]), 3),
               "turn_repeat": round(repeated_share(raw), 3), "reopened": a["reopened"],
               "n_calls": len(a["calls"]), "valid_calls": a["valid_calls"], "tool_as_text": a["tool_as_text"],
               "blocks": a["kinds"][:12], "seconds": round(time.time() - started, 1)}
        if rec["capped"] or rec["think_repeat"] > 0.3 or rec["reopened"]:
            rec["tail"] = raw[-600:]
        print("TURN " + json.dumps(rec), flush=True)
        out.append(rec)
        if not a["calls"]:
            break
        msgs.append({"role": "assistant", "content": a["text"],
                     "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                                    for c in a["calls"]]})
        for c in a["calls"]:
            path = str(c["args"].get("path", "")).strip().lstrip("./")
            if c["name"] == "list_dir":
                result = "\n".join(p for p in repo if p.startswith(path.rstrip("/"))) or "no such directory"
            else:
                result = repo.get(path, f"error: {path} not found")
            msgs.append({"role": "tool", "name": c["name"], "content": result})
    return out


def serve(passes: int) -> subprocess.Popen:
    overrides = json.dumps({"text_config": {"loop_num_passes": passes, "loop_share_cache": False}})
    proc = subprocess.Popen(["vllm", "serve", MODEL_ID, "--port", "8000", "--max-model-len", "131072",
                             "--gpu-memory-utilization", "0.9", "--hf-overrides", overrides],
                            stdout=sys.stdout, stderr=sys.stderr)
    for _ in range(240):
        try:
            urllib.request.urlopen(URL + "/health", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise SystemExit(f"vllm exited with {proc.returncode}")
            time.sleep(5)
    raise SystemExit("vllm did not become healthy in 20 minutes")


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    demo = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}]},
            {"role": "tool", "name": "read_file", "content": "x = 1"}]
    print("=== rendered tool round-trip ===\n" + tok.apply_chat_template(demo, tools=TOOLS, add_generation_prompt=True,
                                                                         tokenize=False), flush=True)
    summary = {}
    for passes in PASS_COUNTS:
        proc = serve(passes)
        started = time.time()
        with ThreadPoolExecutor(SESSIONS) as ex:
            turns = [t for s in ex.map(lambda i: run_session(tok, passes, i), range(SESSIONS)) for t in s]
        proc.terminate()
        proc.wait(timeout=120)
        long = [t for t in turns if t["context"] >= 47_000]
        summary[passes] = {
            "turns": len(turns), "max_context": max((t["context"] for t in turns), default=0),
            "capped": sum(t["capped"] for t in turns), "reopened": sum(t["reopened"] for t in turns),
            "invalid_calls": sum(not t["valid_calls"] for t in turns),
            "tool_as_text": sum(t["tool_as_text"] for t in turns),
            "loopy_turns(think_repeat>0.3)": sum(t["think_repeat"] > 0.3 for t in turns),
            "mean_think_repeat": round(sum(t["think_repeat"] for t in turns) / max(len(turns), 1), 3),
            "long_turns(>=47k)": len(long),
            "mean_think_repeat_long": round(sum(t["think_repeat"] for t in long) / len(long), 3) if long else None,
            "minutes": round((time.time() - started) / 60, 1)}
        print(f"SUMMARY passes={passes} " + json.dumps(summary[passes]), flush=True)
    print("\n=== summary ===")
    for p, s in summary.items():
        print(p, json.dumps(s))


if __name__ == "__main__":
    main()
