"""First look at the variable-loop model on one Modal GPU: how the pass count is set, what the chat template
renders, and what it answers on a few code-tracing and tool-call prompts at 1, 3 and 5 passes.

It trains nothing and prints everything, so the next scripts can be written against what the model really does.

Usage (from the repository root, after `modal setup`):
  modal run looptrace/modal_probe.py
"""

from __future__ import annotations

import modal

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
PASS_COUNTS = (1, 3, 5)

app = modal.App("looptrace-probe")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").env(
    {"HF_HOME": "/cache/hf", "HALO_IN_CONTAINER": "1"}
)
cache = modal.Volume.from_name("looptrace-hf-cache", create_if_missing=True)

TRACE_PROMPTS = [
    # (code, variable, answer) at dependency depth 2, 5 and 9
    ("a = 5\nb = 3\na = (a + b) % 100\nb = (a * 2) % 100", "b", "16"),
    ("x = 4\ny = 7\nx = (x + y) % 100\ny = (y - x) % 100\nx = (x * 3) % 100\ny = (x + y + 2) % 100\nx = (x - y) % 100", "x", "2"),
    (
        "p = 2\nq = 9\nfor _ in range(3):\n    p = (p + q + 1) % 100\n    q = (q + p) % 100\n"
        "p = (p * 2) % 100\nq = (q - p) % 100\np = (p + q) % 100",
        "p",
        None,  # filled by running the code
    ),
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk and return its text.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    }
]
TOOL_PROMPTS = ["Show me what is in config/settings.toml.", "Open README.md and tell me the first heading."]


def repeated_share(text: str, n: int = 8) -> float:
    """Share of n-word windows that already appeared earlier in the same text."""
    words = text.split()
    seen: set[tuple[str, ...]] = set()
    repeats = total = 0
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        total += 1
        repeats += gram in seen
        seen.add(gram)
    return repeats / total if total else 0.0


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=60 * 60)
def probe():
    import time

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    tokenizer = processor.tokenizer
    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"loaded {type(model).__name__} in {time.time() - started:.0f} s, "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB on the GPU")

    text_config = getattr(model.config, "text_config", model.config)
    loop_fields = {k: v for k, v in text_config.to_dict().items() if "loop" in k}
    print("loop fields on the text config:", loop_fields)

    def set_passes(count: int) -> None:
        """Write the pass count wherever this transformers build keeps it, and say where."""
        hit = []
        for cfg in {id(c): c for c in (model.config, text_config)}.values():
            if hasattr(cfg, "loop_num_passes"):
                cfg.loop_num_passes = count
                hit.append(f"{type(cfg).__name__}.loop_num_passes")
            loop = getattr(cfg, "loop_config", None)
            if isinstance(loop, dict) and "num_passes" in loop:
                loop["num_passes"] = count
                hit.append(f"{type(cfg).__name__}.loop_config['num_passes']")
            elif loop is not None and hasattr(loop, "num_passes"):
                loop.num_passes = count
                hit.append(f"{type(cfg).__name__}.loop_config.num_passes")
        if not hit:
            raise RuntimeError(f"no pass-count field found; loop fields are {loop_fields}")
        print(f"passes={count} written to {hit}")

    def generate(messages, tools=None, max_new_tokens=768):
        inputs = tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to("cuda")
        begun = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new, skip_special_tokens=False), len(new), time.time() - begun

    first = [{"role": "user", "content": "Say hi."}]
    print("=== chat template, rendered ===")
    print(tokenizer.apply_chat_template(first, add_generation_prompt=True, tokenize=False))
    print("=== chat template with a tool ===")
    print(tokenizer.apply_chat_template(first, tools=TOOLS, add_generation_prompt=True, tokenize=False))

    for count in PASS_COUNTS:
        set_passes(count)
        for code, var, answer in TRACE_PROMPTS:
            if answer is None:
                env: dict = {}
                exec(code, {}, env)
                answer = str(env[var])
            question = (f"What is the final value of `{var}` after this Python code runs?\n\n```python\n{code}\n```\n\n"
                        "Reply with the number only.")
            text, tokens, seconds = generate([{"role": "user", "content": question}])
            print(f"\n--- trace | passes={count} | expected {answer} | {tokens} tokens | {seconds:.1f} s "
                  f"| repeated {repeated_share(text):.0%}\n{text}")
        for prompt in TOOL_PROMPTS:
            text, tokens, seconds = generate([{"role": "user", "content": prompt}], tools=TOOLS)
            print(f"\n--- tool | passes={count} | {tokens} tokens | {seconds:.1f} s "
                  f"| repeated {repeated_share(text):.0%}\n{text}")


@app.local_entrypoint()
def main():
    probe.remote()
