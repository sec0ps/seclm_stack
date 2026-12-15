#!/usr/bin/env python3
"""Compare a base persona and its fine-tuned counterpart on the held-out eval set.

Both models answer every eval prompt through Ollama's OpenAI-compatible API. Each answer
gets automatic checks, and every pair is written to a markdown file for side-by-side review.

Checks: every ```python block compiles; ruff findings; bandit medium/high findings.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from openai import OpenAI

PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)


def run(cmd: list[str], cwd: Path) -> str:
    if not shutil.which(cmd[0]):
        return f"{cmd[0]} not installed"
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True).stdout.strip()


def check_dev(text: str) -> dict:
    blocks = PY_BLOCK.findall(text)
    result = {"py_blocks": len(blocks), "compile_errors": 0, "ruff_findings": 0, "bandit_med_high": 0}
    if not blocks:
        return result
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for i, code in enumerate(blocks):
            f = tmpdir / f"block_{i}.py"
            f.write_text(code, encoding="utf-8")
            try:
                compile(code, str(f), "exec")
            except SyntaxError:
                result["compile_errors"] += 1
        ruff = run(["ruff", "check", "--quiet", "--output-format", "concise", "."], tmpdir)
        result["ruff_findings"] = 0 if "not installed" in ruff else len([l for l in ruff.splitlines() if l.strip()])
        bandit = run(["bandit", "-q", "-r", ".", "-ll", "-f", "json"], tmpdir)
        try:
            result["bandit_med_high"] = len(json.loads(bandit)["results"])
        except (json.JSONDecodeError, KeyError):
            pass
    return result


def ask(client: OpenAI, model: str, messages: list[dict]) -> str:
    convo = [m for m in messages if m["role"] == "user"]  # each Ollama model carries its own SYSTEM
    resp = client.chat.completions.create(model=model, messages=convo, temperature=0.2)
    return THINK.sub("", resp.choices[0].message.content or "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True, help="eval JSONL, e.g. data/jsonl/dev.eval.jsonl")
    ap.add_argument("--base", required=True, help="Ollama model, e.g. sec-dev")
    ap.add_argument("--tuned", required=True, help="Ollama model, e.g. sec-dev-ft")
    ap.add_argument("--out", type=Path, default=Path("eval/report.md"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="ollama")
    rows = [json.loads(l) for l in args.eval.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit] if args.limit else rows

    models = (args.base, args.tuned)
    answers: dict[str, list[str]] = {}
    for model in models:  # model-outer loop: one model load per side, not one per prompt
        answers[model] = []
        for i, row in enumerate(rows, 1):
            answers[model].append(ask(client, model, row["messages"]))
            print(f"{model} [{i}/{len(rows)}]")

    totals: dict[str, dict[str, int]] = {m: {} for m in models}
    md = [f"# Eval: {args.base} vs {args.tuned} ({len(rows)} prompts)\n"]
    for i, row in enumerate(rows):
        prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
        md.append(f"## {i + 1}. {prompt[:120]}\n")
        for model in models:
            answer = answers[model][i]
            scores = check_dev(answer)
            for k, v in scores.items():
                totals[model][k] = totals[model].get(k, 0) + (len(v) if isinstance(v, list) else v)
            md += [f"### {model}\n", f"`{json.dumps(scores)}`\n", answer, ""]

    keys = list(totals[args.base])
    summary = ["| check | " + " | ".join(totals) + " |", "|---|---|---|"]
    summary += [f"| {k} | {totals[args.base].get(k, 0)} | {totals[args.tuned].get(k, 0)} |" for k in keys]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md[:1] + summary + [""] + md[1:]), encoding="utf-8")
    print("\n".join(summary))
    print(f"report: {args.out}")


if __name__ == "__main__":
    main()
