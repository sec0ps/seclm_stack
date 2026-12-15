#!/usr/bin/env python3
"""Build chat-format SFT data from your own security documents and Python repos.

Each source unit (a document or document section, a whole tool, or one top-level
function/class) becomes one training example. The local model writes the request
that would have produced the unit ("back-generation"); your original text is the
answer. The persona's system prompt is read from its Modelfile so training and
inference see identical instructions.
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import random
import re
from pathlib import Path

log = logging.getLogger("build_dataset")

PROMPTS = {
    "gov": (
        "Below is a security governance document or section. Write the single request a "
        "security consultant would type to an assistant to get exactly this text: name the "
        "document type, the organization profile, the frameworks cited, and any constraints "
        "visible in it. Use generic placeholders, never real client names. Return only the request."
    ),
    "dev": (
        "Below is Python code from a security toolkit used on authorized engagements. Write the "
        "single request an engineer would type to get exactly this code: purpose, inputs, outputs, "
        "CLI flags, libraries and constraints visible in it. Return only the request."
    ),
}

IPV4 = re.compile(r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
SECRET = re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|token)(\s*[:=]\s*)(['\"]?)[^\s'\"]+\3")
THINK = re.compile(r"<think>.*?</think>", re.S)


def load_system(modelfile: Path) -> str:
    match = re.search(r'SYSTEM """(.*?)"""', modelfile.read_text(encoding="utf-8"), re.S)
    if not match:
        raise SystemExit(f"no SYSTEM block in {modelfile}")
    return match.group(1).strip()


def scrub(text: str, terms: list[str]) -> str:
    text = IPV4.sub("192.0.2.10", text)  # RFC 5737 documentation range
    text = EMAIL.sub("user@example.com", text)
    text = SECRET.sub(r"\1\2\3REDACTED\3", text)
    for term in terms:
        text = re.sub(re.escape(term), "ExampleCorp", text, flags=re.I)
    return text


def doc_units(path: Path, max_chars: int) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if len(text) <= max_chars:
        return [text] if len(text) > 400 else []
    sections = re.split(r"(?m)^(?=#{1,2} )", text)
    units, buf = [], ""
    for sec in sections:
        if len(buf) + len(sec) > max_chars and buf:
            units.append(buf.strip())
            buf = ""
        buf += sec
    if buf.strip():
        units.append(buf.strip())
    return [u[:max_chars] for u in units if len(u) > 400]


def code_units(path: Path, max_chars: int) -> list[str]:
    src = path.read_text(encoding="utf-8", errors="ignore")
    lines = src.count("\n")
    if 30 <= lines and len(src) <= max_chars:
        return [src]  # whole tool fits: teach complete-file output
    try:
        tree = ast.parse(src)
    except SyntaxError:
        log.warning("skip (syntax error): %s", path)
        return []
    units = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            seg = ast.get_source_segment(src, node) or ""
            if seg.count("\n") >= 8 and len(seg) <= max_chars:
                units.append(seg)
    return units


def back_generate(client, model: str, kind: str, unit: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=0.3,
        messages=[{"role": "user", "content": f"{PROMPTS[kind]}\n\n---\n{unit}"}],
    )
    return THINK.sub("", resp.choices[0].message.content or "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["gov", "dev"], required=True)
    ap.add_argument("--src", type=Path, required=True, help="directory of .md/.txt (gov) or .py (dev)")
    ap.add_argument("--modelfile", type=Path, required=True, help="persona Modelfile holding the SYSTEM prompt")
    ap.add_argument("--out", type=Path, required=True, help="output prefix, e.g. data/jsonl/gov")
    ap.add_argument("--model", default="qwen3.5:9b", help="local model that writes the requests")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--scrub-terms", type=Path, help="file with one client name/domain per line to replace")
    ap.add_argument("--max-chars", type=int, default=14000, help="~3.5k tokens; fit to training max_seq_length")
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--no-llm", action="store_true", help="placeholder requests, for testing the pipeline")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    system = load_system(args.modelfile)
    terms = [t.strip() for t in args.scrub_terms.read_text().splitlines() if t.strip()] if args.scrub_terms else []
    pattern = ("*.md", "*.txt") if args.kind == "gov" else ("*.py",)
    files = sorted(p for g in pattern for p in args.src.rglob(g) if ".venv" not in p.parts)
    client = None
    if not args.no_llm:
        from openai import OpenAI
        client = OpenAI(base_url=args.base_url, api_key="ollama")

    records = []
    for path in files:
        units = doc_units(path, args.max_chars) if args.kind == "gov" else code_units(path, args.max_chars)
        for unit in units:
            answer = scrub(unit, terms)
            request = f"[placeholder request for {path.name}]" if args.no_llm else back_generate(client, args.model, args.kind, answer)
            if not request:
                continue
            records.append({
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": request},
                    {"role": "assistant", "content": answer},
                ],
                "meta": {"source": str(path), "kind": args.kind},
            })
            log.debug("%s -> %s", path.name, request[:80])

    random.Random(3407).shuffle(records)
    n_eval = max(1, int(len(records) * args.eval_frac)) if records else 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, rows in (("eval", records[:n_eval]), ("train", records[n_eval:])):
        with open(f"{args.out}.{name}.jsonl", "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("%d files -> %d train / %d eval examples at %s.*.jsonl", len(files), len(records) - n_eval, n_eval, args.out)


if __name__ == "__main__":
    main()
