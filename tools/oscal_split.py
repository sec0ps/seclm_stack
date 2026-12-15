#!/usr/bin/env python3
"""Split the NIST SP 800-53 Rev. 5 OSCAL catalog into one markdown file per control."""
import json
import re
import sys
from pathlib import Path

PARAM = re.compile(r"\{\{\s*insert: param,\s*[^}]+\}\}")


def short(cid: str) -> str:
    """AC-02(04) -> AC-2(4), so keyword search matches how people write control IDs."""
    return re.sub(r"\(0*(\d+)\)", r"(\1)", re.sub(r"-0*(\d+)", r"-\1", cid))


def label(obj: dict) -> str:
    return next((p["value"] for p in obj.get("props", []) if p["name"] == "label"), obj["id"].upper())


def withdrawn(obj: dict) -> bool:
    return any(p["name"] == "status" and p["value"] == "withdrawn" for p in obj.get("props", []))


def prose(parts: list | None, depth: int = 0) -> list[str]:
    lines: list[str] = []
    for part in parts or []:
        text = PARAM.sub("[organization-defined value]", part.get("prose", ""))
        lbl = next((p["value"] for p in part.get("props", []) if p["name"] == "label"), "")
        if text or lbl:
            lines.append('  ' * max(depth - 1, 0) + f"{lbl} {text}".strip())
        lines.extend(prose(part.get("parts"), depth + 1))
    return lines


def emit(ctrl: dict, family: str, outdir: Path) -> int:
    if withdrawn(ctrl):
        return 0
    cid = label(ctrl)
    parts = ctrl.get("parts", [])
    body = [f"# {short(cid)} {ctrl['title']}", f"Also cited as: {cid}", f"Family: {family}", "", "## Control"]
    body += prose([p for p in parts if p["name"] == "statement"])
    guidance = [PARAM.sub("[organization-defined value]", p.get("prose", "")) for p in parts if p["name"] == "guidance"]
    if guidance:
        body += ["", "## Discussion", *guidance]
    fname = short(cid).replace("(", "_").replace(")", "") + ".md"
    (outdir / fname).write_text("\n".join(body) + "\n", encoding="utf-8")
    return 1 + sum(emit(e, family, outdir) for e in ctrl.get("controls", []))


def main() -> None:
    src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(src.read_text(encoding="utf-8"))["catalog"]
    total = sum(emit(c, g["title"], outdir) for g in catalog["groups"] for c in g.get("controls", []))
    print(f"wrote {total} control files to {outdir}")


if __name__ == "__main__":
    main()
