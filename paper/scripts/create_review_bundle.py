#!/usr/bin/env python3
"""Create a small anonymous paper-source bundle for review.

This intentionally bundles only the CVPR paper source, style files, the compiled
PDF, and figures referenced by main.tex. It does not copy README.md, experiment
logs, JSON artifacts, or local paths.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "review_bundle_cvpr"
IDENT_PATTERNS = [
    re.compile(r"sadegh", re.IGNORECASE),
    re.compile(r"salehi", re.IGNORECASE),
    re.compile(r"/projects/"),
    re.compile(r"/home/"),
]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    copy_text("main.tex", out_dir)
    for name in ["cvpr.sty", "ieeenat_fullname.bst", "main.pdf"]:
        src = ROOT / name
        if src.exists():
            copy_file(src, out_dir / name)

    figures = referenced_figures(ROOT / "main.tex")
    for rel in figures:
        copy_file(ROOT / rel, out_dir / rel)

    manifest = [
        "# Anonymous Review Bundle",
        "",
        "Contents are limited to paper source, CVPR style files, compiled PDF, and referenced figures.",
        "No experiment logs, README author text, absolute-path artifacts, or code outputs are included.",
        "",
        "## Files",
    ]
    for path in sorted(p.relative_to(out_dir) for p in out_dir.rglob("*") if p.is_file()):
        manifest.append(f"- `{path.as_posix()}`")
    (out_dir / "MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")

    problems = scan_identity(out_dir)
    if problems:
        lines = ["Potential identity/path strings found:"]
        for path, text in problems:
            lines.append(f"- {path}: {text}")
        raise SystemExit("\n".join(lines))
    print(f"Created anonymous review bundle at {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return p.parse_args()


def referenced_figures(tex_path: Path) -> list[Path]:
    text = tex_path.read_text(encoding="utf-8")
    matches = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    return [Path(m) for m in matches]


def copy_text(rel: str, out_dir: Path) -> None:
    src = ROOT / rel
    dst = out_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8")
    dst.write_text(text, encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def scan_identity(out_dir: Path) -> list[tuple[str, str]]:
    problems: list[tuple[str, str]] = []
    for path in out_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() in {".png", ".pdf"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            # Dataset citation is not author identity; keep it out of the simple scanner.
            if "Zero One Creative" in line:
                continue
            if any(p.search(line) for p in IDENT_PATTERNS):
                problems.append((f"{path.relative_to(out_dir)}:{line_no}", line.strip()[:180]))
    return problems


if __name__ == "__main__":
    main()
