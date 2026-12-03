#!/usr/bin/env python3
"""Vérifie les liens relatifs de la documentation Markdown active."""

from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def clean_target(raw: str) -> str:
    target = raw.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    # Un titre Markdown facultatif suit parfois l'URL entre guillemets.
    return target.split(' "', 1)[0].split(" '", 1)[0]


def prose_only(text: str) -> str:
    """Mask fenced examples while preserving offsets for link error lines."""
    output = []
    fence = None
    for line in text.splitlines(keepends=True):
        if fence is None:
            opening = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
            if opening:
                fence = opening.group(1)
            else:
                output.append(line)
                continue
        else:
            closing = r"^ {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$"
            if re.match(closing, line):
                fence = None
        output.append(re.sub(r"[^\n]", " ", line))
    return "".join(output)


def main() -> int:
    failures: list[str] = []
    checked = 0
    pages = [ROOT / "README.md"]
    pages.extend(
        path for path in DOCS.rglob("*.md")
        if "docs_archive" not in path.parts
    )

    for page in sorted(pages):
        text = page.read_text(encoding="utf-8")
        for match in LINK.finditer(prose_only(text)):
            target = clean_target(match.group(1))
            if (not target or target.startswith(
                    ("#", "http://", "https://", "mailto:", "const "))):
                continue
            path_text = target.split("#", 1)[0]
            if not path_text:
                continue
            checked += 1
            resolved = (page.parent / path_text).resolve()
            if not resolved.exists():
                line = text.count("\n", 0, match.start()) + 1
                failures.append(f"{page.relative_to(ROOT)}:{line}: {target}")

    if failures:
        print("Liens locaux manquants:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1

    # A new or changed native type must be reflected in the complete catalogue.
    catalogue = subprocess.run(
        [sys.executable, str(ROOT / "scripts/tools/generate_doctypes.py"), "--check"],
        cwd=ROOT,
        check=False,
    )
    if catalogue.returncode:
        return catalogue.returncode

    print(f"Documentation vérifiée: {len(pages)} pages, {checked} liens locaux valides")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
