# -*- coding: utf-8 -*-
"""Build paper/技術報告.md into a PDF with LuaLaTeX + luatexja, using Docker only.

Pipeline
  1. preprocess the Markdown (title / abstract split, symbol -> LaTeX, figure paragraphs -> images,
     table column widths from content, drop horizontal rules)
  2. pandoc (Docker image pandoc/core) converts the body and the abstract to LaTeX fragments
  3. assemble main.tex from preamble.tex + fragments
  4. lualatex (Docker image paperist/texlive-ja) twice

Usage:  python paper/latex/build.py            (from anywhere)
        python paper/latex/build.py --no-pdf   (stop after producing main.tex)
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent          # paper/latex
PAPER = HERE.parent                                     # paper
ROOT = PAPER.parent                                     # repository root
SRC = PAPER / "技術報告.md"
PANDOC_IMAGE = "pandoc/core:latest"
TEX_IMAGE = "paperist/texlive-ja:latest"
WORK = HERE / "work"

# Characters that the Japanese font would set as full-width glyphs (or lacks entirely).
# Replaced only outside code spans and inline math. \ensuremath (not $...$) because pandoc does not
# treat a closing $ that is followed by a digit as math, which would leave literal dollars in "−0.4".
SYMBOLS = {
    "−": r"\ensuremath{-}",
    "×": r"\ensuremath{\times}",
    "≤": r"\ensuremath{\le}",
    "≥": r"\ensuremath{\ge}",
    "≈": r"\ensuremath{\approx}",
    "≪": r"\ensuremath{\ll}",
    "±": r"\ensuremath{\pm}",
    "→": r"\ensuremath{\to}",
    "Δ": r"\ensuremath{\Delta}",
    "ρ": r"\ensuremath{\rho}",
    "α": r"\ensuremath{\alpha}",
    "κ": r"\ensuremath{\kappa}",
    "∧": r"\ensuremath{\wedge}",
    "†": r"\ensuremath{\dagger}",
    "△": r"\ensuremath{\triangle}",
    "○": r"\ensuremath{\bigcirc}",
    "✓": r"\ding{51}",
    "✗": r"\ding{55}",
    "§": r"\S{}",
}
_SPAN = re.compile(r"(`[^`]*`|\$[^$]+\$)")


def replace_symbols(text: str) -> str:
    parts = _SPAN.split(text)
    for i in range(0, len(parts), 2):          # even indexes are outside code / math spans
        seg = parts[i]
        for k, v in SYMBOLS.items():
            seg = seg.replace(k, v)
        parts[i] = seg
    return "".join(parts)


def display_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def retune_table_widths(lines: list[str]) -> list[str]:
    """Rewrite each pipe-table separator row so that the dash counts are proportional to the
    widest cell of the column (pandoc uses these as relative column widths)."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|[-:| ]+\|", lines[i + 1].strip()):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            block = lines[i:j]
            rows = [r for k, r in enumerate(block) if k != 1]
            cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows]
            ncol = max(len(c) for c in cells)
            widths = [3] * ncol
            for row in cells:
                for c, cell in enumerate(row):
                    plain = re.sub(r"[`*$\\]", "", cell)
                    widths[c] = max(widths[c], min(display_width(plain) + 2, 60), 8)
            seps = [c.strip() for c in block[1].strip().strip("|").split("|")]
            new = []
            for c in range(ncol):
                s = seps[c] if c < len(seps) else "---"
                left = s.startswith(":")
                right = s.endswith(":")
                d = "-" * widths[c]
                new.append((":" if left else "") + d + (":" if right else ""))
            block[1] = "|" + "|".join(new) + "|"
            out.extend(block)
            i = j
        else:
            out.append(lines[i])
            i += 1
    return out


def figure_paragraphs(text: str) -> str:
    """'**図 N `Fname`(...)** — caption' paragraphs -> pandoc image syntax (implicit figures)."""
    def repl(m: re.Match) -> str:
        name = m.group(2)
        para = " ".join(l.strip() for l in m.group(0).splitlines())
        mm = re.match(r"\*\*図 \d+ `([^`]+)`(.*?)\*\*\s*(.*)$", para)
        assert mm, para[:80]
        caption = f"**`{mm.group(1)}`{mm.group(2)}** {mm.group(3)}".strip()
        return f"![{caption}](../figures/{name}.pdf){{width=100%}}"
    return re.sub(r"^\*\*図 (\d+) `([^`]+)`[^\n]*(?:\n(?!\n)[^\n]*)*", repl, text, flags=re.M)


def preprocess(md: str) -> tuple[str, str, str]:
    lines = md.splitlines()
    assert lines[0].startswith("# "), "first line must be the title"
    title = lines[0][2:].strip()
    rest = "\n".join(lines[1:])
    a0 = rest.index("**Abstract.**")
    a1 = rest.index("*(Body in Japanese. 本文は日本語。)*")
    abstract = rest[a0 + len("**Abstract.**"):a1].strip()
    body = rest[a1 + len("*(Body in Japanese. 本文は日本語。)*"):]
    body_lines = [l for l in body.splitlines() if l.strip() != "---"]
    body_lines = retune_table_widths(body_lines)
    body = "\n".join(body_lines)
    body = figure_paragraphs(body)
    return title, replace_symbols(abstract), replace_symbols(body)


def docker(image: str, args: list[str], workdir: str) -> None:
    cmd = ["docker", "run", "--rm", "-v", f"{PAPER}:/data", "-w", workdir, image, *args]
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    print("+", " ".join(cmd[:8]), "...", flush=True)
    subprocess.run(cmd, check=True, env=env)


def pandoc(src: pathlib.Path, dst: pathlib.Path) -> None:
    docker(PANDOC_IMAGE, [f"latex/work/{src.name}", "-f", "markdown", "-t", "latex", "--wrap=none",
                          "--columns=72", "--shift-heading-level-by=-1", "-o", f"latex/work/{dst.name}"], "/data")


def git_stamp() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        date = subprocess.run(["git", "log", "-1", "--format=%cs"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        # tracked modifications only, and never the PDF that this build itself overwrites
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!paper/技術報告.pdf"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip() != ""
        return f"{date} (git {sha}{'+dirty' if dirty else ''})"
    except Exception:  # noqa: BLE001
        return ""


def main() -> None:
    no_pdf = "--no-pdf" in sys.argv
    WORK.mkdir(exist_ok=True)
    md = SRC.read_text(encoding="utf-8")
    title, abstract_md, body_md = preprocess(md)
    (WORK / "abstract.md").write_text(abstract_md + "\n", encoding="utf-8")
    (WORK / "body.md").write_text(body_md + "\n", encoding="utf-8")
    pandoc(WORK / "abstract.md", WORK / "abstract.tex")
    pandoc(WORK / "body.md", WORK / "body.tex")
    title_tex = replace_symbols(title).replace("&", r"\&")
    main_tex = "\n".join([
        r"\documentclass[a4paper,10pt]{ltjsarticle}",
        r"\input{preamble.tex}",
        rf"\title{{{title_tex}}}",
        r"\author{}",
        rf"\date{{{git_stamp()}}}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{abstract}",
        r"\input{work/abstract.tex}",
        r"\end{abstract}",
        r"\input{work/body.tex}",
        r"\end{document}",
        "",
    ])
    (HERE / "main.tex").write_text(main_tex, encoding="utf-8")
    print("wrote", HERE / "main.tex")
    if no_pdf:
        return
    for _ in range(2):
        docker(TEX_IMAGE, ["lualatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], "/data/latex")
    shutil.copyfile(HERE / "main.pdf", PAPER / "技術報告.pdf")
    print("wrote", PAPER / "技術報告.pdf")
    if "--bundle" in sys.argv:
        bundle(main_tex)


def bundle(main_tex: str) -> None:
    """Flat, self-contained source directory + zip for an arXiv upload (compile with lualatex)."""
    out = HERE / "arxiv"
    if out.exists():
        shutil.rmtree(out)
    (out / "figures").mkdir(parents=True)
    flat = main_tex.replace("work/abstract.tex", "abstract.tex").replace("work/body.tex", "body.tex")
    (out / "main.tex").write_text(flat, encoding="utf-8")
    shutil.copyfile(HERE / "preamble.tex", out / "preamble.tex")
    shutil.copyfile(WORK / "abstract.tex", out / "abstract.tex")
    body = (WORK / "body.tex").read_text(encoding="utf-8").replace("../figures/", "figures/")
    (out / "body.tex").write_text(body, encoding="utf-8")
    for pdf in sorted((PAPER / "figures").glob("F*.pdf")):
        shutil.copyfile(pdf, out / "figures" / pdf.name)
    (out / "00README.txt").write_text("Compile with: lualatex main.tex (twice). TeX Live >= 2023 with luatexja and haranoaji.\n", encoding="utf-8")
    zip_path = shutil.make_archive(str(HERE / "arxiv_bundle"), "zip", root_dir=out)
    print("wrote", zip_path)


if __name__ == "__main__":
    main()
