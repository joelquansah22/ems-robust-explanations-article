"""Static checks on the LaTeX source and the Overleaf bundle (no TeX installation needed).

Two documents are checked separately: main.tex (the paper) and supplement.tex (supplementary
material, its own PDF). For each, the files it reaches through \\input are collected, and the
checks run on them: every \\input file exists; every \\ref/\\eqref label is defined once in that
document; every citation key is in refs.bib; every \\includegraphics file exists; braces balance;
environments open and close in pairs. Main-paper references to the supplement are plain text
("Supplementary Table S1"), so no label crosses documents. A leftover "Appendix~\\ref" is reported,
since elsarticle's appendix numbering prints "Appendix Appendix".

Then writes paper/paper_overleaf.zip with main.tex, supplement.tex, highlights.txt, refs.bib,
sections/, tables/ and figures/.
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
DOCUMENTS = ["main.tex", "supplement.tex"]
EXTRA = ["highlights.txt", "refs.bib"]


def strip_comments(t: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", t)


def collect(doc: Path, problems: list[str]) -> dict[Path, str]:
    """The document and every file it reaches through \\input, comments removed."""
    seen: dict[Path, str] = {}
    todo = [doc]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen[f] = strip_comments(f.read_text(encoding="utf-8"))
        for name in re.findall(r"\\input\{([^}]+)\}", seen[f]):
            target = PAPER / (name if name.endswith(".tex") else f"{name}.tex")
            if target.exists():
                todo.append(target)
            else:
                problems.append(f"{doc.name}: missing input {name}")
    return seen


def check_document(doc: Path, keys: set[str]) -> tuple[list[str], set[str], int]:
    problems: list[str] = []
    text = collect(doc, problems)
    alltext = "\n".join(text.values())
    for f, t in text.items():
        if t.count("{") - t.count(r"\{") != t.count("}") - t.count(r"\}"):
            problems.append(f"unbalanced braces in {f.name}")
        for env in set(re.findall(r"\\begin\{([^}]+)\}", t)):
            if len(re.findall(rf"\\begin\{{{re.escape(env)}\}}", t)) != len(re.findall(rf"\\end\{{{re.escape(env)}\}}", t)):
                problems.append(f"begin/end mismatch for {env} in {f.name}")
        if re.search(r"Appendix~?\\ref", t):
            problems.append(f"'Appendix\\ref' in {f.name} (prints 'Appendix Appendix' under elsarticle)")
    labels = re.findall(r"\\label\{([^}]+)\}", alltext)
    for lab in {x for x in labels if labels.count(x) > 1}:
        problems.append(f"{doc.name}: label defined twice: {lab}")
    for ref in set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", alltext)):
        if ref not in labels:
            problems.append(f"{doc.name}: undefined reference {ref}")
    cited: set[str] = set()
    for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", alltext):
        cited |= {k.strip() for k in group.split(",")}
    for k in sorted(cited - keys):
        problems.append(f"{doc.name}: citation key not in refs.bib: {k}")
    for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", alltext):
        if not any((PAPER / "figures" / f"{g}{ext}").exists() for ext in ["", ".png", ".pdf", ".jpg"]):
            problems.append(f"{doc.name}: missing figure {g}")
    print(f"{doc.name}: {len(text)} files, {len(labels)} labels, {len(cited)} cited keys")
    return problems, cited, len(text)


def main() -> int:
    bib = (PAPER / "refs.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    problems: list[str] = []
    cited: set[str] = set()
    for name in DOCUMENTS:
        p, c, _ = check_document(PAPER / name, keys)
        problems += p
        cited |= c
    for name in EXTRA:
        if not (PAPER / name).exists():
            problems.append(f"missing {name}")
    print(f"refs.bib: {len(keys)} entries, {len(keys - cited)} not cited")
    for p in problems:
        print("PROBLEM", p)
    if problems:
        return 1
    out = PAPER / "paper_overleaf.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in DOCUMENTS + EXTRA:
            z.write(PAPER / name, name)
        for sub in ["sections", "tables", "figures"]:
            for f in sorted((PAPER / sub).iterdir()):
                if f.is_file():
                    z.write(f, f"{sub}/{f.name}")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    print(f"wrote {out} ({len(names)} files)")
    for n in names:
        print("  ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
