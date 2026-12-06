"""Word count and style check for the paper sections.

Usage: paper_check.py [section files ...]   (default: all files in paper/sections/)
Word count: prose only. Comments, tables, figures and display equations are removed; inline maths
counts as one word; a citation counts as two words, roughly what it prints as.
Style check: banned words, em dashes, sentences starting "Because", closing-summary openers,
"not only", trailing -ing comment clauses, non-human subjects of show/highlight/emphasise,
American spellings, "robust" outside its technical sense, and sentences over 30 words.
Exit code 1 if any hard rule is broken (sentence length is reported, not enforced).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET = {"01": 1100, "02": 1300, "03": 1400, "04": 1300, "05": 700, "06": 2100, "07": 900, "08": 300}

BANNED = ["delve", "tapestry", "crucial", "foster", "showcase", "intricate", "underscore", "encompassing",
          "seamless", "valuable insight", "pivotal", "broader", "testament", "landscape", "plays a vital role",
          "paves the way", "sheds light", "a growing body of", "in today's world", "it is worth noting", "notably",
          "leverage", "utilise", "utilises", "utilised", "utilising", "novel", "comprehensive", "holistic",
          "cutting-edge", "game-changer", "game changer"]
OPENERS = ["Overall", "In conclusion", "Ultimately", "In summary", "Taken together"]
AMERICAN = [r"\b\w*optimiz\w*", r"\bmodeling\b", r"\bmodeled\b", r"\bbehavior\w*", r"\bcenter\w*", r"\banalyz\w*",
            r"\bcolor\w*", r"\blabor\b", r"\b\w*minimiz\w*", r"\b\w*maximiz\w*", r"\bstandardiz\w*",
            r"\bcalibrat\w*iz\w*", r"\bprogram\b(?! code)"]
ING_TAIL = r",\s+(highlighting|underscoring|showing|indicating|suggesting|reflecting|demonstrating|emphasi[sz]ing|" \
           r"revealing|illustrating|confirming|making|leading|resulting)\b"
HUMAN = r"(we|We|planners?|Planners?|the planner|authors?|they|They)"


def strip_tex(tex: str) -> str:
    """Prose of a LaTeX section: no comments, floats or display maths; commands reduced to their text."""
    t = re.sub(r"(?<!\\)%.*", "", tex)
    for env in ["table", "figure", "equation", "align", "align\\*", "equation\\*", "threeparttable", "tabular"]:
        t = re.sub(rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", " ", t, flags=re.S)
    t = re.sub(r"\\input\{[^}]*\}", " ", t)
    t = re.sub(r"\\(textcite|parencite|citet|citep|cite)(\[[^\]]*\])*\{[^}]*\}", " Author 2024 ", t)
    t = re.sub(r"(Section|Table|Figure|Appendix)~\\ref\{[^}]*\}", r"\1 1", t)
    t = re.sub(r"\\(eq)?ref\{[^}]*\}", " 1 ", t)
    t = re.sub(r"\\label\{[^}]*\}", " ", t)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\(begin|end)\{[^}]*\}", " ", t)
    t = re.sub(r"\\item", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = t.replace("{", " ").replace("}", " ").replace("~", " ").replace("--", "-")
    return re.sub(r"\s+", " ", t).strip()


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'.,][A-Za-z0-9]+)*", text))


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?:;])\s+(?=[A-Z(])", text) if s.strip()]


def check(path: Path) -> tuple[int, list[str], list[str]]:
    raw = path.read_text(encoding="utf-8")
    prose = strip_tex(raw)
    nocomment = re.sub(r"(?<!\\)%.*", "", raw)
    hard, soft = [], []
    low = prose.lower()
    for w in BANNED:
        for m in re.finditer(rf"\b{re.escape(w)}\b", low):
            hard.append(f"banned word '{w}': ...{prose[max(0, m.start() - 40):m.end() + 40]}...")
    if "\u2014" in nocomment or "---" in nocomment:
        hard.append("em dash found")
    for s in sentences(prose):
        if s.startswith("Because"):
            hard.append(f"sentence starts with 'Because': {s[:80]}")
        for o in OPENERS:
            if s.startswith(o):
                hard.append(f"closing-summary opener '{o}': {s[:80]}")
        n = words(s)
        if n > 30:
            soft.append(f"{n} words: {s[:110]}...")
    for pat, msg in [(r"\bnot only\b", "'not only'"), (r"\bit'?s not\b", "'it's not X' construction"),
                     (ING_TAIL, "trailing -ing clause")]:
        for m in re.finditer(pat, prose, flags=re.I if "not" in pat else 0):
            hard.append(f"{msg}: ...{prose[max(0, m.start() - 50):m.end() + 30]}...")
    for m in re.finditer(r"(\b\w+\b)\s+(shows?|highlights?|emphasi[sz]es?|reveals?)\b", prose):
        if not re.fullmatch(HUMAN, m.group(1)):
            hard.append(f"non-human subject of '{m.group(2)}': ...{prose[max(0, m.start() - 40):m.end() + 30]}...")
    for pat in AMERICAN:
        for m in re.finditer(pat, prose):
            hard.append(f"American spelling '{m.group(0)}'")
    for m in re.finditer(r"\brobust\b(?!\s+(counterfactual|explanation|optimisation))", low):
        hard.append(f"'robust' outside technical sense: ...{prose[max(0, m.start() - 40):m.end() + 30]}...")
    return words(prose), hard, soft


def front_matter() -> int:
    """Abstract word count (limit 250) and highlight lengths (limit 85 characters). Returns hard issues."""
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    bad = 0
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    if m:
        n = words(strip_tex(m.group(1)))
        print(f"\n== abstract: {n} words (limit 250)")
        bad += n > 250
    hl = ROOT / "paper" / "highlights.txt"
    if hl.exists():
        items = [i.strip() for i in hl.read_text(encoding="utf-8").splitlines() if i.strip()]
        print(f"== highlights.txt: {len(items)} (3 to 5)")
        bad += not 3 <= len(items) <= 5
        for i in items:
            print(f"   {len(i):3d} chars  {i}")
            bad += len(i) > 85
    return bad


# ---- number tracing ---------------------------------------------------------------------------
SOURCE_GLOBS = ["outputs/**/*.csv", "outputs/**/*.md", "outputs/**/*.json", "outputs/**/*.txt",
                "outputs/**/*.log", "data/processed/*.csv", "config.yaml"]
# Numbers in the text that are not results and so have no source file: each with its reason.
NOT_RESULTS = {"911": "US emergency number, in the description of Rautenstrauss and Schiffer's data (Section 2)"}
NUM = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


def published_files() -> set[Path] | None:
    """Files that the public repository holds or would hold: tracked, or untracked but not ignored by
    git. None outside a git checkout, in which case every file counts."""
    import subprocess
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {(ROOT / line).resolve() for line in out.splitlines() if line.strip()}


def source_values() -> dict[tuple[int, float], set[str]]:
    """Every number in the published files of outputs/ (checkpoints excluded), data/processed/ and
    config.yaml, indexed by (decimals, rounded value) for 0-6 decimals, as fractions and as percentages.
    Files ignored by git (for example private working notes) are not sources: a number must trace to a
    file that a reader of the public repository can open."""
    index: dict[tuple[int, float], set[str]] = {}
    public = published_files()
    for pattern in SOURCE_GLOBS:
        for f in ROOT.glob(pattern):
            if "checkpoints" in f.parts or f.stat().st_size > 20_000_000:
                continue
            if public is not None and f.resolve() not in public:
                continue
            rel = f.relative_to(ROOT).as_posix()
            text = f.read_text(encoding="utf-8", errors="ignore")
            # Two readings, both indexed: thousands-grouped ("1,326,871") and plain numbers. Reading
            # them separately keeps CSV fields apart ("calls_2023,438560" gives 2023 and 438560).
            grouped = re.findall(r"(?<![\d.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d])", text)
            plain = re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", text)
            for tok in grouped + plain:
                try:
                    v = float(tok.replace(",", ""))
                except ValueError:
                    continue
                for scale in (1.0, 100.0):
                    for d in range(7):
                        key = (d, round(v * scale, d))
                        s = index.setdefault(key, set())
                        if len(s) < 3:
                            s.add(rel)
    return index


def prose_numbers(path: Path) -> list[tuple[str, str]]:
    """Numbers in a section's prose and inline maths (floats, tables and display maths removed), with context."""
    t = re.sub(r"(?<!\\)%.*", "", path.read_text(encoding="utf-8"))
    for env in ["table", "figure", "equation", "align", "align\\*", "equation\\*", "longtable", "threeparttable"]:
        t = re.sub(rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", " ", t, flags=re.S)
    t = re.sub(r"\\(input|label|ref|eqref|citet|citep|cite|includegraphics)(\[[^\]]*\])*\{[^}]*\}", " ", t)
    t = t.replace("{,}", ",")                                   # LaTeX thousands separator
    t = re.sub(r"(\d(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}", lambda m: f"{float(m.group(1)) * 10 ** int(m.group(2)):.10g}", t)
    t = re.sub(r"\\[a-zA-Z]+", " ", t).replace("$", " ").replace("{", " ").replace("}", " ").replace("~", " ")
    t = t.replace("--", " to ")
    out = []
    for m in NUM.finditer(t):
        out.append((m.group(0), re.sub(r"\s+", " ", t[max(0, m.start() - 45):m.end() + 25])))
    return out


def trace(files: list[Path]) -> int:
    """Report every number in the prose that matches no value in the source files."""
    index = source_values()
    missing = 0
    for f in files:
        rows = []
        for tok, ctx in prose_numbers(f):
            x = float(tok.replace(",", ""))
            if re.fullmatch(r"20(1\d|2\d)|19\d\d", tok):        # years
                continue
            if tok in NOT_RESULTS:
                continue
            d = len(tok.split(".")[1]) if "." in tok else 0
            if (d, round(x, d)) in index or (d, round(-x, d)) in index:
                continue
            if "e" in f"{x:g}" and any(abs(k[1] - x) <= abs(x) * 0.05 for k in index if k[0] == 4 and k[1] != 0):
                continue
            rows.append((tok, ctx))
        print(f"\n== {f.name}: {len(rows)} numbers with no match in outputs/, data/processed/ or config.yaml")
        for tok, ctx in rows:
            print(f"   {tok:>10}  ...{ctx}...")
        missing += len(rows)
    print(f"\n{missing} numbers without a source match (matching is by value at the printed precision, as a "
          f"fraction or a percentage; a match does not prove the number is the right one)")
    return missing


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--trace":
        files = [Path(a) for a in argv[1:]] or (sorted((ROOT / "paper" / "sections").glob("*.tex"))
                                                 + [ROOT / "paper" / "supplement.tex"])
        trace(files)
        return 0
    files = [Path(a) for a in argv] or sorted((ROOT / "paper" / "sections").glob("0*.tex"))
    bad = front_matter() if not argv else 0
    for f in files:
        n, hard, soft = check(f)
        key = f.name[:2]
        budget = BUDGET.get(key)
        print(f"\n== {f.name}: {n} words" + (f" (budget {budget}, {n - budget:+d})" if budget else ""))
        for h in hard:
            print("  HARD", h)
        if soft:
            print(f"  {len(soft)} sentences over 30 words:")
            for s in soft:
                print("   ", s)
        bad += len(hard)
    print(f"\n{bad} hard style issues")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
