"""Reflow LaTeX body text to one sentence per line (only whitespace changes; verified).
Usage: python one_sentence_per_line.py file.tex [...]   (edits in place, prints changed files)
Untouched: comment lines, lines with an inline %, tables/figures/equations/tabulars, structural
commands (\\begin, \\end, \\section, \\label, ...). \\paragraph and \\item start a new sentence block.
For main.tex only the abstract is reflowed.
"""
import re
import sys

SKIP_ENVS = ("table", "table*", "figure", "figure*", "tabular", "tabular*", "equation", "equation*",
             "align", "align*", "algorithm", "algorithmic", "thebibliography")
ABBREV = ("e.g", "i.e", "vs", "al", "cf", "Fig", "Sec", "Eq", "Tab", "approx", "resp", "etc")


def has_inline_comment(line):
    return re.search(r"(?<!\\)%", line) is not None


def split_sentences(text):
    out, start, depth, i = [], 0, 0, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch in ".?!" and depth == 0:
            j = i + 1
            while j < len(text) and text[j] == ")":
                j += 1
            if j < len(text) and text[j] == " ":
                k = j
                while k < len(text) and text[k] == " ":
                    k += 1
                nxt = text[k:k + 1]
                word = re.search(r"([A-Za-z.]+)$", text[start:i])
                abbrev = word is not None and word.group(1).rstrip(".") in ABBREV
                if nxt and (nxt.isupper() or nxt.isdigit() or nxt == "\\") and not abbrev:
                    out.append(text[start:j].strip())
                    start = k
                    i = k
                    continue
        i += 1
    out.append(text[start:].strip())
    return [s for s in out if s]


def reflow(src, abstract_only=False):
    lines = src.split("\n")
    out, block, env_stack = [], [], []
    in_abstract = not abstract_only

    def flush():
        if block:
            sents = split_sentences(" ".join(l.strip() for l in block))
            if sents == [l.strip() for l in block]:
                out.extend(block)  # already one sentence per line: keep as is
            else:
                ind = re.match(r"\s*", block[0]).group(0)
                out.extend(ind + s if s.startswith("\\item") else s for s in sents)
            block.clear()

    for line in lines:
        st = line.strip()
        for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", line):
            pass
        if abstract_only:
            if st.startswith(r"\begin{abstract}"):
                flush(); out.append(line); in_abstract = True; continue
            if st.startswith(r"\end{abstract}"):
                flush(); out.append(line); in_abstract = False; continue
        # environment tracking for skipped envs
        b = re.match(r"\\begin\{([^}]*)\}", st)
        e = re.match(r"\\end\{([^}]*)\}", st)
        if b and b.group(1) in SKIP_ENVS:
            flush(); env_stack.append(b.group(1)); out.append(line); continue
        if e and env_stack and e.group(1) == env_stack[-1]:
            env_stack.pop(); out.append(line); continue
        if env_stack or not in_abstract:
            out.append(line); continue
        is_text = st and not st.startswith("%") and not has_inline_comment(line) and not re.match(
            r"\\(begin|end|section|subsection|subsubsection|label|maketitle|centering|vskip|vspace|"
            r"bibliography|appendix|newpage|clearpage|input|include|printAffiliations|icml|twocolumn|"
            r"noindent|onecolumn)\b", st) and not st.startswith("\\\\")
        if not is_text:
            flush(); out.append(line); continue
        if re.match(r"\\(item|paragraph)\b", st):
            flush()
        block.append(line)
    flush()
    return "\n".join(out)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


for p in sys.argv[1:]:
    src = open(p).read()
    new = reflow(src, abstract_only=p.endswith("main.tex"))
    assert norm(new) == norm(src), f"text changed in {p}"
    if new != src:
        open(p, "w").write(new)
        print("changed", p)
