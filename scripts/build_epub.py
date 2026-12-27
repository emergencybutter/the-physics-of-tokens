#!/usr/bin/env python3
"""Build a clean EPUB3 edition of The Physics of Tokens from docs/chapters/*.md.

Converts all inline ($...$) and display ($$...$$) LaTeX math into clean,
universal HTML5 + CSS typography so every e-reader (Apple Books, Kindle,
Google Play Books, Kobo, Calibre) renders crisp subscripts, superscripts,
fractions, and roots without MathML/<annotation> raw-LaTeX leaks.
"""

import html
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = ROOT / "docs" / "chapters"
EPUB_DIR = ROOT / "epub"
ASSETS_DIR = ROOT / "docs" / "assets"

SYMBOLS = {
    "Delta": "Δ",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "epsilon": "ε",
    "theta": "θ",
    "mu": "μ",
    "sigma": "σ",
    "omega": "ω",
    "ell": "ℓ",
    "approx": " ≈ ",
    "cdot": " · ",
    "dots": "…",
    "ge": " ≥ ",
    "le": " ≤ ",
    "implies": " ⇒ ",
    "in": " ∈ ",
    "leftarrow": " ← ",
    "odot": " ⊙ ",
    "times": " × ",
    "to": " → ",
    "sum": "∑",
}

UPRIGHT_FUNCS = {"log", "max", "min"}

MATHBB = {
    "E": "𝔼",
    "R": "ℝ",
    "N": "ℕ",
    "Z": "ℤ",
}


class TexParser:
    """Small, deterministic recursive-descent parser for book LaTeX -> HTML5."""

    def __init__(self, src: str):
        self.src = src
        self.n = len(src)
        self.i = 0

    def peek(self) -> str:
        return self.src[self.i] if self.i < self.n else ""

    def skip_ws(self) -> None:
        while self.i < self.n and self.src[self.i].isspace():
            self.i += 1

    def read_group_or_atom(self) -> str:
        """Read a {...} group or single token as raw LaTeX string."""
        self.skip_ws()
        if self.i >= self.n:
            return ""
        if self.src[self.i] == "{":
            self.i += 1
            depth = 1
            start = self.i
            while self.i < self.n and depth > 0:
                ch = self.src[self.i]
                if ch == "\\" and self.i + 1 < self.n:
                    self.i += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        res = self.src[start : self.i]
                        self.i += 1
                        return res
                self.i += 1
            return self.src[start : self.i]
        if self.src[self.i] == "\\":
            start = self.i
            self.i += 1
            if self.i < self.n and self.src[self.i].isalpha():
                while self.i < self.n and self.src[self.i].isalpha():
                    self.i += 1
            elif self.i < self.n:
                self.i += 1
            return self.src[start : self.i]
        ch = self.src[self.i]
        self.i += 1
        return ch

    def render_text_mode(self, raw: str) -> str:
        """Render \\text{...} content preserving spaces and escaping HTML."""
        cleaned = raw.replace(r"\&", "&").replace(r"\{", "{").replace(r"\}", "}")
        return f'<span class="math-text">{html.escape(cleaned)}</span>'

    def parse(self) -> str:
        out: list[str] = []
        while self.i < self.n:
            ch = self.src[self.i]

            if ch.isspace():
                self.i += 1
                # Keep gentle spacing around operators/words without bloating
                if out and not out[-1].endswith((" ", "(", "[", "{", "−")):
                    out.append(" ")
                continue

            if ch == "{":
                grp = self.read_group_or_atom()
                # Special case like 4{,}096 -> just ","
                if grp == ",":
                    out.append(",")
                else:
                    out.append(TexParser(grp).parse())
                continue

            if ch == "}":
                self.i += 1
                continue

            if ch in ("_", "^"):
                # Attach subscript / superscript (including paired _ and ^)
                sub_html = None
                sup_html = None
                while self.i < self.n:
                    self.skip_ws()
                    if self.i < self.n and self.src[self.i] == "_":
                        self.i += 1
                        arg = self.read_group_or_atom()
                        sub_html = TexParser(arg).parse()
                    elif self.i < self.n and self.src[self.i] == "^":
                        self.i += 1
                        arg = self.read_group_or_atom()
                        sup_html = TexParser(arg).parse()
                    else:
                        break
                if sub_html is not None:
                    out.append(f"<sub>{sub_html}</sub>")
                if sup_html is not None:
                    out.append(f"<sup>{sup_html}</sup>")
                continue

            if ch == "\\":
                self.i += 1
                if self.i >= self.n:
                    break
                nxt = self.src[self.i]
                if not nxt.isalpha():
                    self.i += 1
                    if nxt == "!":
                        pass
                    elif nxt == ",":
                        out.append("&#8201;")
                    elif nxt == ";":
                        out.append("&nbsp;")
                    elif nxt == " ":
                        out.append(" ")
                    elif nxt == "{":
                        out.append("{")
                    elif nxt == "}":
                        out.append("}")
                    elif nxt == "&":
                        out.append("&amp;")
                    else:
                        out.append(html.escape(nxt))
                    continue

                start = self.i
                while self.i < self.n and self.src[self.i].isalpha():
                    self.i += 1
                cmd = self.src[start : self.i]

                if cmd in ("left", "right"):
                    # Consume delimiter right after \left / \right
                    self.skip_ws()
                    if self.i < self.n:
                        d = self.src[self.i]
                        if d == "\\" and self.i + 1 < self.n:
                            self.i += 2
                            if self.src[self.i - 1] in ("{", "}"):
                                out.append(self.src[self.i - 1])
                        elif d != ".":
                            self.i += 1
                            out.append(html.escape(d))
                    continue

                if cmd == "qquad":
                    out.append("&emsp;&emsp;")
                    continue

                if cmd == "text":
                    arg = self.read_group_or_atom()
                    out.append(self.render_text_mode(arg))
                    continue

                if cmd == "mathbf":
                    arg = self.read_group_or_atom()
                    out.append(f"<strong>{TexParser(arg).parse()}</strong>")
                    continue

                if cmd == "mathbb":
                    arg = self.read_group_or_atom().strip()
                    out.append(MATHBB.get(arg, html.escape(arg)))
                    continue

                if cmd == "tilde":
                    arg = self.read_group_or_atom().strip()
                    out.append(f"{TexParser(arg).parse()}&#x0303;")
                    continue

                if cmd == "frac":
                    num = TexParser(self.read_group_or_atom()).parse()
                    den = TexParser(self.read_group_or_atom()).parse()
                    out.append(
                        '<span class="m-frac">'
                        f'<span class="m-num"><span>{num}</span></span>'
                        f'<span class="m-den"><span>{den}</span></span>'
                        "</span>"
                    )
                    continue

                if cmd == "sqrt":
                    arg = TexParser(self.read_group_or_atom()).parse()
                    out.append(
                        '<span class="m-sqrt">'
                        '<span class="m-rad">√</span>'
                        f'<span class="m-radicand">{arg}</span>'
                        "</span>"
                    )
                    continue

                if cmd == "binom":
                    top = TexParser(self.read_group_or_atom()).parse()
                    bot = TexParser(self.read_group_or_atom()).parse()
                    out.append(
                        '<span class="m-binom">('
                        '<span class="m-binom-stack">'
                        f'<span class="m-binom-top">{top}</span>'
                        f'<span class="m-binom-bot">{bot}</span>'
                        "</span>)</span>"
                    )
                    continue

                if cmd == "underbrace":
                    expr = TexParser(self.read_group_or_atom()).parse()
                    lbl = ""
                    self.skip_ws()
                    if self.i < self.n and self.src[self.i] == "_":
                        self.i += 1
                        lbl = TexParser(self.read_group_or_atom()).parse()
                    out.append(
                        '<span class="m-ub">'
                        f'<span class="m-ub-expr"><span>{expr}</span></span>'
                        f'<span class="m-ub-lbl"><span>{lbl}</span></span>'
                        "</span>"
                    )
                    continue

                if cmd in UPRIGHT_FUNCS:
                    out.append(f'<span class="math-text">{cmd}</span>')
                    continue

                if cmd in SYMBOLS:
                    out.append(SYMBOLS[cmd])
                    continue

                raise ValueError(f"Unsupported LaTeX command in EPUB renderer: \\{cmd}")

            # Regular characters
            if ch == "-":
                prev_raw = self.src[: self.i].rstrip()
                is_unary = (not prev_raw) or prev_raw[-1] in ("(", "[", "{", ",", "=", "^", "_")
                out.append("−" if is_unary else " − ")
                self.i += 1
            elif ch == "+":
                prev_raw = self.src[: self.i].rstrip()
                is_unary = (not prev_raw) or prev_raw[-1] in ("(", "[", "{", ",", "=", "^", "_")
                out.append("+" if is_unary else " + ")
                self.i += 1
            elif ch == "=":
                out.append(" = ")
                self.i += 1
            elif ch == "<":
                out.append(" &lt; ")
                self.i += 1
            elif ch == ">":
                out.append(" &gt; ")
                self.i += 1
            elif ch == "&":
                out.append("&amp;")
                self.i += 1
            elif ch.isalpha():
                # Read run of letters: single letter = italic variable, multi-letter known word = upright
                start = self.i
                while self.i < self.n and self.src[self.i].isalpha():
                    self.i += 1
                word = self.src[start : self.i]
                if len(word) == 1:
                    out.append(f"<i>{word}</i>")
                elif word in ("KV", "UK", "UV", "ij", "ff", "kv", "in", "head", "model", "old", "new", "tile", "peak", "HBM", "base", "decode"):
                    out.append(f"<i>{word}</i>" if len(word) <= 2 else f'<span class="math-text">{word}</span>')
                else:
                    # Sequence of single variables like ND or qk or upright words like Top
                    if word in ("ND", "qk", "QK"):
                        out.append("".join(f"<i>{c}</i>" for c in word))
                    else:
                        out.append(f'<span class="math-text">{word}</span>')
            else:
                out.append(html.escape(ch))
                self.i += 1

        res = "".join(out)
        res = re.sub(r" {2,}", " ", res).strip()
        return res


def render_tex_to_html(tex: str, display: bool) -> str:
    body = TexParser(tex.strip()).parse()
    if display:
        return f'\n\n<div class="math-display">{body}</div>\n\n'
    return f'<span class="math-inline">{body}</span>'


def replace_math_in_markdown(text: str) -> str:
    """Replace $$...$$ and $...$ outside fenced code blocks and inline backticks."""
    placeholders: dict[str, str] = {}

    def stash(m: re.Match) -> str:
        key = f"@@CODEBLOCK{len(placeholders)}@@"
        placeholders[key] = m.group(0)
        return key

    # 1. Protect fenced code blocks and inline code spans
    text = re.sub(r"```.*?```", stash, text, flags=re.S)
    text = re.sub(r"`[^`\n]+`", stash, text)

    # 2. Convert display math $$...$$ (including indented inside lists)
    def repl_display(m: re.Match) -> str:
        indent = m.group(1) or ""
        inner = m.group(2)
        rendered = render_tex_to_html(inner, display=True).strip()
        return f"\n\n{indent}{rendered}\n\n"

    text = re.sub(r"(?m)^([ \t]*)\$\$(.*?)\$\$[ \t]*$", repl_display, text)
    text = re.sub(r"\$\$(.*?)\$\$", lambda m: render_tex_to_html(m.group(1), display=True), text, flags=re.S)

    # 3. Convert inline math $...$ (ignoring escaped \$ currency)
    text = re.sub(
        r"(?<!\\)\$([^$\n]+?)(?<!\\)\$",
        lambda m: render_tex_to_html(m.group(1), display=False),
        text,
    )

    # 4. Restore stashed code blocks/spans
    for key, val in placeholders.items():
        text = text.replace(key, val)
    return text


def mermaid_to_text_diagram(mermaid_src: str) -> str:
    """Convert simple Mermaid flowcharts into crisp e-reader-friendly text flow blocks."""
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []

    def clean_label(raw: str) -> str:
        raw = raw.strip().strip('"').strip("'")
        return raw.replace("<br/>", " ").replace("<br>", " ")

    node_pat = re.compile(r'([A-Za-z0-9_]+)\s*(?:\[\("([^"]+)"\)\]|\[(?:"([^"]+)"|([^\]]+))\])')
    for line in mermaid_src.splitlines():
        s = line.strip()
        if not s or s.startswith("flowchart") or s.startswith("graph"):
            continue
        for m in node_pat.finditer(s):
            nid = m.group(1)
            label = clean_label(m.group(2) or m.group(3) or m.group(4))
            nodes[nid] = label
        edge_pat = re.compile(
            r'([A-Za-z0-9_]+)(?:\s*(?:\[\("[^"]+"\)\]|\[[^\]]+\]))?\s*'
            r'(<-->|==>|-.->|-->)\s*'
            r'(?:\|"?([^"|]+)"?\|\s*)?'
            r'([A-Za-z0-9_]+)'
        )
        em = edge_pat.search(s)
        if em:
            src, arrow, lbl, dst = em.group(1), em.group(2), em.group(3) or "", em.group(4)
            edges.append((src, lbl.strip(), dst))

    lines = ["```text"]
    for src, lbl, dst in edges:
        s_txt = nodes.get(src, src)
        d_txt = nodes.get(dst, dst)
        if lbl:
            lines.append(f"[{s_txt}]")
            lines.append(f"   ──({lbl})──► [{d_txt}]")
        else:
            lines.append(f"[{s_txt}] ──► [{d_txt}]")
    lines.append("```")
    return "\n".join(lines)


def preprocess_chapter(text: str) -> str:
    # Convert GitHub [!NOTE] / [!TIP] callout tags into clean styled blockquote labels
    text = re.sub(r"^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", r"> **\1**", text, flags=re.M)
    # Convert Mermaid blocks into crisp text diagrams for universal e-reader compatibility
    text = re.sub(
        r"```mermaid\n(.*?)```",
        lambda m: mermaid_to_text_diagram(m.group(1)),
        text,
        flags=re.S,
    )
    # Convert all LaTeX math into clean, universal HTML5 + CSS
    text = replace_math_in_markdown(text)
    return text


def audit_epub(epub_path: Path) -> None:
    """Verify the built EPUB contains zero MathML leaks, zero raw LaTeX, and zero stray math underscores."""
    errors: list[str] = []
    with zipfile.ZipFile(epub_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".xhtml"):
                continue
            txt = z.read(name).decode("utf-8", "strict")
            if "<math" in txt or "application/x-tex" in txt:
                errors.append(f"{name}: contains MathML/x-tex tag")
            # Strip <pre>...</pre> and <code>...</code> to inspect prose & math HTML
            no_code = re.sub(r"<pre\b.*?</pre>|<code\b.*?</code>", "", txt, flags=re.S)
            # Check for raw LaTeX commands
            tex_cmds = re.findall(r"\\(?:frac|text|mathbf|sqrt|sum|times|approx|alpha|beta|gamma|theta|omega|epsilon|mu|sigma|left|right|underbrace|binom|cdot|dots|mathbb|tilde|qquad)\b", no_code)
            if tex_cmds:
                errors.append(f"{name}: raw LaTeX commands found: {tex_cmds[:5]}")
            # Check for unrendered $...$ pairs (ignoring currency like $50 or $40,000)
            raw_dollars = re.findall(r"\$[^<\d][^<$]{0,40}\$", no_code)
            if raw_dollars:
                errors.append(f"{name}: raw $ math found: {raw_dollars[:5]}")
            # Check for stray underscore math tokens outside code
            plain = re.sub(r"<[^>]+>", " ", no_code)
            bad_us = re.findall(r"\b(?:W_[QKVO]|W_gate|W_up|W_down|V_[0-9ij]|K_[0-9ijn]|Q_[0-9im]|S_ij|P_ij|d_ff|H_kv)\b", plain)
            if bad_us:
                errors.append(f"{name}: stray math underscores in prose: {bad_us[:5]}")
    if errors:
        raise RuntimeError("EPUB audit FAILED:\n  " + "\n  ".join(errors))
    print("EPUB audit PASSED: 0 MathML leaks, 0 raw LaTeX commands, 0 stray math underscores.")


def main():
    chapter_files = sorted(CHAPTERS_DIR.glob("[0-9][0-9]_*.md"))
    assert len(chapter_files) == 14, f"Expected 14 chapters, found {len(chapter_files)}"

    combined_parts = []
    for path in chapter_files:
        content = path.read_text(encoding="utf-8").strip()
        combined_parts.append(preprocess_chapter(content))

    combined_md = EPUB_DIR / "combined_for_epub.md"
    combined_md.write_text("\n\n".join(combined_parts) + "\n", encoding="utf-8")

    output_epub = EPUB_DIR / "the-physics-of-tokens.epub"
    cover_img = ASSETS_DIR / "cover.jpg"

    cmd = [
        "pandoc",
        str(EPUB_DIR / "metadata.yaml"),
        str(combined_md),
        "-o", str(output_epub),
        "--from=markdown-tex_math_dollars+raw_html+pipe_tables+fenced_code_blocks+backtick_code_blocks+strikeout+footnotes",
        "--to=epub3",
        "--toc",
        "--toc-depth=2",
        "--split-level=1",
        f"--css={EPUB_DIR / 'epub.css'}",
        f"--epub-cover-image={cover_img}",
    ]
    subprocess.run(cmd, check=True)
    audit_epub(output_epub)

    # Also copy EPUB into docs/assets/ so the MkDocs site offers a direct download button
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output_epub, ASSETS_DIR / "the-physics-of-tokens.epub")

    size_kb = output_epub.stat().st_size / 1024
    print(f"Built {output_epub} ({size_kb:.1f} KB) and copied to {ASSETS_DIR / 'the-physics-of-tokens.epub'}")


if __name__ == "__main__":
    main()
