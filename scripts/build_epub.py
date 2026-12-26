#!/usr/bin/env python3
"""Build a clean EPUB3 edition of The Physics of Tokens from docs/chapters/*.md."""

import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = ROOT / "docs" / "chapters"
EPUB_DIR = ROOT / "epub"
ASSETS_DIR = ROOT / "docs" / "assets"

PART_HEADERS = {
    "00_": "# Part I: The Machine Room\n\n*Hardware physics, the lifecycle of a token, tokenization, and the modern transformer block.*\n",
    "04_": "# Part II: Taming Attention & Long Memory\n\n*IO-aware SRAM tiling, KV cache compression, rotary embeddings, and hybrid recurrence.*\n",
    "07_": "# Part III: Scale, Sparsity & Thinking Time\n\n*Mixture of Experts, cluster-scale 5D parallelism, FP8/NVFP4 quantization, and RLVR reasoning.*\n",
    "11_": "# Part IV: Production Inference Engines\n\n*PagedAttention, continuous batching, prefix caching, disaggregated serving, and speculative decoding.*\n",
}


def mermaid_to_text_diagram(mermaid_src: str) -> str:
    """Convert simple Mermaid flowcharts into crisp e-reader-friendly text flow blocks."""
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []

    def clean_label(raw: str) -> str:
        raw = raw.strip().strip('"').strip("'")
        return raw.replace("<br/>", " ").replace("<br>", " ")

    # Extract node definitions like ID["Label"] or ID[("Label")]
    node_pat = re.compile(r'([A-Za-z0-9_]+)\s*(?:\[\("([^"]+)"\)\]|\[(?:"([^"]+)"|([^\]]+))\])')
    for line in mermaid_src.splitlines():
        s = line.strip()
        if not s or s.startswith("flowchart") or s.startswith("graph"):
            continue
        for m in node_pat.finditer(s):
            nid = m.group(1)
            label = clean_label(m.group(2) or m.group(3) or m.group(4))
            nodes[nid] = label
        # Extract edges A -->|"lbl"| B or A --> B or A ==>|"lbl"| B or A -.->|"lbl"| B or A <-->|"lbl"| B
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
    # Shift headings down by 1 level so Parts are H1 and Chapters are H2 in EPUB TOC
    # Wait: keep Chapters as H1 (pandoc --top-level-division=chapter splits cleanly on H1!)
    # Instead, render Part banners as clean unnumbered section dividers or keep Chapters as H1.
    # Convert GitHub [!NOTE] / [!TIP] callout tags into clean styled blockquote labels
    text = re.sub(r'^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$', r'> **\1**', text, flags=re.M)
    # Convert Mermaid blocks into crisp text diagrams for universal e-reader compatibility
    text = re.sub(
        r'```mermaid\n(.*?)```',
        lambda m: mermaid_to_text_diagram(m.group(1)),
        text,
        flags=re.S,
    )
    return text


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
        "--from=markdown+tex_math_dollars+pipe_tables+fenced_code_blocks+backtick_code_blocks+strikeout+footnotes",
        "--to=epub3",
        "--toc",
        "--toc-depth=2",
        "--split-level=1",
        "--mathml",
        f"--css={EPUB_DIR / 'epub.css'}",
        f"--epub-cover-image={cover_img}",
    ]
    subprocess.run(cmd, check=True)

    # Also copy EPUB into docs/assets/ so the MkDocs site offers a direct download button
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output_epub, ASSETS_DIR / "the-physics-of-tokens.epub")

    size_kb = output_epub.stat().st_size / 1024
    print(f"Built {output_epub} ({size_kb:.1f} KB) and copied to {ASSETS_DIR / 'the-physics-of-tokens.epub'}")


if __name__ == "__main__":
    main()
