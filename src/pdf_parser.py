from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf

from src.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS

# Structural regexes
ARTICLE_RE = re.compile(
    r"^\s*(제\s*\d+\s*조(?:의\s*\d+)?\s*(?:\([^)\n]{1,65}\)|\[[^\]\n]{1,65}\])?)",
    re.MULTILINE,
)
LEGAL_LAW_END_RE = re.compile(r"(?:법|령|규칙|고시|조례|기준)[」』'\"\)\s]*$|동법\s*$")


def _is_real_article_heading(line: str, art_m: re.Match, prev_line: str) -> bool:
    """Distinguish a real policy article heading from an in-sentence legal citation (e.g., 국민건강보험법 제42조에 의한)."""
    if TOC_DOTS_RE.search(line) or line.lstrip().startswith("|"):
        return False

    # 1) Previous line ends with a law name (e.g., 「국민건강보험법」, 「의료법」, 동법)
    if prev_line and LEGAL_LAW_END_RE.search(prev_line.strip()):
        return False

    # 2) Anything substantial after the matched "제N조 (제목)" means it's an in-sentence citation
    remainder = line[art_m.end() :].strip()
    if remainder:
        return False

    # 3) Bare "제42조" without title parentheses is usually a wrapped citation unless preceded by empty/chapter/sentence end
    matched = art_m.group(1).strip()
    if "(" not in matched and "[" not in matched:
        if prev_line and not re.search(r"(?:다\.|니다\.|함\.|음\.|관\s+\S+|약관)$", prev_line.strip()):
            return False

    return True
CHAPTER_RE = re.compile(r"^\s*(제\s*\d+\s*관[^\n]{0,55})", re.MULTILINE)
APPENDIX_RE = re.compile(r"^\s*(【?\s*별\s*표\s*\d+(?:-\d+)?\s*】?[^\n]{0,65})", re.MULTILINE)
RIDER_TITLE_RE = re.compile(
    r"^\s*((?:\(?무(?:배당)?\)?[^\n]{1,50}(?:특별약관|특약)[^\n]{0,35}))",
    re.MULTILINE,
)
TOC_DOTS_RE = re.compile(r"[…\.·]{5,}")

# Cross-reference extraction regexes
REF_APPENDIX_RE = re.compile(r"별\s*표\s*(\d+(?:-\d+)?)")
REF_ARTICLE_RE = re.compile(r"제\s*(\d+)\s*조(?:의\s*(\d+))?")

# Child chunk sizing (Parent-Child architecture)
CHILD_MAX_CHARS = 580
CHILD_OVERLAP_CHARS = 100
PARENT_MAX_CHARS = 4200


@dataclass
class PolicyChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    file_name: str
    section_type: str
    chapter: str
    article: str
    page_start: int
    page_end: int
    is_toc: bool
    text: str
    raw_text: str
    # Enhanced metadata (v2)
    parent_id: str = ""
    rider_name: str = "주계약/보통약관"
    article_key: str = ""
    references: list[str] = field(default_factory=list)
    has_table: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PolicyChunk":
        # Backward compatible with v1 chunks.json
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def format_doc_name(pdf_path: Path) -> str:
    return pdf_path.stem.replace("_", " ").strip()


def normalize_article_key(article_title: str) -> str:
    """Normalize article or appendix heading to canonical key like '제5조' or '별표3'."""
    if not article_title:
        return ""
    m_app = REF_APPENDIX_RE.search(article_title)
    if m_app:
        return f"별표{m_app.group(1)}"
    m_art = REF_ARTICLE_RE.search(article_title)
    if m_art:
        suffix = f"의{m_art.group(2)}" if m_art.group(2) else ""
        return f"제{m_art.group(1)}조{suffix}"
    return ""


def extract_references(text: str, self_key: str) -> list[str]:
    """Extract normalized cross-references (별표N, 제N조) from clause text."""
    refs: list[str] = []
    seen: set[str] = set()
    for m in REF_APPENDIX_RE.finditer(text):
        key = f"별표{m.group(1)}"
        if key != self_key and key not in seen:
            seen.add(key)
            refs.append(key)
    for m in REF_ARTICLE_RE.finditer(text):
        suffix = f"의{m.group(2)}" if m.group(2) else ""
        key = f"제{m.group(1)}조{suffix}"
        if key != self_key and key not in seen:
            seen.add(key)
            refs.append(key)
    return refs[:12]


def _cluster_coords(values: list[float], tol: float) -> list[float]:
    if not values:
        return []
    sorted_v = sorted(values)
    clusters: list[list[float]] = [[sorted_v[0]]]
    for v in sorted_v[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _detect_table_grids(page: pymupdf.Page) -> list[dict]:
    """Fast geometric table grid detector using page vector drawings."""
    drawings = page.get_drawings()
    if len(drawings) < 6:
        return []

    h_segs: list[tuple[float, float, float]] = []  # (y, x0, x1)
    v_segs: list[tuple[float, float, float]] = []  # (x, y0, y1)

    for d in drawings:
        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) <= 2.0 and abs(p2.x - p1.x) >= 35.0:
                    h_segs.append(((p1.y + p2.y) / 2.0, min(p1.x, p2.x), max(p1.x, p2.x)))
                elif abs(p1.x - p2.x) <= 2.0 and abs(p2.y - p1.y) >= 12.0:
                    v_segs.append(((p1.x + p2.x) / 2.0, min(p1.y, p2.y), max(p1.y, p2.y)))
            elif kind == "re":
                r = item[1]
                if r.width >= 35.0 and r.height >= 10.0:
                    h_segs.append((r.y0, r.x0, r.x1))
                    h_segs.append((r.y1, r.x0, r.x1))
                    v_segs.append((r.x0, r.y0, r.y1))
                    v_segs.append((r.x1, r.y0, r.y1))

    if len(h_segs) < 3 or len(v_segs) < 2:
        return []

    # Group horizontal segments into table bands by vertical overlap with vertical lines
    y_levels = _cluster_coords([h[0] for h in h_segs], tol=3.0)
    if len(y_levels) < 3:
        return []

    # Find overall vertical extent covered by vertical lines
    v_xs_all = _cluster_coords([v[0] for v in v_segs], tol=4.0)
    if len(v_xs_all) < 2:
        return []

    # Partition y_levels into separate tables when vertical gap > 180pt without vertical connector
    bands: list[list[float]] = [[y_levels[0]]]
    for y in y_levels[1:]:
        prev_y = bands[-1][-1]
        has_bridge = any(
            v[1] <= prev_y + 6.0 and v[2] >= y - 6.0 for v in v_segs
        )
        if has_bridge or (y - prev_y) <= 18.0:
            bands[-1].append(y)
        else:
            bands.append([y])

    tables: list[dict] = []
    for band_ys in bands:
        if len(band_ys) < 3:
            continue
        ty0, ty1 = band_ys[0], band_ys[-1]
        if ty1 - ty0 < 24.0:
            continue

        # Collect x bounds and internal column lines for this vertical band
        band_h = [h for h in h_segs if ty0 - 4.0 <= h[0] <= ty1 + 4.0]
        band_v = [v for v in v_segs if v[2] >= ty0 + 4.0 and v[1] <= ty1 - 4.0]
        if not band_h or len(band_v) < 2:
            continue

        tx0 = min(min(h[1] for h in band_h), min(v[0] for v in band_v))
        tx1 = max(max(h[2] for h in band_h), max(v[0] for v in band_v))
        if tx1 - tx0 < 120.0:
            continue

        col_xs = _cluster_coords([tx0, tx1] + [v[0] for v in band_v], tol=5.0)
        # Keep reasonable column count (2 to 12 columns)
        if len(col_xs) < 3 or len(col_xs) > 13:
            continue

        tables.append(
            {
                "bbox": (tx0 - 2.0, ty0 - 2.0, tx1 + 2.0, ty1 + 2.0),
                "rows_y": band_ys,
                "cols_x": col_xs,
            }
        )

    return tables


def _extract_rawdict_lines(page: pymupdf.Page) -> list[dict]:
    """Extract lines with x-gap Korean word spacing restoration and header/footer margin filtering."""
    page_h = float(page.rect.height)
    top_margin = page_h * 0.055
    bot_margin = page_h * 0.945

    raw = page.get_text("rawdict")
    extracted: list[dict] = []

    for blk in raw.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            buf: list[str] = []
            prev_x1: float | None = None

            for span in line.get("spans", []):
                sz = float(span.get("size") or 10.0)
                gap_thresh = sz * 0.12
                for ch in span.get("chars", []):
                    c = ch["c"]
                    cx0, _, cx1, _ = ch["bbox"]
                    if (
                        prev_x1 is not None
                        and (cx0 - prev_x1) > gap_thresh
                        and c != " "
                        and (not buf or buf[-1] != " ")
                    ):
                        buf.append(" ")
                    buf.append(c)
                    prev_x1 = cx1

            text = re.sub(r"[ \t]{2,}", " ", "".join(buf)).strip()
            if not text:
                continue

            # Drop repeating header/footer noise in top/bottom 5.5% margin
            if (ly1 < top_margin or ly0 > bot_margin) and len(text) <= 50:
                continue
            # Drop standalone page number lines
            if re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", text):
                continue

            extracted.append(
                {
                    "text": text,
                    "bbox": (lx0, ly0, lx1, ly1),
                    "cx": (lx0 + lx1) / 2.0,
                    "cy": (ly0 + ly1) / 2.0,
                }
            )

    return extracted


def _format_cell_text(parts: list[str]) -> str:
    if not parts:
        return ""
    # Rejoin vertically stacked single Korean syllables like ['질', '병', '급', '여'] -> '질병급여'
    if len(parts) >= 2 and all(len(p.strip()) == 1 and re.match(r"[가-힣]", p.strip()) for p in parts):
        joined = "".join(p.strip() for p in parts)
    else:
        joined = " ".join(p.strip() for p in parts if p.strip())
    joined = joined.replace("|", "/")
    return re.sub(r"\s{2,}", " ", joined).strip()


def _render_table_markdown(
    grid: dict,
    cell_lines: list[dict],
    prev_table_header: list[str] | None,
) -> tuple[str, list[str] | None]:
    rows_y = grid["rows_y"]
    cols_x = grid["cols_x"]
    num_rows = len(rows_y) - 1
    num_cols = len(cols_x) - 1

    matrix: list[list[list[str]]] = [
        [[] for _ in range(num_cols)] for _ in range(num_rows)
    ]

    # Sort lines top-to-bottom then left-to-right before placing into cells
    for ln in sorted(cell_lines, key=lambda x: (round(x["cy"], 1), x["bbox"][0])):
        cx, cy = ln["cx"], ln["cy"]
        r_idx = -1
        for r in range(num_rows):
            if rows_y[r] - 3.0 <= cy <= rows_y[r + 1] + 3.0:
                r_idx = r
                break
        c_idx = -1
        for c in range(num_cols):
            if cols_x[c] - 3.0 <= cx <= cols_x[c + 1] + 3.0:
                c_idx = c
                break
        if r_idx != -1 and c_idx != -1:
            matrix[r_idx][c_idx].append(ln["text"])

    rendered_rows: list[list[str]] = []
    for r in range(num_rows):
        row_cells = [_format_cell_text(matrix[r][c]) for c in range(num_cols)]
        if any(row_cells):
            rendered_rows.append(row_cells)

    if not rendered_rows:
        return "", prev_table_header

    # Drop completely empty columns
    non_empty_cols = [
        c for c in range(num_cols) if any(row[c] for row in rendered_rows)
    ]
    if len(non_empty_cols) < 2:
        # Not a real multi-column table; return plain lines
        plain = "\n".join(
            " ".join(row[c] for c in non_empty_cols if row[c]) for row in rendered_rows
        )
        return plain, None

    rendered_rows = [[row[c] for c in non_empty_cols] for row in rendered_rows]

    # Inherit previous page's table header if continuation table at top of page
    header = rendered_rows[0]
    body = rendered_rows[1:]
    inherited = False
    if (
        prev_table_header
        and len(prev_table_header) == len(header)
        and sum(len(x) for x in header) > 45  # looks like body data, not short header labels
    ):
        body = [header] + body
        header = prev_table_header
        inherited = True

    md_lines = [
        ("| " + " | ".join(header) + " |") + (" *(표 계속)*" if inherited else ""),
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        md_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(md_lines), header


def _extract_page_content(
    page: pymupdf.Page,
    prev_table_header: list[str] | None,
) -> tuple[str, bool, list[str] | None]:
    """Extract clean page text with restored spacing and inline Markdown tables."""
    lines = _extract_rawdict_lines(page)
    if not lines:
        return "", False, None

    tables = _detect_table_grids(page)
    if not tables:
        # Sort lines in reading order (handle simple 2-column pages if present)
        ordered = _sort_reading_order(lines, float(page.rect.width))
        text = "\n".join(ln["text"] for ln in ordered)
        return re.sub(r"\n{3,}", "\n\n", text).strip(), False, None

    # Partition lines into table-contained lines vs normal flow lines
    table_line_buckets: list[list[dict]] = [[] for _ in tables]
    flow_lines: list[dict] = []

    for ln in lines:
        placed = False
        for t_idx, tbl in enumerate(tables):
            tx0, ty0, tx1, ty1 = tbl["bbox"]
            if tx0 <= ln["cx"] <= tx1 and ty0 <= ln["cy"] <= ty1:
                table_line_buckets[t_idx].append(ln)
                placed = True
                break
        if not placed:
            flow_lines.append(ln)

    # Render each table and interleave with flow lines by y-coordinate
    items: list[tuple[float, float, str]] = []
    for ln in flow_lines:
        items.append((ln["bbox"][1], ln["bbox"][0], ln["text"]))

    page_has_table = False
    last_header: list[str] | None = None
    page_h = float(page.rect.height)

    for t_idx, tbl in enumerate(tables):
        is_top_table = tbl["bbox"][1] < page_h * 0.22
        carry_hdr = prev_table_header if (t_idx == 0 and is_top_table) else None
        md, hdr = _render_table_markdown(tbl, table_line_buckets[t_idx], carry_hdr)
        if md:
            if "| --- |" in md:
                page_has_table = True
            items.append((tbl["bbox"][1], 0.0, "\n" + md + "\n"))
            if tbl["bbox"][3] > page_h * 0.75:
                last_header = hdr

    items.sort(key=lambda x: (round(x[0], 1), x[1]))
    combined = "\n".join(it[2] for it in items)
    combined = re.sub(r"\n{3,}", "\n\n", combined).strip()
    return combined, page_has_table, last_header


def _sort_reading_order(lines: list[dict], page_w: float) -> list[dict]:
    """Detect 2-column layout heuristically; otherwise sort top-to-bottom."""
    mid = page_w * 0.5
    left_only = [ln for ln in lines if ln["bbox"][2] < mid + 8.0]
    right_only = [ln for ln in lines if ln["bbox"][0] > mid - 8.0]
    spanning = [ln for ln in lines if ln not in left_only and ln not in right_only]

    # Only treat as 2-column if substantial lines sit cleanly on both halves
    if len(left_only) >= 8 and len(right_only) >= 8 and len(spanning) <= max(4, len(lines) // 5):
        top_span = [ln for ln in spanning if ln["bbox"][1] < 140.0]
        bot_span = [ln for ln in spanning if ln["bbox"][1] >= 140.0]
        return (
            sorted(top_span, key=lambda x: (x["bbox"][1], x["bbox"][0]))
            + sorted(left_only, key=lambda x: (x["bbox"][1], x["bbox"][0]))
            + sorted(right_only, key=lambda x: (x["bbox"][1], x["bbox"][0]))
            + sorted(bot_span, key=lambda x: (x["bbox"][1], x["bbox"][0]))
        )

    return sorted(lines, key=lambda x: (round(x["bbox"][1], 1), x["bbox"][0]))


def _is_toc_like(text: str) -> bool:
    if not text:
        return False
    if len(TOC_DOTS_RE.findall(text)) >= 4:
        return True
    head = text[:200]
    if "[ 목 차 ]" in head or "[목차]" in head or "목  차" in head:
        return True
    return False


def _is_guide_or_summary(text: str) -> bool:
    head = text[:350]
    markers = (
        "보험약관 가이드",
        "보험약관 요약서",
        "약관의 핵심 체크항목",
        "주요내용 요약서",
    )
    return any(m in head for m in markers)


def _build_toc_page_map(doc: pymupdf.Document) -> dict[int, dict]:
    """Build page -> {rider_name, section_type} map from built-in PDF TOC bookmarks."""
    toc = doc.get_toc()
    if not toc:
        return {}

    page_map: dict[int, dict] = {}
    current_l1 = ""
    current_l2 = ""

    # Sort by page ascending preserving bookmark order
    entries = [(lvl, re.sub(r"\s+", " ", title).strip(), pg) for lvl, title, pg in toc if pg >= 1]
    for idx, (lvl, title, pg) in enumerate(entries):
        if lvl == 1:
            current_l1 = title
            current_l2 = ""
        elif lvl == 2:
            current_l2 = title

        next_pg = entries[idx + 1][2] if idx + 1 < len(entries) else len(doc) + 1
        rider = current_l2 or current_l1 or "주계약/보통약관"
        if "별표" in rider or "별표" in title:
            sec = "별표"
        elif "특약" in rider:
            sec = "특별약관"
        elif "가이드" in rider or "요약서" in rider:
            sec = "약관 가이드/요약서"
        else:
            sec = "보통약관/주계약"

        for p in range(pg, min(next_pg, len(doc) + 1)):
            page_map[p] = {"rider_name": rider[:60], "section_type": sec}

    return page_map


def _detect_rider_from_text(page_text: str, current_rider: str, current_section: str) -> tuple[str, str]:
    head = page_text[:360]
    if _is_guide_or_summary(page_text):
        return "약관 가이드/요약서", "약관 가이드/요약서"
    if APPENDIX_RE.search(head):
        return current_rider, "별표"

    # Detect explicit rider start pages (e.g., "무배당 고액치료비암보장특약(갱신형) 약관")
    m_rider = RIDER_TITLE_RE.search(head)
    if m_rider and ("제1관" in head or "제1조" in head or "목 차" in head or "약관" in m_rider.group(1)):
        rider_title = re.sub(r"\s+", " ", m_rider.group(1)).strip()
        rider_title = re.sub(r"\s*약관\s*$", "", rider_title).strip()
        if len(rider_title) >= 4:
            return rider_title[:60], "특별약관"

    if ("보통약관" in head or "주계약" in head[:120]) and ("제1관" in head or "제1조" in head):
        return "주계약/보통약관", "보통약관/주계약"

    if current_section == "약관 가이드/요약서" and ("제1관" in head or "제1조" in head):
        return "주계약/보통약관", "보통약관/주계약"

    return current_rider, current_section


def _split_child_segments(text: str, max_chars: int = CHILD_MAX_CHARS, overlap: int = CHILD_OVERLAP_CHARS) -> list[str]:
    """Split a parent article into child search chunks respecting clause numbers (①②③) and Markdown tables."""
    if len(text) <= max_chars:
        return [text]

    # Prefer splitting cleanly before Korean circled clause numbers ①②③... or paragraph breaks
    parts: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            split_pos = -1
            # 1) Try splitting right before a circled clause marker ①-⑮
            m_clause = None
            for m in re.finditer(r"\n(?=[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮])", text[start + max_chars // 3 : end]):
                m_clause = m
            if m_clause is not None:
                split_pos = start + max_chars // 3 + m_clause.start() + 1

            # 2) Otherwise prefer double newline, single newline, or sentence end
            if split_pos == -1:
                for sep in ("\n\n", "\n", "다. ", "다.", ". "):
                    idx = text.rfind(sep, start + max_chars // 2, end)
                    if idx != -1:
                        split_pos = idx + len(sep)
                        break

            if split_pos != -1 and split_pos > start:
                end = split_pos

        seg = text[start:end].strip()
        if seg:
            parts.append(seg)
        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return parts


def parse_policy_pdf(
    pdf_path: Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[PolicyChunk], dict[str, str], dict]:
    """Parse a life insurance policy PDF into Parent-Child chunks with tables, TOC hierarchy, and cross-references.

    Returns (child_chunks, parent_texts_map, doc_meta).
    """
    doc_name = format_doc_name(pdf_path)
    doc_id = compute_file_hash(pdf_path)

    doc = pymupdf.open(str(pdf_path))
    total_pages = len(doc)
    toc_map = _build_toc_page_map(doc)

    blocks: list[dict] = []
    current_rider = "주계약/보통약관"
    current_section = "보통약관/주계약"
    current_chapter = ""
    current_article = "개요/안내"
    prev_table_header: list[str] | None = None
    table_pages_count = 0

    for page_idx in range(total_pages):
        page_num = page_idx + 1
        page = doc[page_idx]
        cleaned, page_has_table, prev_table_header = _extract_page_content(page, prev_table_header)
        if page_has_table:
            table_pages_count += 1

        if progress_callback and (page_num % 25 == 0 or page_num == total_pages):
            progress_callback(page_num, total_pages)

        if not cleaned or len(cleaned) < 20:
            continue

        # Update rider & section hierarchy (PDF TOC bookmarks take priority when present)
        if page_num in toc_map:
            current_rider = toc_map[page_num]["rider_name"]
            current_section = toc_map[page_num]["section_type"]
        else:
            current_rider, current_section = _detect_rider_from_text(
                cleaned, current_rider, current_section
            )

        is_toc = _is_toc_like(cleaned)
        if is_toc:
            blocks.append(
                {
                    "rider_name": current_rider,
                    "section_type": "목차",
                    "chapter": current_chapter,
                    "article": "목차",
                    "page_start": page_num,
                    "page_end": page_num,
                    "is_toc": True,
                    "has_table": page_has_table,
                    "text": cleaned,
                }
            )
            continue

        if _is_guide_or_summary(cleaned):
            current_section = "약관 가이드/요약서"
            current_article = "약관 가이드/요약서"
            blocks.append(
                {
                    "rider_name": "약관 가이드/요약서",
                    "section_type": "약관 가이드/요약서",
                    "chapter": "",
                    "article": "약관 가이드/요약서",
                    "page_start": page_num,
                    "page_end": page_num,
                    "is_toc": False,
                    "has_table": page_has_table,
                    "text": cleaned,
                }
            )
            continue

        lines = cleaned.splitlines()
        buffer: list[str] = []
        buf_rider = current_rider
        buf_section = current_section
        buf_chapter = current_chapter
        buf_article = current_article

        def flush_buffer() -> None:
            nonlocal buffer
            content = "\n".join(buffer).strip()
            if content:
                has_tbl = "| --- |" in content
                if (
                    blocks
                    and not blocks[-1]["is_toc"]
                    and blocks[-1]["article"] == buf_article
                    and blocks[-1]["rider_name"] == buf_rider
                    and blocks[-1]["page_end"] >= page_num - 1
                    and len(blocks[-1]["text"]) + len(content) <= PARENT_MAX_CHARS
                ):
                    blocks[-1]["text"] += "\n" + content
                    blocks[-1]["page_end"] = page_num
                    blocks[-1]["has_table"] = blocks[-1]["has_table"] or has_tbl
                else:
                    blocks.append(
                        {
                            "rider_name": buf_rider,
                            "section_type": buf_section,
                            "chapter": buf_chapter,
                            "article": buf_article,
                            "page_start": page_num,
                            "page_end": page_num,
                            "is_toc": False,
                            "has_table": has_tbl,
                            "text": content,
                        }
                    )
            buffer = []

        prev_nonempty_line = ""
        for line in lines:
            chap_m = CHAPTER_RE.match(line)
            if chap_m and len(line) <= 65:
                current_chapter = re.sub(r"\s+", " ", chap_m.group(1)).strip()

            app_m = APPENDIX_RE.match(line)
            art_m = ARTICLE_RE.match(line) if not app_m else None

            if app_m and len(line) <= 75:
                flush_buffer()
                current_section = "별표"
                current_article = re.sub(r"\s+", " ", app_m.group(1)).strip()
                buf_rider = current_rider
                buf_section = current_section
                buf_chapter = current_chapter
                buf_article = current_article
                buffer.append(line)
            elif art_m and _is_real_article_heading(line, art_m, prev_nonempty_line):
                flush_buffer()
                current_article = re.sub(r"\s+", " ", art_m.group(1)).strip()
                buf_rider = current_rider
                buf_section = current_section
                buf_chapter = current_chapter
                buf_article = current_article
                buffer.append(line)
            else:
                buffer.append(line)

            if line.strip():
                prev_nonempty_line = line.strip()

        flush_buffer()

    doc.close()

    # Build Parent-Child chunks
    chunks: list[PolicyChunk] = []
    parents: dict[str, str] = {}
    parent_seq = 0
    chunk_seq = 0

    for blk in blocks:
        raw_parent = blk["text"].strip()
        if len(raw_parent) < 25:
            continue

        parent_seq += 1
        parent_id = f"{doc_id}_P{parent_seq:05d}"
        parents[parent_id] = raw_parent[:PARENT_MAX_CHARS]

        article_key = normalize_article_key(blk["article"])
        page_label = (
            f"p.{blk['page_start']}"
            if blk["page_start"] == blk["page_end"]
            else f"p.{blk['page_start']}-{blk['page_end']}"
        )
        segments = _split_child_segments(raw_parent, CHILD_MAX_CHARS, CHILD_OVERLAP_CHARS)

        for seg_idx, seg in enumerate(segments):
            chunk_seq += 1
            part_tag = f" ({seg_idx + 1}/{len(segments)})" if len(segments) > 1 else ""
            header = (
                f"[{doc_name} > {blk['rider_name']} > {blk['article']}{part_tag} | {page_label}]"
            )
            refs = extract_references(seg, article_key)
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{doc_id}_{chunk_seq:05d}",
                    parent_id=parent_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    file_name=pdf_path.name,
                    rider_name=blk["rider_name"],
                    section_type=blk["section_type"],
                    chapter=blk["chapter"],
                    article=blk["article"],
                    article_key=article_key,
                    references=refs,
                    has_table=("| --- |" in seg) or blk["has_table"],
                    page_start=blk["page_start"],
                    page_end=blk["page_end"],
                    is_toc=blk["is_toc"],
                    text=f"{header}\n{seg}",
                    raw_text=seg,
                )
            )

    unique_riders = sorted({c.rider_name for c in chunks if c.rider_name})
    doc_meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "file_name": pdf_path.name,
        "file_size": pdf_path.stat().st_size,
        "total_pages": total_pages,
        "table_pages": table_pages_count,
        "num_parents": len(parents),
        "num_chunks": len(chunks),
        "num_riders": len(unique_riders),
        "toc_bookmarks": len(toc_map) > 0,
    }
    return chunks, parents, doc_meta
