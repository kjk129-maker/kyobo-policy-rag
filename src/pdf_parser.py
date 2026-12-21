from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf

from src.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS
from src.table_extractor import (
    extract_precision_tables,
    is_key_benefit_table_page,
    parse_structured_benefit_rows,
)

# Structural regexes
ARTICLE_RE = re.compile(
    r"^\s*(제\s*\d+\s*조(?:의\s*\d+)?\s*(?:\((?:[^()\n]|\([^()\n]*\)){1,95}\)|\[(?:[^\[\]\n]|\[[^\[\]\n]*\]){1,95}\])?)",
    re.MULTILINE,
)
ARTICLE_OPEN_PAREN_RE = re.compile(r"^\s*제\s*\d+\s*조(?:의\s*\d+)?\s*\(")
ARTICLE_OCR_MIXED_RE = re.compile(
    r"^\s*(제\s*\d+\s*조(?:의\s*\d+)?\s*[\(\[]\s*[^\(\)\[\]\n]{1,95}\s*[\)\]])\s*$"
)
LEGAL_LAW_END_RE = re.compile(r"(?:법|령|규칙|고시|조례|기준)[」』'\"\)\s]*$|동법\s*$")


def _try_match_wrapped_article(lines: list[str], line_idx: int, prev_line: str) -> tuple[str | None, int]:
    """Match a 2-3 line wrapped article heading with balanced (possibly nested) parentheses."""
    line = lines[line_idx].strip()
    if TOC_DOTS_RE.search(line) or line.lstrip().startswith("|"):
        return None, 0
    if prev_line and LEGAL_LAW_END_RE.search(prev_line.strip()):
        return None, 0

    # Single-line OCR bracket mismatch (e.g., "제9조 (질병의 범위 및 입원의 정의와 장소]")
    m_ocr = ARTICLE_OCR_MIXED_RE.match(line)
    if m_ocr:
        norm = re.sub(r"\s+", " ", m_ocr.group(1)).strip()
        return norm.replace("[", "(").replace("]", ")"), 0

    if not ARTICLE_OPEN_PAREN_RE.match(line):
        return None, 0
    if line.count("(") <= line.count(")"):
        return None, 0

    combined = line
    consumed = 0
    for j in range(line_idx + 1, min(line_idx + 3, len(lines))):
        nxt = lines[j].strip()
        if not nxt:
            continue
        if TOC_DOTS_RE.search(nxt) or nxt.lstrip().startswith("|"):
            return None, 0
        combined = f"{combined} {nxt}"
        consumed = j - line_idx
        if combined.count("(") == combined.count(")"):
            break

    if combined.count("(") != combined.count(")"):
        return None, 0

    m = ARTICLE_RE.match(combined)
    if not m:
        return None, 0
    if not _is_real_article_heading(combined, m, prev_line):
        return None, 0
    return re.sub(r"\s+", " ", m.group(1)).strip(), consumed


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
APPENDIX_HEADING_RE = re.compile(
    r"^\s*([\(\[【〔<〈]\s*별\s*(?:표|첨)\s*(?:\d+(?:\s*[-~]\s*\d+)?)?\s*[\)\]】〕>〉])\s*(.*)$"
)
APPENDIX_SENTENCE_TAIL_RE = re.compile(
    r"(?:에서\s*정한|에\s*따라|에\s*의한|에\s*따른|참조\)?|과\s*같이|와\s*같이|을\s*말합|라\s*합니|지급합니|계산합니|적용합니|의\s*규정)"
)
APPENDIX_PREV_MID_RE = re.compile(
    r"(?:에\s*대하여|에\s*따라|에\s*의하여|중|및|또는|\[)\s*$"
)
APPENDIX_SKIP_NEXT_RE = re.compile(
    r"^\s*(?:\||1\.|①|\(기준|\[기준|\(주\)|주\))"
)
SPACED_HANGUL_RE = re.compile(r"^(?:[가-힣]\s+){2,}[가-힣]$")

RIDER_SINGLE_LINE_RE = re.compile(
    r"^([가-힣A-Za-z0-9()\s·ㆍ,\-_ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+(?:특별약관|특약)(?:\([가-힣A-Za-z0-9,\s]+\))?(?:\s*[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩI1-9]+(?:형)?)?)\s*약\s*관(?:\s*\([^)]+\))?[_\-\s]*$"
)
RIDER_TWO_LINE_TOP_RE = re.compile(
    r"^([가-힣A-Za-z0-9()\s·ㆍ,\-_ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]*(?:특별약관|특약)(?:\([가-힣A-Za-z0-9,\s]+\))?(?:\s*[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩI1-9]+(?:형)?)?)$"
)
RIDER_TWO_LINE_NEXT_RE = re.compile(
    r"^(?:[ⅠⅡⅢⅣⅤ1-9]형\s*)?약\s*관(?:\s*\([^)]+\))?$"
)
RIDER_NOISE_RE = re.compile(
    r"(?:이\s*특약|선택하여|에\s*따라|해지|준용|부가|체결|부활|납입최고|보험료|※|^\d+[.)]|^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮]|^\[|^‘|^'|^\"|^•)"
)
TOC_DOTS_RE = re.compile(r"[…\.·]{5,}")

# Cross-reference extraction regexes
REF_APPENDIX_RE = re.compile(r"별\s*표\s*(\d+(?:\s*[-~]\s*\d+)?)")
REF_ATTACHMENT_RE = re.compile(r"별\s*첨(?:\s*(\d+))?")
REF_ARTICLE_RE = re.compile(r"제\s*(\d+)\s*조(?:의\s*(\d+))?")
EXTERNAL_LAW_CITATION_RE = re.compile(
    r"(?:[「｢][^」｣\n]{2,65}(?:법|법\s*률|령|규\s*칙|고\s*시|기\s*준)[」｣]"
    r"|[가-힣]{2,22}(?:법\s*률|기본법|특별법|예방법|보호법|관리법|제한법|세법|업법|상법|민법|형법)(?:\s*시행령|\s*시행규칙)?"
    r"|시행령|시행규칙|동\s*법|같은\s*법|같은\s*영|같은\s*규칙|이\s*법)"
    r"(?:\s*\([^)]{1,35}\))?"
    r"\s*제\s*\d+\s*조(?:의\s*\d+)?(?:\s*\([^)]{1,55}\))?(?:\s*제\s*\d+\s*항)?"
    r"(?:\s*(?:,|및|또는)\s*제\s*\d+\s*조(?:의\s*\d+)?(?:\s*\([^)]{1,55}\))?(?:\s*제\s*\d+\s*항)?)*"
)
EXTERNAL_LAW_NEAR_PREFIX_RE = re.compile(r"(?:[」｣]|동\s*법|같은\s*법|시행령|시행규칙)(?![^.]*다\.)")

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


def _normalize_appendix_badge(raw_badge: str) -> str:
    """Normalize bracketed appendix badge like '( 별표 1 )' or '〔별표5〕' to '(별표 1)' or '(별첨)'."""
    inner = re.sub(r"[\(\[【〔<〈\)\]】〕>〉\s]+", "", raw_badge)
    m_app = re.fullmatch(r"별표(\d+(?:[-~]\d+)?)", inner)
    if m_app:
        return f"(별표 {m_app.group(1)})"
    m_att = re.fullmatch(r"별첨(\d+)?", inner)
    if m_att:
        return f"(별첨 {m_att.group(1)})" if m_att.group(1) else "(별첨)"
    return f"({inner})"


def _collapse_spaced_hangul(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    if SPACED_HANGUL_RE.fullmatch(t):
        return t.replace(" ", "")
    return t


def _is_real_appendix_heading(
    line: str,
    app_m: re.Match,
    prev_line: str,
    next_line: str,
    line_idx: int = 1,
) -> bool:
    """Distinguish a real standalone appendix heading like '(별표 1)' from an in-sentence citation."""
    if TOC_DOTS_RE.search(line) or line.lstrip().startswith("|"):
        return False

    rest = app_m.group(2).strip()
    if rest:
        if len(rest) > 65:
            return False
        if APPENDIX_SENTENCE_TAIL_RE.search(rest):
            return False
        return True

    # Standalone badge like "( 별표 1 )" at very top of page is always a real appendix heading
    if line_idx == 0:
        return True
    if prev_line and APPENDIX_PREV_MID_RE.search(prev_line.strip()):
        return False
    if next_line and APPENDIX_SENTENCE_TAIL_RE.search(next_line.strip()):
        return False
    return True


def normalize_article_key(article_title: str) -> str:
    """Normalize article or appendix heading to canonical key like '제5조', '별표3', or '별첨'."""
    if not article_title:
        return ""
    m_app = REF_APPENDIX_RE.search(article_title)
    if m_app:
        return f"별표{re.sub(r'\\s+', '', m_app.group(1))}"
    m_att = REF_ATTACHMENT_RE.search(article_title)
    if m_att:
        return f"별첨{m_att.group(1) or ''}"
    m_art = REF_ARTICLE_RE.search(article_title)
    if m_art:
        suffix = f"의{m_art.group(2)}" if m_art.group(2) else ""
        return f"제{m_art.group(1)}조{suffix}"
    return ""


def extract_references(text: str, self_key: str, section_type: str = "") -> list[str]:
    """Extract normalized cross-references (별표N, 별첨, 제N조, 주계약:제N조) masking external statutes."""
    if not text or section_type in ("부록/법령", "목차"):
        return []

    refs: list[str] = []
    seen: set[str] = set()

    # 1) Appendix & attachment references
    for m in REF_APPENDIX_RE.finditer(text):
        key = f"별표{re.sub(r'\\s+', '', m.group(1))}"
        if key != self_key and key not in seen:
            seen.add(key)
            refs.append(key)
    for m in REF_ATTACHMENT_RE.finditer(text):
        key = f"별첨{m.group(1) or ''}"
        if key != self_key and key not in seen:
            seen.add(key)
            refs.append(key)

    # 2) Mask external statute citations on space-normalized text before scanning 제N조
    flat = re.sub(r"\s+", " ", text)
    masked = EXTERNAL_LAW_CITATION_RE.sub(lambda m: " " * len(m.group(0)), flat)

    for m in REF_ARTICLE_RE.finditer(masked):
        suffix = f"의{m.group(2)}" if m.group(2) else ""
        art_key = f"제{m.group(1)}조{suffix}"
        near_prefix = masked[max(0, m.start() - 32) : m.start()]
        # Skip wrapped/table-interleaved external statute citations (e.g. "동법 [큰 금액] 제42조")
        if EXTERNAL_LAW_NEAR_PREFIX_RE.search(near_prefix):
            continue
        prefix = masked[max(0, m.start() - 18) : m.start()]
        if "주계약" in prefix or "보통약관" in prefix:
            ref_key = f"주계약:{art_key}"
        else:
            ref_key = art_key
        if ref_key != self_key and art_key != self_key and ref_key not in seen:
            seen.add(ref_key)
            refs.append(ref_key)

    return refs[:16]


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
) -> tuple[str, bool, list[str] | None, list[dict]]:
    """Extract clean page text with restored spacing, precision Markdown tables, and raw structured tables."""
    lines = _extract_rawdict_lines(page)
    if not lines:
        return "", False, None, []

    quick_text = "\n".join(ln["text"] for ln in lines)

    # Use PyMuPDF precision table extraction ONLY on key payout/deductible/coverage table pages
    precision_tables: list[dict] = []
    if is_key_benefit_table_page(quick_text):
        try:
            precision_tables = extract_precision_tables(page, quick_text)
        except Exception:
            precision_tables = []

    if precision_tables:
        flow_lines: list[dict] = []
        for ln in lines:
            in_tbl = any(
                tb["bbox"][0] - 3.0 <= ln["cx"] <= tb["bbox"][2] + 3.0
                and tb["bbox"][1] - 3.0 <= ln["cy"] <= tb["bbox"][3] + 3.0
                for tb in precision_tables
            )
            if not in_tbl:
                flow_lines.append(ln)

        items: list[tuple[float, float, str]] = [
            (ln["bbox"][1], ln["bbox"][0], ln["text"]) for ln in flow_lines
        ]
        page_has_table = False
        for tb in precision_tables:
            md = tb["markdown"]
            if md and "| --- |" in md:
                page_has_table = True
                items.append((tb["bbox"][1], 0.0, "\n" + md + "\n"))

        items.sort(key=lambda x: (round(x[0], 1), x[1]))
        combined = "\n".join(it[2] for it in items)
        combined = re.sub(r"\n{3,}", "\n\n", combined).strip()
        return combined, page_has_table, None, precision_tables

    tables = _detect_table_grids(page)
    if not tables:
        ordered = _sort_reading_order(lines, float(page.rect.width))
        text = "\n".join(ln["text"] for ln in ordered)
        return re.sub(r"\n{3,}", "\n\n", text).strip(), False, None, []

    table_line_buckets: list[list[dict]] = [[] for _ in tables]
    flow_lines = []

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

    items = []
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
    return combined, page_has_table, last_header, []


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
        if "인용된 법령" in rider or "법령내용" in rider or "인용된 법령" in title or "법령내용" in title:
            sec = "부록/법령"
        elif "보험용어" in rider or "운용설명서" in rider or "보험용어" in title or "운용설명서" in title:
            sec = "부록/안내"
        elif "별표" in rider or "별첨" in rider or "장해 분류표" in rider or "장해분류표" in rider or "별표" in title or "별첨" in title:
            sec = "별표"
        elif "특약" in rider or "특별약관" in rider:
            sec = "특별약관"
        elif "가이드" in rider or "요약서" in rider:
            sec = "약관 가이드/요약서"
        else:
            sec = "보통약관/주계약"

        for p in range(pg, min(next_pg, len(doc) + 1)):
            page_map[p] = {"rider_name": rider[:65], "section_type": sec}

    return page_map


def _clean_rider_title(raw: str) -> str:
    title = re.sub(r"\s+", " ", raw).strip()
    title = re.sub(r"\s*약\s*관(?:\s*\([^)]+\))?[_\-\s]*$", "", title).strip()
    title = re.sub(r"[_\-\s]+$", "", title).strip()
    return title[:65]


def _detect_rider_from_text(
    page_text: str,
    current_rider: str,
    current_section: str,
    page_num: int = 1,
) -> tuple[str, str]:
    head = page_text[:420]
    raw_lines = [re.sub(r"\s+", " ", l).strip() for l in page_text.splitlines() if l.strip()]
    top_lines = [l for l in raw_lines if not re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", l)][:6]
    top3_joined = " ".join(top_lines[:3])

    # 1) Statute appendix ("[부록] 약관에서 인용된 법령내용") — only in back half of book (never front TOC/guide)
    if (
        page_num > 25
        and ("약관에서 인용된 법령" in head or "아래 법령은 약관에서 인용된 법령" in head)
        and not TOC_DOTS_RE.search(head[:200])
    ):
        return "약관에서 인용된 법령", "부록/법령"

    # Once inside the statute appendix, keep classifying pages as 부록/법령 until a new glossary/guide
    if current_section == "부록/법령":
        if top_lines and any(k in top3_joined for k in ("보험용어 해설", "변액보험 운용설명서")):
            return "부록/안내", "부록/안내"
        return current_rider, current_section

    # 2) Glossary / variable insurance guide — only after front-matter guide pages
    if (
        page_num > 25
        and top_lines
        and any(k in top3_joined for k in ("변액보험 운용설명서", "보험용어 해설"))
        and not TOC_DOTS_RE.search(top3_joined)
    ):
        return "부록/안내", "부록/안내"

    # 3) Policy guide / summary pages
    if _is_guide_or_summary(page_text):
        return "약관 가이드/요약서", "약관 가이드/요약서"

    # 4) Common attachment "( 별첨 ) 장해분류표"
    if re.search(r"[\(\[【〔]\s*별\s*첨\s*[\)\]】〕]", top3_joined) and "장해분류표" in top3_joined.replace(" ", ""):
        return "공통 별첨(장해분류표)", "별표"

    # 5) Single-line rider cover/opening heading (works with or without 무배당/(무))
    for line in top_lines[:3]:
        if len(line) > 72 or TOC_DOTS_RE.search(line) or RIDER_NOISE_RE.search(line):
            continue
        m_single = RIDER_SINGLE_LINE_RE.match(line)
        if m_single:
            title = _clean_rider_title(m_single.group(1))
            if len(title) >= 4 and ("특약" in title or "특별약관" in title):
                return title, "특별약관"

    # 6) Two-line rider cover/opening heading (e.g., "<특약명>\n약관" or "<특약명>\n3형 약관")
    for i in range(min(3, len(top_lines) - 1)):
        l1 = top_lines[i]
        l2 = top_lines[i + 1]
        if len(l1) > 65 or TOC_DOTS_RE.search(l1) or RIDER_NOISE_RE.search(l1):
            continue
        if RIDER_TWO_LINE_TOP_RE.match(l1) and RIDER_TWO_LINE_NEXT_RE.match(l2):
            m_form = re.match(r"^([ⅠⅡⅢⅣⅤ1-9]형)\s*", l2)
            form_suffix = f" {m_form.group(1)}" if m_form else ""
            title = _clean_rider_title(l1 + form_suffix)
            if len(title) >= 4:
                return title, "특별약관"

    # 7) Cover sentence "이 특약의 약관은 ..." paired with a top line mentioning 특약
    if "이 특약의 약관은" in head:
        for line in top_lines[:3]:
            if ("특약" in line or "특별약관" in line) and len(line) <= 65 and not RIDER_NOISE_RE.search(line) and not TOC_DOTS_RE.search(line):
                title = _clean_rider_title(line)
                if len(title) >= 4:
                    return title, "특별약관"

    # 8) Transition out of guide/summary/intro into main contract (DO NOT use "주계약" in head[:120]!)
    if current_section in ("약관 가이드/요약서", "부록/안내") and ("제1관" in head or "제1조" in head) and "특약" not in top3_joined:
        return "주계약/보통약관", "보통약관/주계약"

    if "보통약관" in head[:160] and ("제1관" in head or "제1조" in head) and "특약" not in top3_joined:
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
) -> tuple[list[PolicyChunk], dict[str, str], list[dict], dict]:
    """Parse a life insurance policy PDF into Parent-Child chunks, structured benefit tables, and metadata.

    Returns (child_chunks, parent_texts_map, benefit_table_rows, doc_meta).
    """
    doc_name = format_doc_name(pdf_path)
    doc_id = compute_file_hash(pdf_path)

    doc = pymupdf.open(str(pdf_path))
    total_pages = len(doc)
    toc_map = _build_toc_page_map(doc)

    blocks: list[dict] = []
    benefit_rows: list[dict] = []
    current_rider = "주계약/보통약관"
    current_section = "보통약관/주계약"
    current_chapter = ""
    current_article = "개요/안내"
    prev_table_header: list[str] | None = None
    table_pages_count = 0

    for page_idx in range(total_pages):
        page_num = page_idx + 1
        page = doc[page_idx]
        cleaned, page_has_table, prev_table_header, precision_tables = _extract_page_content(
            page, prev_table_header
        )
        if page_has_table:
            table_pages_count += 1

        if progress_callback and (page_num % 25 == 0 or page_num == total_pages):
            progress_callback(page_num, total_pages)

        if not cleaned or len(cleaned) < 20:
            continue

        is_toc = _is_toc_like(cleaned)
        if is_toc:
            # Do not let TOC pages overwrite current_rider/current_section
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

        # Update rider & section hierarchy (PDF TOC bookmarks take priority when present)
        prev_rider = current_rider
        if page_num in toc_map:
            new_rider = toc_map[page_num]["rider_name"]
            new_sec = toc_map[page_num]["section_type"]
            if new_rider == prev_rider and current_section == "별표" and new_sec not in ("부록/법령", "부록/안내", "약관 가이드/요약서"):
                current_section = "별표"
            else:
                current_rider = new_rider
                current_section = new_sec
        else:
            current_rider, current_section = _detect_rider_from_text(
                cleaned, current_rider, current_section, page_num=page_num
            )

        # Reset chapter/article boundary whenever switching to a new rider/section
        if current_rider != prev_rider:
            current_chapter = ""
            current_article = "약관 표지/안내"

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
        skip_until = -1
        for line_idx, line in enumerate(lines):
            if line_idx <= skip_until:
                if line.strip():
                    prev_nonempty_line = line.strip()
                continue

            # Peek next 1-2 non-empty lines for standalone appendix titles
            next_nonempty_line = ""
            for j in range(line_idx + 1, len(lines)):
                cand = lines[j].strip()
                if cand:
                    next_nonempty_line = cand
                    break

            chap_m = CHAPTER_RE.match(line)
            if chap_m and len(line) <= 65 and current_section != "부록/법령":
                current_chapter = re.sub(r"\s+", " ", chap_m.group(1)).strip()

            app_m = APPENDIX_HEADING_RE.match(line) if current_section != "부록/법령" else None
            art_m = ARTICLE_RE.match(line) if not app_m else None

            if app_m and _is_real_appendix_heading(
                line, app_m, prev_nonempty_line, next_nonempty_line, line_idx=line_idx
            ):
                flush_buffer()
                badge = _normalize_appendix_badge(app_m.group(1))
                rest = _collapse_spaced_hangul(app_m.group(2)) if app_m.group(2).strip() else ""
                if not rest and next_nonempty_line:
                    if (
                        len(next_nonempty_line) <= 65
                        and not ARTICLE_RE.match(next_nonempty_line)
                        and not APPENDIX_HEADING_RE.match(next_nonempty_line)
                        and not CHAPTER_RE.match(next_nonempty_line)
                        and not TOC_DOTS_RE.search(next_nonempty_line)
                        and not APPENDIX_SKIP_NEXT_RE.match(next_nonempty_line)
                    ):
                        rest = _collapse_spaced_hangul(next_nonempty_line)
                title_str = f"{badge} {rest}".strip() if rest else badge
                current_section = "별표"
                current_article = title_str[:80]
                buf_rider = current_rider
                buf_section = current_section
                buf_chapter = current_chapter
                buf_article = current_article
                buffer.append(line)
            elif art_m and _is_real_article_heading(line, art_m, prev_nonempty_line):
                flush_buffer()
                if current_section == "별표":
                    if "별첨" not in current_rider and "장해분류표" not in current_rider:
                        current_section = "특별약관" if "특약" in current_rider else "보통약관/주계약"
                current_article = re.sub(r"\s+", " ", art_m.group(1)).strip()
                buf_rider = current_rider
                buf_section = current_section
                buf_chapter = current_chapter
                buf_article = current_article
                buffer.append(line)
            elif not app_m:
                wrapped_title, extra_consumed = _try_match_wrapped_article(lines, line_idx, prev_nonempty_line)
                if wrapped_title:
                    flush_buffer()
                    if current_section == "별표":
                        if "별첨" not in current_rider and "장해분류표" not in current_rider:
                            current_section = "특별약관" if "특약" in current_rider else "보통약관/주계약"
                    current_article = wrapped_title
                    buf_rider = current_rider
                    buf_section = current_section
                    buf_chapter = current_chapter
                    buf_article = current_article
                    buffer.append(wrapped_title)
                    skip_until = line_idx + extra_consumed
                else:
                    buffer.append(line)
            else:
                buffer.append(line)

            if line.strip():
                prev_nonempty_line = line.strip()

        flush_buffer()

        # Extract structured payout/deductible JSON rows using the finalized article/appendix label for this page
        if precision_tables and current_section != "부록/법령":
            benefit_rows.extend(
                parse_structured_benefit_rows(
                    doc_id=doc_id,
                    product_name=doc_name,
                    rider_name=current_rider,
                    appendix_or_article=current_article,
                    page_num=page_num,
                    page_text=cleaned,
                    extracted_tables=precision_tables,
                )
            )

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
        # Extract references on the FULL parent text so child chunk boundaries never sever a law name from 제N조
        parent_refs = extract_references(raw_parent, article_key, section_type=blk["section_type"])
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
            seg_raw_refs = extract_references(seg, article_key, section_type=blk["section_type"])
            # Keep only references that survive full-parent external-law masking
            parent_ref_set = set(parent_refs)
            refs = [r for r in seg_raw_refs if r in parent_ref_set]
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
        "num_benefit_rows": len(benefit_rows),
        "num_riders": len(unique_riders),
        "toc_bookmarks": len(toc_map) > 0,
    }
    return chunks, parents, benefit_rows, doc_meta
