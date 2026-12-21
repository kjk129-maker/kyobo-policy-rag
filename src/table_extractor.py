from __future__ import annotations

import hashlib
import re
from typing import Any

import pymupdf

TOC_DOTS_RE = re.compile(r"[…\.·]{5,}")
CLAUSE_REF_RE = re.compile(r"제\s*\d+\s*조(?:의\s*\d+)?(?:\s*제\s*\d+\s*호)?")
PAYOUT_TIER_RE = re.compile(r"\[([^\[\]]{1,24})\]\s*([0-9,]+(?:\s*(?:만|억|천)?\s*원|%))")
BASIS_AMOUNT_RE = re.compile(r"기준\s*[:：]\s*([^)\n]+)")
DEDUCT_START_RE = re.compile(r"^\s*(?:1\s*회\s*당\s*)?[0-9,]+\s*(?:만|천)\s*원")

KEY_TABLE_TITLE_MARKERS = (
    "보험금 지급기준표",
    "보험금지급기준표",
    "보험금등 지급예시",
    "보험금등지급예시",
    "지급예시",
    "정액형 1종",
    "정액형1종",
    "정액형 2종",
    "정액형2종",
    "체증형 1종",
    "체증형1종",
    "세증형1종",
    "체증형 2종",
    "체증형2종",
    "신체의 제관절 정상각도",
    "정상각도",
    "통원항목별 공제금액",
    "통원항목별공제금액",
    "3대 비급여",
    "3대비급여",
    "보장종목별 보상내용",
    "보상내용",
)
KEY_TABLE_VALUE_MARKERS = (
    "지급금액",
    "지급액",
    "지 급 액",
    "급여명",
    "급 여 명",
    "지급사유",
    "공제금액",
    "보상금액",
    "자기부담금",
    "생존연금",
    "정상각도",
    "만원",
)


def is_key_benefit_table_page(raw_text: str) -> bool:
    """Return True only for non-TOC pages containing high-value payout/deductible/coverage tables."""
    if not raw_text or len(raw_text) < 40:
        return False
    if len(TOC_DOTS_RE.findall(raw_text)) >= 4:
        return False
    if len(re.findall(r"[…\.·]{2,}\s*\d+", raw_text)) >= 3:
        return False
    compact = raw_text.replace("\n", " ")
    head_nospace = re.sub(r"\s+", "", compact[:60])
    if "목차" in head_nospace or "차례" in head_nospace:
        return False
    if not any(m in compact for m in KEY_TABLE_TITLE_MARKERS):
        return False
    return any(v in compact for v in KEY_TABLE_VALUE_MARKERS)


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).replace("\n", " ").replace("|", "/")
    return re.sub(r"\s{2,}", " ", s).strip()


def _join_label_parts(parts: list[str]) -> str:
    cleaned = [p.strip() for p in parts if p and p.strip()]
    if not cleaned:
        return ""
    return re.sub(r"\s{2,}", " ", " ".join(cleaned)).strip()


def _project_rows_with_y(
    table: pymupdf.table.Table,
    header_row_idx: int,
) -> tuple[list[str], list[dict]]:
    """Project sparse PyMuPDF table cells into logical header columns preserving row y-bounds."""
    raw_rows = table.extract()
    if not raw_rows or header_row_idx >= len(raw_rows):
        return [], []

    hdr_texts = [_clean_cell(c) for c in raw_rows[header_row_idx]]
    band_defs: list[tuple[float, float, str]] = []
    tbl_cells = table.rows[header_row_idx].cells
    for col_i, txt in enumerate(hdr_texts):
        if not txt:
            continue
        bbox = tbl_cells[col_i] if col_i < len(tbl_cells) else None
        if bbox is not None:
            band_defs.append((float(bbox[0]), float(bbox[2]), txt))

    if len(band_defs) < 2:
        num_cols = max(len(r) for r in raw_rows)
        active = [
            c for c in range(num_cols)
            if any(c < len(r) and _clean_cell(r[c]) for r in raw_rows[header_row_idx:])
        ]
        if len(active) < 2:
            return [], []
        headers = [
            _clean_cell(raw_rows[header_row_idx][c]) if c < len(raw_rows[header_row_idx]) else ""
            for c in active
        ]
        body_items: list[dict] = []
        for r_idx in range(header_row_idx + 1, len(raw_rows)):
            r_vals = raw_rows[r_idx]
            r_cells = table.rows[r_idx].cells
            vals = [_clean_cell(r_vals[c]) if c < len(r_vals) else "" for c in active]
            if not any(vals):
                continue
            ys = [
                (float(r_cells[c][1]), float(r_cells[c][3]))
                for c in active
                if c < len(r_cells) and r_cells[c] is not None and _clean_cell(r_vals[c] if c < len(r_vals) else "")
            ]
            y0 = min(y[0] for y in ys) if ys else 0.0
            y1 = max(y[1] for y in ys) if ys else 0.0
            body_items.append({"cols": vals, "y0": y0, "y1": y1, "cy": (y0 + y1) / 2.0})
        return headers, body_items

    band_defs.sort(key=lambda b: b[0])
    headers = [b[2] for b in band_defs]
    n_bands = len(band_defs)
    tbl_x0, _, tbl_x1, _ = table.bbox
    cuts: list[float] = [float(tbl_x0) - 5.0]
    for i in range(n_bands - 1):
        cuts.append((band_defs[i][1] + band_defs[i + 1][0]) / 2.0)
    cuts.append(float(tbl_x1) + 5.0)

    body_items = []
    for r_idx in range(header_row_idx + 1, len(raw_rows)):
        r_vals = raw_rows[r_idx]
        r_cells = table.rows[r_idx].cells
        buckets: list[list[str]] = [[] for _ in range(n_bands)]
        ys: list[tuple[float, float]] = []
        for c_i, val in enumerate(r_vals):
            txt = _clean_cell(val)
            if not txt:
                continue
            bbox = r_cells[c_i] if c_i < len(r_cells) else None
            if bbox is not None:
                cx = (float(bbox[0]) + float(bbox[2])) / 2.0
                ys.append((float(bbox[1]), float(bbox[3])))
                target_b = n_bands - 1
                for b_i in range(n_bands):
                    if cuts[b_i] <= cx < cuts[b_i + 1]:
                        target_b = b_i
                        break
            else:
                target_b = min(c_i, n_bands - 1)
            buckets[target_b].append(txt)
        row_out = [" ".join(b).strip() for b in buckets]
        if any(row_out):
            y0 = min(y[0] for y in ys) if ys else 0.0
            y1 = max(y[1] for y in ys) if ys else 0.0
            body_items.append({"cols": row_out, "y0": y0, "y1": y1, "cy": (y0 + y1) / 2.0})

    return headers, body_items


def _find_header_row_idx(raw_rows: list[list[Any]]) -> int:
    hdr_kws = (
        "구분",
        "구 분",
        "항목",
        "항 목",
        "급여명",
        "급 여 명",
        "지급사유",
        "지 급 사 유",
        "지급금액",
        "지 급 금 액",
        "지급액",
        "지 급 액",
        "생존연금",
        "정상각도",
        "공제금액",
        "보상금액",
    )
    best_idx = 0
    best_score = -1
    for idx, r in enumerate(raw_rows[:12]):
        non_empty = [_clean_cell(c) for c in r if _clean_cell(c)]
        if len(non_empty) < 2:
            continue
        joined = " ".join(non_empty)
        hits = sum(1 for kw in hdr_kws if kw in joined)
        if hits > best_score:
            best_score = hits
            best_idx = idx
    return best_idx


def _merge_deductible_rows(headers: list[str], body_items: list[dict]) -> list[list[str]]:
    """Group line-split rows in deductible tables (<표1> 통원항목별 공제금액) into logical tiers."""
    amt_col = len(headers) - 1
    item_cols = list(range(amt_col))

    tiers: list[dict[str, list[str]]] = []
    cur_items: list[str] = []
    cur_amt: list[str] = []

    for it in body_items:
        row = it["cols"]
        item_txt = " ".join(row[c].strip() for c in item_cols if row[c].strip()).strip()
        amt_txt = row[amt_col].strip()

        if amt_txt and DEDUCT_START_RE.match(amt_txt) and cur_amt:
            tiers.append({"items": cur_items, "amt": cur_amt})
            cur_items = []
            cur_amt = []

        if item_txt:
            cur_items.append(item_txt)
        if amt_txt:
            cur_amt.append(amt_txt)

    if cur_items or cur_amt:
        tiers.append({"items": cur_items, "amt": cur_amt})

    result: list[list[str]] = []
    for t in tiers:
        item_str = re.sub(r"\s{2,}", " ", " ".join(t["items"])).strip()
        amt_str = re.sub(r"\s{2,}", " ", " ".join(t["amt"])).strip()
        if item_str or amt_str:
            row_out = [""] * len(headers)
            row_out[0] = item_str
            row_out[amt_col] = amt_str
            result.append(row_out)
    return result


def _merge_payout_rows_by_y(headers: list[str], body_items: list[dict]) -> list[list[str]]:
    """Reconstruct vertically-merged label rows using EXACT geometric y-center containment."""
    n_cols = len(headers)
    if n_cols < 2 or not body_items:
        return [it["cols"] for it in body_items]

    hdr_joined = " ".join(headers).replace(" ", "")
    is_deductible = ("공제금액" in hdr_joined or "항목" in hdr_joined) and "지급사유" not in hdr_joined
    if is_deductible:
        return _merge_deductible_rows(headers, body_items)

    if n_cols == 3 and ("지급사유" in hdr_joined or "지급금액" in hdr_joined or "보상금액" in hdr_joined):
        data_rows: list[dict] = []
        label_only_rows: list[dict] = []

        for it in body_items:
            c0, c1, c2 = it["cols"][0].strip(), it["cols"][1].strip(), it["cols"][2].strip()
            if c1 or c2:
                data_rows.append(
                    {
                        "c0_parts": [c0] if c0 else [],
                        "extra_labels": [],
                        "c1": c1,
                        "c2": c2,
                        "y0": it["y0"],
                        "y1": it["y1"],
                        "cy": it["cy"],
                    }
                )
            elif c0:
                label_only_rows.append({"text": c0, "y0": it["y0"], "y1": it["y1"], "cy": it["cy"]})

        # Assign every label-only cell strictly to the data row whose [y0, y1] contains its y-center
        if data_rows:
            for lbl in label_only_rows:
                matched_idx: int | None = None
                for di, dr in enumerate(data_rows):
                    if dr["y0"] - 2.0 <= lbl["cy"] <= dr["y1"] + 2.0:
                        matched_idx = di
                        break
                if matched_idx is None:
                    # Fallback to nearest data row by vertical center distance (within 35pt)
                    best_d = 9999.0
                    for di, dr in enumerate(data_rows):
                        dist = abs(lbl["cy"] - dr["cy"])
                        if dist < best_d and dist <= 35.0:
                            best_d = dist
                            matched_idx = di
                if matched_idx is not None:
                    data_rows[matched_idx]["extra_labels"].append(lbl["text"])

        out: list[list[str]] = []
        for dr in data_rows:
            if dr["c0_parts"]:
                label = _join_label_parts(dr["c0_parts"])
                # If a shared group label (e.g., "암진단 보험금 (제7조 제1호)") sits inside this row,
                # append its clause ref cleanly without clobbering the specific benefit name
                extra_joined = _join_label_parts(dr["extra_labels"])
                m_ref = CLAUSE_REF_RE.search(extra_joined)
                if m_ref and m_ref.group(0) not in label:
                    label = f"{label} ({m_ref.group(0)})"
            else:
                label = _join_label_parts(dr["extra_labels"])
            out.append([label, dr["c1"], dr["c2"]])
        return out

    return [it["cols"] for it in body_items if any(it["cols"])]


def _rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    if not headers or not rows:
        return ""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        padded = r + [""] * (len(headers) - len(r))
        lines.append("| " + " | ".join(padded[: len(headers)]) + " |")
    return "\n".join(lines)


def _classify_table_type(headers: list[str], raw_text: str) -> str:
    h_str = " ".join(headers).replace(" ", "")
    t_str = raw_text.replace(" ", "")
    if "공제금액" in h_str or "통원항목별공제금액" in t_str:
        return "DEDUCTIBLE_TABLE"
    if (
        "지급금액" in h_str
        or "지급액" in h_str
        or "급여명" in h_str
        or "지급기준표" in t_str
        or "지급예시" in t_str
    ):
        return "PAYOUT_TABLE"
    return "COVERAGE_TABLE"


def _process_single_table(tab: pymupdf.table.Table, page_text: str) -> dict | None:
    raw_rows = tab.extract()
    if not raw_rows or len(raw_rows) < 2:
        return None
    hdr_idx = _find_header_row_idx(raw_rows)
    headers, body_items = _project_rows_with_y(tab, hdr_idx)
    if len(headers) < 2 or not body_items:
        return None

    rows = _merge_payout_rows_by_y(headers, body_items)
    if not rows:
        return None

    md = _rows_to_markdown(headers, rows)
    if not md:
        return None

    x0, y0, x1, y1 = tab.bbox
    return {
        "bbox": (float(x0), float(y0), float(x1), float(y1)),
        "headers": headers,
        "rows": rows,
        "markdown": md,
        "table_type": _classify_table_type(headers, page_text),
    }


def extract_precision_tables(page: pymupdf.Page, raw_text: str) -> list[dict]:
    """Extract precision Markdown + structured tables on key benefit/deductible pages."""
    results: list[dict] = []
    seen_sigs: set[str] = set()

    def _add_unique(processed: dict) -> bool:
        sig = re.sub(r"\s+", "", processed["markdown"])[:180]
        if sig in seen_sigs:
            return False
        seen_sigs.add(sig)
        results.append(processed)
        return True

    # 1) Detect nested <표1> / <표2> deductible tables first (e.g., 실손의료비보험 p.21, p.26)
    nested_bboxes: list[tuple[float, float, float, float]] = []
    compact_text = raw_text.replace(" ", "")
    if "통원항목별공제금액" in compact_text or "＜표1>" in compact_text or "<표1>" in compact_text:
        found_nested = False
        for marker in ("표1", "표 1"):
            rects = page.search_for(marker)
            for r in rects:
                clip = pymupdf.Rect(0, max(0, r.y0 - 4), page.rect.width, page.rect.height)
                clip_tabs = page.find_tables(clip=clip)
                for ct in clip_tabs.tables:
                    processed = _process_single_table(ct, raw_text)
                    if processed and processed["table_type"] == "DEDUCTIBLE_TABLE":
                        joined_rows = " ".join(" ".join(rw) for rw in processed["rows"])
                        if ("만원" in joined_rows or "공제" in joined_rows) and _add_unique(processed):
                            nested_bboxes.append(processed["bbox"])
                            found_nested = True
                            break
                if found_nested:
                    break
            if found_nested:
                break

    # 2) Extract main page tables (skip any already covered by a nested <표1> table)
    page_tabs = page.find_tables()
    for tab in page_tabs.tables:
        tb = tab.bbox
        contains_nested = any(
            tb[0] - 8 <= nb[0] and tb[1] - 8 <= nb[1] and tb[2] + 8 >= nb[2] and tb[3] + 8 >= nb[3]
            for nb in nested_bboxes
        )
        if contains_nested:
            continue
        processed = _process_single_table(tab, raw_text)
        if processed:
            _add_unique(processed)

    results.sort(key=lambda t: (round(t["bbox"][1], 1), t["bbox"][0]))
    return results


def parse_structured_benefit_rows(
    doc_id: str,
    product_name: str,
    rider_name: str,
    appendix_or_article: str,
    page_num: int,
    page_text: str,
    extracted_tables: list[dict],
) -> list[dict]:
    """Convert extracted payout/deductible tables into normalized structured JSON records."""
    if not extracted_tables:
        return []

    m_basis = BASIS_AMOUNT_RE.search(page_text)
    basis_amount = re.sub(r"\s+", " ", m_basis.group(1)).strip()[:80] if m_basis else ""

    records: list[dict] = []
    for tbl in extracted_tables:
        headers = tbl["headers"]
        tbl_type = tbl["table_type"]
        for r_idx, row in enumerate(tbl["rows"]):
            if not any(cell.strip() for cell in row):
                continue

            if tbl_type == "DEDUCTIBLE_TABLE" or len(headers) == 2:
                benefit_name = "통원항목별 공제금액" if tbl_type == "DEDUCTIBLE_TABLE" else row[0][:120]
                trigger_condition = row[0].strip()
                payout_raw = row[-1].strip()
            else:
                benefit_name = row[0].strip()
                trigger_condition = row[1].strip() if len(row) >= 3 else ""
                payout_raw = row[-1].strip()

            if len(payout_raw) < 2 and len(trigger_condition) < 5:
                continue

            m_ref = CLAUSE_REF_RE.search(benefit_name)
            clause_ref = m_ref.group(0).strip() if m_ref else ""

            tiers: list[dict[str, str]] = []
            for m_t in PAYOUT_TIER_RE.finditer(payout_raw):
                tiers.append(
                    {
                        "period": re.sub(r"\s+", "", m_t.group(1)),
                        "amount": re.sub(r"\s+", "", m_t.group(2)),
                    }
                )

            sig = f"{doc_id}|{page_num}|{tbl_type}|{r_idx}|{benefit_name[:40]}|{payout_raw[:40]}"
            row_id = f"{doc_id}_T{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"

            records.append(
                {
                    "row_id": row_id,
                    "doc_id": doc_id,
                    "product_name": product_name,
                    "rider_name": rider_name,
                    "appendix_or_article": appendix_or_article,
                    "table_type": tbl_type,
                    "basis_amount": basis_amount,
                    "benefit_name": benefit_name[:200],
                    "clause_ref": clause_ref,
                    "trigger_condition": trigger_condition[:800],
                    "payout_tiers": tiers,
                    "payout_raw": payout_raw[:500],
                    "page_num": page_num,
                }
            )

    return records
