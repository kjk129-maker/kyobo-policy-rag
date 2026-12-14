from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import pymupdf

from src.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS

# Regex patterns resilient to PDFs with or without spaces between Korean tokens
ARTICLE_RE = re.compile(
    r"^\s*(제\s*\d+\s*조(?:의\s*\d+)?\s*(?:\([^)\n]{1,60}\)|\[[^\]\n]{1,60}\])?)",
    re.MULTILINE,
)
CHAPTER_RE = re.compile(r"^\s*(제\s*\d+\s*관[^\n]{0,50})", re.MULTILINE)
APPENDIX_RE = re.compile(r"^\s*(【?\s*별\s*표\s*\d+(?:-\d+)?\s*】?[^\n]{0,60})", re.MULTILINE)
SPECIAL_RIDER_RE = re.compile(
    r"^\s*((?:\(?무(?:배당)?\)?[^\n]{0,40})?특별약관[^\n]{0,30})",
    re.MULTILINE,
)
TOC_DOTS_RE = re.compile(r"[…\.·]{5,}")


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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PolicyChunk":
        return cls(**data)


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def format_doc_name(pdf_path: Path) -> str:
    return pdf_path.stem.replace("_", " ").strip()


def _clean_page_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            lines.append("")
            continue
        # Drop standalone page number lines like "- 24 -" or "24"
        if re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", line):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_toc_like(text: str) -> bool:
    if not text:
        return False
    dot_matches = len(TOC_DOTS_RE.findall(text))
    if dot_matches >= 4:
        return True
    if "[ 목 차 ]" in text or "[목차]" in text or "목  차" in text:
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


def _detect_section_type(page_text: str, current_section: str) -> str:
    head = page_text[:400]
    if _is_guide_or_summary(page_text):
        return "약관 가이드/요약서"
    if APPENDIX_RE.search(head):
        return "별표"
    if "특별약관" in head and ("제1관" in head or "제1조" in head or "약관" in head[:120]):
        m = SPECIAL_RIDER_RE.search(head)
        if m:
            title = re.sub(r"\s+", " ", m.group(1)).strip()
            return f"특별약관({title[:36]})"
        return "특별약관"
    if "보통약관" in head and ("제1관" in head or "제1조" in head):
        return "보통약관"
    if current_section == "약관 가이드/요약서" and ("제1관" in head or "제1조" in head):
        return "보통약관"
    return current_section


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            # Prefer splitting on paragraph break, newline, or Korean sentence ending
            split_pos = -1
            for sep in ("\n\n", "\n", "다. ", "다.", ". "):
                idx = text.rfind(sep, start + max_chars // 2, end)
                if idx != -1:
                    split_pos = idx + len(sep)
                    break
            if split_pos != -1 and split_pos > start:
                end = split_pos
        segment = text[start:end].strip()
        if segment:
            parts.append(segment)
        if end >= text_len:
            break
        start = max(end - overlap, start + 1)
    return parts


def parse_policy_pdf(
    pdf_path: Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[PolicyChunk], dict]:
    """Parse a life insurance policy PDF into clause-aware chunks with page & article metadata."""
    doc_name = format_doc_name(pdf_path)
    doc_id = compute_file_hash(pdf_path)

    doc = pymupdf.open(str(pdf_path))
    total_pages = len(doc)

    # First pass: extract cleaned page texts with structural markers
    blocks: list[dict] = []
    current_section = "보통약관/안내"
    current_chapter = ""
    current_article = "개요/안내"

    for page_idx in range(total_pages):
        page_num = page_idx + 1
        raw = doc[page_idx].get_text("text")
        cleaned = _clean_page_text(raw)
        if progress_callback and (page_num % 25 == 0 or page_num == total_pages):
            progress_callback(page_num, total_pages)

        if not cleaned or len(cleaned) < 20:
            continue

        is_toc = _is_toc_like(cleaned)
        if not is_toc:
            current_section = _detect_section_type(cleaned, current_section)

        # If TOC page, keep as a single TOC block so it doesn't pollute article boundaries
        if is_toc:
            blocks.append(
                {
                    "section_type": "목차",
                    "chapter": current_chapter,
                    "article": "목차",
                    "page_start": page_num,
                    "page_end": page_num,
                    "is_toc": True,
                    "text": cleaned,
                }
            )
            continue

        # If guide/summary page, keep as summary block so guide tables don't hijack article numbers
        if _is_guide_or_summary(cleaned):
            current_section = "약관 가이드/요약서"
            current_article = "약관 가이드/요약서"
            blocks.append(
                {
                    "section_type": "약관 가이드/요약서",
                    "chapter": "",
                    "article": "약관 가이드/요약서",
                    "page_start": page_num,
                    "page_end": page_num,
                    "is_toc": False,
                    "text": cleaned,
                }
            )
            continue

        # Split page text by article / appendix boundaries
        lines = cleaned.splitlines()
        buffer: list[str] = []
        buf_article = current_article
        buf_chapter = current_chapter
        buf_section = current_section

        def flush_buffer() -> None:
            nonlocal buffer
            content = "\n".join(buffer).strip()
            if content:
                # Merge with previous block if same article on consecutive page and still compact
                if (
                    blocks
                    and not blocks[-1]["is_toc"]
                    and blocks[-1]["article"] == buf_article
                    and blocks[-1]["section_type"] == buf_section
                    and blocks[-1]["page_end"] >= page_num - 1
                    and len(blocks[-1]["text"]) + len(content) <= CHUNK_MAX_CHARS * 2
                ):
                    blocks[-1]["text"] += "\n" + content
                    blocks[-1]["page_end"] = page_num
                else:
                    blocks.append(
                        {
                            "section_type": buf_section,
                            "chapter": buf_chapter,
                            "article": buf_article,
                            "page_start": page_num,
                            "page_end": page_num,
                            "is_toc": False,
                            "text": content,
                        }
                    )
            buffer = []

        for line in lines:
            chap_m = CHAPTER_RE.match(line)
            if chap_m and len(line) <= 60:
                current_chapter = re.sub(r"\s+", " ", chap_m.group(1)).strip()

            app_m = APPENDIX_RE.match(line)
            art_m = ARTICLE_RE.match(line) if not app_m else None

            if app_m and len(line) <= 70:
                flush_buffer()
                current_section = "별표"
                current_article = re.sub(r"\s+", " ", app_m.group(1)).strip()
                buf_section = current_section
                buf_chapter = current_chapter
                buf_article = current_article
                buffer.append(line)
            elif art_m and not TOC_DOTS_RE.search(line):
                flush_buffer()
                current_article = re.sub(r"\s+", " ", art_m.group(1)).strip()
                buf_section = current_section
                buf_chapter = current_chapter
                buf_article = current_article
                buffer.append(line)
            else:
                buffer.append(line)

        flush_buffer()

    doc.close()

    # Second pass: turn structural blocks into sized PolicyChunks with context headers
    chunks: list[PolicyChunk] = []
    chunk_seq = 0
    for blk in blocks:
        raw_text = blk["text"].strip()
        if len(raw_text) < 25:
            continue
        segments = _split_long_text(raw_text, CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS)
        page_label = (
            f"p.{blk['page_start']}"
            if blk["page_start"] == blk["page_end"]
            else f"p.{blk['page_start']}-{blk['page_end']}"
        )
        for seg_idx, seg in enumerate(segments):
            chunk_seq += 1
            part_tag = f" ({seg_idx + 1}/{len(segments)})" if len(segments) > 1 else ""
            header = (
                f"[{doc_name} | {blk['section_type']} | {blk['article']}{part_tag} | {page_label}]"
            )
            full_text = f"{header}\n{seg}"
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{doc_id}_{chunk_seq:05d}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    file_name=pdf_path.name,
                    section_type=blk["section_type"],
                    chapter=blk["chapter"],
                    article=blk["article"],
                    page_start=blk["page_start"],
                    page_end=blk["page_end"],
                    is_toc=blk["is_toc"],
                    text=full_text,
                    raw_text=seg,
                )
            )

    doc_meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "file_name": pdf_path.name,
        "file_size": pdf_path.stat().st_size,
        "total_pages": total_pages,
        "num_chunks": len(chunks),
    }
    return chunks, doc_meta
