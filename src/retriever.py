from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from src.config import (
    CHUNKS_PATH,
    EMBED_BATCH_SIZE,
    EMBEDDINGS_PATH,
    INDEX_DIR,
    MANIFEST_PATH,
    PARENTS_PATH,
    POLICIES_DIR,
    get_embed_model,
    get_gemini_api_key,
)
from src.pdf_parser import PolicyChunk, parse_policy_pdf

ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,%-][A-Za-z0-9]+)*|제\s*\d+\s*조|별\s*표\s*\d+")
HANGUL_RUN_RE = re.compile(r"[가-힣]+")


def tokenize_korean(text: str) -> list[str]:
    """Space-agnostic Korean + alphanumeric tokenizer for insurance policy BM25."""
    if not text:
        return []
    tokens: list[str] = []

    for m in ALNUM_TOKEN_RE.findall(text):
        norm = re.sub(r"\s+", "", m).lower()
        if norm:
            tokens.append(norm)

    for run in HANGUL_RUN_RE.findall(text):
        n = len(run)
        if n <= 2:
            tokens.append(run)
        else:
            for i in range(n - 1):
                tokens.append(run[i : i + 2])
            for i in range(n - 2):
                tokens.append(run[i : i + 3])

    return tokens


@dataclass
class RetrievedChunk:
    chunk: PolicyChunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    parent_text: str = ""
    is_reference: bool = False
    referenced_by: str = ""

    @property
    def context_text(self) -> str:
        """Full Parent article text when available, else child excerpt."""
        return self.parent_text or self.chunk.raw_text


class PolicyRAGIndex:
    """Local Hybrid (BM25 + Gemini Vector) Index with Parent-Child & Cross-Reference expansion."""

    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        self.index_dir = index_dir
        self.chunks_path = index_dir / CHUNKS_PATH.name
        self.parents_path = index_dir / PARENTS_PATH.name
        self.embeddings_path = index_dir / EMBEDDINGS_PATH.name
        self.manifest_path = index_dir / MANIFEST_PATH.name

        self.chunks: list[PolicyChunk] = []
        self.parents: dict[str, str] = {}
        self.manifest: dict = {}
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

        # Cross-reference lookup maps:
        # (doc_name, rider_name, article_key) -> first matching PolicyChunk
        # (doc_name, article_key) -> first matching PolicyChunk (great for 별표)
        self._scoped_lookup: dict[tuple[str, str, str], PolicyChunk] = {}
        self._doc_lookup: dict[tuple[str, str], PolicyChunk] = {}

    @property
    def is_loaded(self) -> bool:
        return len(self.chunks) > 0 and self.bm25 is not None

    @property
    def has_embeddings(self) -> bool:
        return (
            self.embeddings is not None
            and len(self.chunks) > 0
            and self.embeddings.shape[0] == len(self.chunks)
        )

    @property
    def doc_names(self) -> list[str]:
        seen: list[str] = []
        for c in self.chunks:
            if c.doc_name not in seen:
                seen.append(c.doc_name)
        return seen

    def rider_names(self, doc_filter: list[str] | None = None) -> list[str]:
        seen: list[str] = []
        allowed = set(doc_filter) if doc_filter else None
        for c in self.chunks:
            if allowed and c.doc_name not in allowed:
                continue
            if c.rider_name and c.rider_name not in seen:
                seen.append(c.rider_name)
        return seen

    def _build_auxiliary_indexes(self) -> None:
        tokenized = [tokenize_korean(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

        self._scoped_lookup.clear()
        self._doc_lookup.clear()
        for c in self.chunks:
            if c.is_toc or not c.article_key:
                continue
            sk = (c.doc_name, c.rider_name, c.article_key)
            if sk not in self._scoped_lookup:
                self._scoped_lookup[sk] = c
            dk = (c.doc_name, c.article_key)
            if dk not in self._doc_lookup:
                self._doc_lookup[dk] = c

    def get_parent_text(self, chunk: PolicyChunk) -> str:
        if chunk.parent_id and chunk.parent_id in self.parents:
            return self.parents[chunk.parent_id]
        return chunk.raw_text

    def load(self) -> bool:
        """Load persisted chunks, parents, manifest, and optional vector embeddings from disk."""
        if not self.chunks_path.exists():
            return False

        with self.chunks_path.open("r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        self.chunks = [PolicyChunk.from_dict(item) for item in raw_chunks]

        if self.parents_path.exists():
            with self.parents_path.open("r", encoding="utf-8") as f:
                self.parents = json.load(f)
        else:
            self.parents = {}

        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                self.manifest = json.load(f)

        if self.embeddings_path.exists():
            data = np.load(self.embeddings_path)
            arr = data["embeddings"]
            if arr.shape[0] == len(self.chunks):
                self.embeddings = arr.astype(np.float32)
            else:
                self.embeddings = None
        else:
            self.embeddings = None

        self._build_auxiliary_indexes()
        return True

    def build_chunks_from_dir(
        self,
        policies_dir: Path = POLICIES_DIR,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Parse all PDFs in policies_dir and save Parent-Child + BM25 index."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        pdf_files = sorted(policies_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"PDF 약관 파일이 없습니다: {policies_dir}")

        all_chunks: list[PolicyChunk] = []
        all_parents: dict[str, str] = {}
        docs_meta: list[dict] = []

        for idx, pdf_path in enumerate(pdf_files):
            def _page_cb(cur: int, tot: int, name: str = pdf_path.name, i: int = idx) -> None:
                if progress_callback:
                    base = i / len(pdf_files)
                    frac = (cur / max(tot, 1)) / len(pdf_files)
                    progress_callback(f"PDF 정밀 파싱 중 (표/목차/띄어쓰기 복원): {name} ({cur}/{tot}p)", base + frac)

            chunks, parents, meta = parse_policy_pdf(pdf_path, progress_callback=_page_cb)
            all_chunks.extend(chunks)
            all_parents.update(parents)
            docs_meta.append(meta)

        self.chunks = all_chunks
        self.parents = all_parents
        self.embeddings = None
        if self.embeddings_path.exists():
            self.embeddings_path.unlink()

        with self.chunks_path.open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False)

        with self.parents_path.open("w", encoding="utf-8") as f:
            json.dump(self.parents, f, ensure_ascii=False)

        self.manifest = {
            "schema_version": 2,
            "documents": docs_meta,
            "total_chunks": len(self.chunks),
            "total_parents": len(self.parents),
            "total_pages": sum(d["total_pages"] for d in docs_meta),
            "total_table_pages": sum(d.get("table_pages", 0) for d in docs_meta),
            "has_embeddings": False,
            "embed_model": None,
        }
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)

        if progress_callback:
            progress_callback("BM25 및 상호참조 인덱스 생성 중...", 0.98)
        self._build_auxiliary_indexes()

        if progress_callback:
            progress_callback("정밀 파싱 및 Parent-Child 인덱스 완료", 1.0)
        return self.manifest

    def build_embeddings(
        self,
        api_key: str | None = None,
        embed_model: str | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Generate Gemini dense vector embeddings for all indexed child chunks."""
        if not self.chunks:
            raise RuntimeError("먼저 PDF 파싱/청킹을 실행해야 합니다.")

        key = get_gemini_api_key(api_key)
        if not key:
            raise ValueError("GEMINI_API_KEY가 설정되어 있지 않습니다.")

        model_name = get_embed_model(embed_model)
        client = genai.Client(api_key=key)

        try:
            avail_embed = [
                m.name.removeprefix("models/")
                for m in client.models.list()
                if m.name
                and "embed" in m.name.lower()
                and any("embed" in str(a).lower() for a in (getattr(m, "supported_actions", None) or []))
            ]
            if avail_embed and model_name not in avail_embed:
                model_name = avail_embed[0]
        except Exception:
            pass

        vectors: list[list[float]] = []
        total = len(self.chunks)

        for start in range(0, total, EMBED_BATCH_SIZE):
            batch = self.chunks[start : start + EMBED_BATCH_SIZE]
            texts = [c.text for c in batch]

            for attempt in range(4):
                try:
                    resp = client.models.embed_content(
                        model=model_name,
                        contents=texts,
                        config=types.EmbedContentConfig(
                            task_type="RETRIEVAL_DOCUMENT",
                        ),
                    )
                    batch_vecs = [e.values for e in resp.embeddings]
                    vectors.extend(batch_vecs)
                    break
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(
                            f"임베딩 생성 실패 (chunk {start}~{start + len(batch)}): {exc}"
                        ) from exc
                    time.sleep(2.0 * (attempt + 1))

            if progress_callback:
                done = min(start + len(batch), total)
                progress_callback(
                    f"Gemini 벡터 임베딩 생성 중... ({done}/{total} 청크)",
                    done / total,
                )

        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        mat = mat / norms

        self.embeddings = mat
        np.savez_compressed(self.embeddings_path, embeddings=mat)

        self.manifest["has_embeddings"] = True
        self.manifest["embed_model"] = model_name
        self.manifest["embedding_dim"] = int(mat.shape[1])
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)

        if progress_callback:
            progress_callback("Gemini 벡터 인덱스 생성 완료", 1.0)
        return self.manifest

    def search(
        self,
        query: str,
        top_k: int = 12,
        doc_filter: list[str] | None = None,
        rider_filter: list[str] | None = None,
        api_key: str | None = None,
        embed_model: str | None = None,
        use_semantic: bool = True,
        dedup_parent: bool = True,
    ) -> tuple[list[RetrievedChunk], str]:
        """Hybrid search (BM25 + Gemini Vector RRF) on child chunks with Parent-Child expansion."""
        if not self.is_loaded:
            return [], "unloaded"

        allowed_indices: set[int] | None = None
        if doc_filter or rider_filter:
            doc_set = set(doc_filter) if doc_filter else None
            rider_set = set(rider_filter) if rider_filter else None
            allowed_indices = {
                i
                for i, c in enumerate(self.chunks)
                if (doc_set is None or c.doc_name in doc_set)
                and (rider_set is None or c.rider_name in rider_set)
            }
            if not allowed_indices:
                return [], "empty_filter"

        # 1) BM25 scores on child chunks
        q_tokens = tokenize_korean(query)
        bm25_scores = (
            self.bm25.get_scores(q_tokens)
            if (self.bm25 and q_tokens)
            else np.zeros(len(self.chunks))
        )
        bm25_order = np.argsort(bm25_scores)[::-1]

        bm25_ranks: dict[int, int] = {}
        rank_counter = 0
        for idx in bm25_order:
            i = int(idx)
            if allowed_indices is not None and i not in allowed_indices:
                continue
            if bm25_scores[i] <= 0:
                break
            rank_counter += 1
            bm25_ranks[i] = rank_counter
            if rank_counter >= 80:
                break

        # 2) Optional dense vector scores
        vector_ranks: dict[int, int] = {}
        mode = "BM25 키워드 검색"
        key = get_gemini_api_key(api_key)
        if use_semantic and self.has_embeddings and key:
            try:
                model_name = self.manifest.get("embed_model") or get_embed_model(embed_model)
                client = genai.Client(api_key=key)
                resp = client.models.embed_content(
                    model=model_name,
                    contents=query,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
                )
                q_vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
                norm = float(np.linalg.norm(q_vec))
                if norm > 0:
                    q_vec = q_vec / norm
                sims = self.embeddings @ q_vec
                vec_order = np.argsort(sims)[::-1]
                v_rank = 0
                for idx in vec_order:
                    i = int(idx)
                    if allowed_indices is not None and i not in allowed_indices:
                        continue
                    v_rank += 1
                    vector_ranks[i] = v_rank
                    if v_rank >= 80:
                        break
                mode = "Hybrid 검색 (Gemini 벡터 + BM25)"
            except Exception:
                mode = "BM25 키워드 검색 (임베딩 쿼리 폴백)"

        # 3) Reciprocal Rank Fusion (RRF) with TOC demotion
        rrf_k = 60.0
        candidate_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())
        scored: list[RetrievedChunk] = []

        for idx in candidate_ids:
            score = 0.0
            b_rank = bm25_ranks.get(idx)
            v_rank = vector_ranks.get(idx)
            if b_rank is not None:
                score += 1.0 / (rrf_k + b_rank)
            if v_rank is not None:
                score += 1.25 / (rrf_k + v_rank)

            chunk = self.chunks[idx]
            if chunk.is_toc:
                score *= 0.30

            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                    parent_text=self.get_parent_text(chunk),
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)

        if not dedup_parent:
            return scored[:top_k], mode

        # Deduplicate by parent_id so LLM gets distinct full articles
        deduped: list[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for hit in scored:
            pid = hit.chunk.parent_id or hit.chunk.chunk_id
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            deduped.append(hit)
            if len(deduped) >= top_k:
                break

        return deduped, mode

    def expand_references(
        self,
        hits: list[RetrievedChunk],
        max_extra: int = 3,
    ) -> list[RetrievedChunk]:
        """Automatically pull in cross-referenced 별표 / 제N조 clauses cited by top hits."""
        if not hits or max_extra <= 0:
            return hits

        existing_parents = {h.chunk.parent_id or h.chunk.chunk_id for h in hits}
        extras: list[RetrievedChunk] = []

        # Prioritize appendix references (별표) first, then same-rider article references
        for hit in hits[:4]:
            c = hit.chunk
            if not c.references:
                continue
            ordered_refs = sorted(
                c.references,
                key=lambda r: (0 if r.startswith("별표") else 1, r),
            )
            for ref_key in ordered_refs:
                if len(extras) >= max_extra:
                    break
                target: PolicyChunk | None = None
                if ref_key.startswith("별표"):
                    target = self._doc_lookup.get((c.doc_name, ref_key))
                else:
                    target = self._scoped_lookup.get((c.doc_name, c.rider_name, ref_key))
                    if target is None:
                        target = self._doc_lookup.get((c.doc_name, ref_key))

                if target is None:
                    continue
                t_pid = target.parent_id or target.chunk_id
                if t_pid in existing_parents:
                    continue
                existing_parents.add(t_pid)
                extras.append(
                    RetrievedChunk(
                        chunk=target,
                        score=hit.score * 0.75,
                        parent_text=self.get_parent_text(target),
                        is_reference=True,
                        referenced_by=f"{c.article} (p.{c.page_start}) → {ref_key}",
                    )
                )
            if len(extras) >= max_extra:
                break

        return hits + extras
