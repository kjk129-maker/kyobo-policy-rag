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
    POLICIES_DIR,
    get_embed_model,
    get_gemini_api_key,
)
from src.pdf_parser import PolicyChunk, parse_policy_pdf

ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,%-][A-Za-z0-9]+)*|제\s*\d+\s*조|별\s*표\s*\d+")
HANGUL_RUN_RE = re.compile(r"[가-힣]+")


def tokenize_korean(text: str) -> list[str]:
    """Space-agnostic Korean + alphanumeric tokenizer for insurance policy BM25.

    Generates exact article/code/number tokens plus Hangul 2-grams and 3-grams
    so queries match even when PDFs lack spaces between Korean words.
    """
    if not text:
        return []
    tokens: list[str] = []

    # 1) Exact article numbers, ICD codes, numbers, percentages, English words
    for m in ALNUM_TOKEN_RE.findall(text):
        norm = re.sub(r"\s+", "", m).lower()
        if norm:
            tokens.append(norm)

    # 2) Space-tolerant Hangul n-grams (2-gram & 3-gram)
    for run in HANGUL_RUN_RE.findall(text):
        n = len(run)
        if n == 1:
            tokens.append(run)
        elif n == 2:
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


class PolicyRAGIndex:
    """Local Hybrid (BM25 + Gemini Vector Embedding) Index for Insurance Policies."""

    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        self.index_dir = index_dir
        self.chunks_path = index_dir / CHUNKS_PATH.name
        self.embeddings_path = index_dir / EMBEDDINGS_PATH.name
        self.manifest_path = index_dir / MANIFEST_PATH.name

        self.chunks: list[PolicyChunk] = []
        self.manifest: dict = {}
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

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

    def _build_bm25(self) -> None:
        tokenized = [tokenize_korean(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def load(self) -> bool:
        """Load persisted chunks, manifest, and optional vector embeddings from disk."""
        if not self.chunks_path.exists():
            return False

        with self.chunks_path.open("r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        self.chunks = [PolicyChunk.from_dict(item) for item in raw_chunks]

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

        self._build_bm25()
        return True

    def build_chunks_from_dir(
        self,
        policies_dir: Path = POLICIES_DIR,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Parse all PDFs in policies_dir and save chunk + BM25 index."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        pdf_files = sorted(policies_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"PDF 약관 파일이 없습니다: {policies_dir}")

        all_chunks: list[PolicyChunk] = []
        docs_meta: list[dict] = []

        for idx, pdf_path in enumerate(pdf_files):
            def _page_cb(cur: int, tot: int, name: str = pdf_path.name, i: int = idx) -> None:
                if progress_callback:
                    base = i / len(pdf_files)
                    frac = (cur / max(tot, 1)) / len(pdf_files)
                    progress_callback(f"PDF 파싱 중: {name} ({cur}/{tot}p)", base + frac)

            chunks, meta = parse_policy_pdf(pdf_path, progress_callback=_page_cb)
            all_chunks.extend(chunks)
            docs_meta.append(meta)

        self.chunks = all_chunks
        self.embeddings = None  # Invalidate stale embeddings when chunks rebuild
        if self.embeddings_path.exists():
            self.embeddings_path.unlink()

        with self.chunks_path.open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False)

        self.manifest = {
            "documents": docs_meta,
            "total_chunks": len(self.chunks),
            "total_pages": sum(d["total_pages"] for d in docs_meta),
            "has_embeddings": False,
            "embed_model": None,
        }
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)

        if progress_callback:
            progress_callback("BM25 키워드 인덱스 생성 중...", 0.98)
        self._build_bm25()

        if progress_callback:
            progress_callback("청킹 및 BM25 인덱스 완료", 1.0)
        return self.manifest

    def build_embeddings(
        self,
        api_key: str | None = None,
        embed_model: str | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Generate Gemini dense vector embeddings for all indexed chunks."""
        if not self.chunks:
            raise RuntimeError("먼저 PDF 파싱/청킹을 실행해야 합니다.")

        key = get_gemini_api_key(api_key)
        if not key:
            raise ValueError("GEMINI_API_KEY가 설정되어 있지 않습니다.")

        model_name = get_embed_model(embed_model)
        client = genai.Client(api_key=key)

        # Auto-fallback to an available embedding model if the configured one is unavailable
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

            # Retry with exponential backoff on transient rate limit / network errors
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
        top_k: int = 8,
        doc_filter: list[str] | None = None,
        api_key: str | None = None,
        embed_model: str | None = None,
        use_semantic: bool = True,
    ) -> tuple[list[RetrievedChunk], str]:
        """Hybrid search (BM25 + Gemini Vector RRF) with automatic BM25 fallback.

        Returns (results, mode_label).
        """
        if not self.is_loaded:
            return [], "unloaded"

        allowed_indices: set[int] | None = None
        if doc_filter:
            allowed_set = set(doc_filter)
            allowed_indices = {
                i for i, c in enumerate(self.chunks) if c.doc_name in allowed_set
            }
            if not allowed_indices:
                return [], "empty_filter"

        # 1) BM25 scores
        q_tokens = tokenize_korean(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if (self.bm25 and q_tokens) else np.zeros(len(self.chunks))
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
            if rank_counter >= 60:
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
                    if v_rank >= 60:
                        break
                mode = "Hybrid 검색 (Gemini 벡터 + BM25)"
            except Exception:
                mode = "BM25 키워드 검색 (임베딩 쿼리 폴백)"

        # 3) Reciprocal Rank Fusion (RRF) with TOC penalty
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
            # Demote pure table-of-contents pages so actual clauses win
            if chunk.is_toc:
                score *= 0.35

            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k], mode
