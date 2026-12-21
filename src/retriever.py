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
    BENEFIT_TABLES_PATH,
    CHUNKS_PATH,
    EMBED_BATCH_SIZE,
    EMBEDDINGS_PATH,
    INDEX_DIR,
    MANIFEST_PATH,
    PARENT_EMBEDDINGS_PATH,
    PARENTS_PATH,
    POLICIES_DIR,
    get_embed_model,
    get_gemini_api_key,
)
from src.pdf_parser import PolicyChunk, parse_policy_pdf

ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,%-][A-Za-z0-9]+)*|제\s*\d+\s*조|별\s*표\s*\d+")
HANGUL_RUN_RE = re.compile(r"[가-힣]+")
RETRY_DELAY_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s|retryDelay['\":\s]+(\d+)s", re.IGNORECASE)

# Korean life/health insurance domain synonym dictionary (zero-latency query enrichment)
INSURANCE_SYNONYMS: dict[str, str] = {
    "유사암": "제자리암 경계성종양 기타피부암 갑상선암",
    "소액암": "제자리암 경계성종양 기타피부암 갑상선암 대장점막내암",
    "실비": "실손의료비 급여 비급여 본인부담금 자기부담금",
    "실손": "실손의료비 급여 비급여 본인부담금 자기부담금",
    "도수치료": "도수치료 체외충격파치료 증식치료 3대비급여",
    "체외충격파": "도수치료 체외충격파치료 증식치료 3대비급여",
    "주사료": "비급여 주사료 3대비급여",
    "mri": "자기공명영상진단 MRI MRA 3대비급여",
    "면책": "보상하지 않는 사항 지급하지 않는 사유 암보장개시일 90일",
    "면책기간": "암보장개시일 계약일부터 90일",
    "감액": "50% 지급 계약일부터 1년 2년 미만 감액",
    "자기부담금": "자기부담금 공제금액 본인부담금 20% 30%",
    "공제": "자기부담금 공제금액 본인부담금",
    "갱신": "갱신형 갱신주기 보험기간 갱신계약",
    "재진단": "재진단암 두번째암 원발암 전이암 재발암",
    "두번째암": "플러스두번째암 재진단암 원발암 전이암",
    "항암": "항암약물치료 항암방사선치료 암직접치료",
    "고지의무": "계약 전 알릴 의무 위반의 효과",
    "알릴의무": "계약 전 알릴 의무 위반의 효과",
    "청약철회": "청약의 철회 15일 30일",
    "부활": "해지된 계약의 부활 효력회복",
}

NUMERIC_INTENT_HINTS = ("얼마", "한도", "비율", "%", "만원", "자기부담금", "공제", "지급률", "금액", "횟수", "비교")


def expand_domain_synonyms(query: str) -> str:
    """Append exact Korean insurance policy terminology for colloquial query terms."""
    if not query:
        return query
    lower_q = query.lower()
    additions: list[str] = []
    for key, expansion in INSURANCE_SYNONYMS.items():
        if key in lower_q:
            additions.append(expansion)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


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


def _parse_retry_seconds(exc: Exception, default_sec: float = 35.0) -> float:
    m = RETRY_DELAY_RE.search(str(exc))
    if m:
        val = m.group(1) or m.group(2)
        try:
            return max(float(val) + 2.0, 5.0)
        except ValueError:
            pass
    return default_sec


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
    """Local Hybrid (BM25 + Parent/Child Gemini Vector) Index with Domain Boost & Cross-Reference Expansion."""

    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        self.index_dir = index_dir
        self.chunks_path = index_dir / CHUNKS_PATH.name
        self.parents_path = index_dir / PARENTS_PATH.name
        self.benefit_tables_path = index_dir / BENEFIT_TABLES_PATH.name
        self.embeddings_path = index_dir / EMBEDDINGS_PATH.name
        self.parent_embeddings_path = index_dir / PARENT_EMBEDDINGS_PATH.name
        self.manifest_path = index_dir / MANIFEST_PATH.name

        self.chunks: list[PolicyChunk] = []
        self.parents: dict[str, str] = {}
        self.benefit_tables: list[dict] = []
        self.manifest: dict = {}

        # Child-level embeddings (legacy) and Parent-level embeddings (preferred, compact float16->float32)
        self.embeddings: np.ndarray | None = None
        self.parent_embeddings: np.ndarray | None = None
        self.parent_id_order: list[str] = []
        self._parent_to_first_chunk: dict[str, PolicyChunk] = {}

        self.bm25: BM25Okapi | None = None
        self._scoped_lookup: dict[tuple[str, str, str], PolicyChunk] = {}
        self._doc_lookup: dict[tuple[str, str], PolicyChunk] = {}
        self._common_appendix_lookup: dict[tuple[str, str], PolicyChunk] = {}
        self._main_rider_by_doc: dict[str, str] = {}
        self._rider_articles: dict[tuple[str, str], list[PolicyChunk]] = {}

    @property
    def is_loaded(self) -> bool:
        return len(self.chunks) > 0 and self.bm25 is not None

    @property
    def has_parent_embeddings(self) -> bool:
        return (
            self.parent_embeddings is not None
            and len(self.parent_id_order) > 0
            and self.parent_embeddings.shape[0] == len(self.parent_id_order)
        )

    @property
    def has_embeddings(self) -> bool:
        if self.has_parent_embeddings:
            return True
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
        self._common_appendix_lookup.clear()
        self._main_rider_by_doc.clear()
        self._parent_to_first_chunk.clear()
        self._rider_articles.clear()

        seen_rider_pids: set[str] = set()
        for c in self.chunks:
            pid = c.parent_id or c.chunk_id
            if pid not in self._parent_to_first_chunk:
                self._parent_to_first_chunk[pid] = c
            if c.is_toc or not c.article_key:
                continue
            if c.section_type == "부록/법령":
                continue

            if c.doc_name not in self._main_rider_by_doc and (
                "주계약" in c.rider_name or "보통약관" in c.rider_name
            ):
                self._main_rider_by_doc[c.doc_name] = c.rider_name

            sk = (c.doc_name, c.rider_name, c.article_key)
            if sk not in self._scoped_lookup:
                self._scoped_lookup[sk] = c

            dk = (c.doc_name, c.article_key)
            if dk not in self._doc_lookup:
                self._doc_lookup[dk] = c

            if (c.article_key.startswith("별표") or c.article_key.startswith("별첨")) and (
                "주계약" in c.rider_name
                or "보통약관" in c.rider_name
                or "공통 별첨" in c.rider_name
                or "장해" in c.rider_name
            ):
                if dk not in self._common_appendix_lookup:
                    self._common_appendix_lookup[dk] = c

            if pid not in seen_rider_pids:
                seen_rider_pids.add(pid)
                self._rider_articles.setdefault((c.doc_name, c.rider_name), []).append(c)

    def resolve_reference(
        self,
        source_chunk: PolicyChunk,
        ref_key: str,
    ) -> tuple[PolicyChunk | None, str]:
        """Resolve a cross-reference strictly within contract scope to prevent cross-rider or law collisions."""
        if not ref_key or source_chunk.section_type == "부록/법령":
            return None, ""

        doc_name = source_chunk.doc_name
        rider_name = source_chunk.rider_name

        if ref_key.startswith("별표") or ref_key.startswith("별첨"):
            target = self._scoped_lookup.get((doc_name, rider_name, ref_key))
            if target is None:
                target = self._common_appendix_lookup.get((doc_name, ref_key))
            return target, "APPENDIX"

        if ref_key.startswith("주계약:"):
            art_key = ref_key.split(":", 1)[1]
            main_r = self._main_rider_by_doc.get(doc_name, "주계약/보통약관")
            target = self._scoped_lookup.get((doc_name, main_r, art_key))
            return target, "MAIN_CONTRACT"

        # Strictly same (doc_name, rider_name) — never fall back across riders or to external laws
        target = self._scoped_lookup.get((doc_name, rider_name, ref_key))
        return target, "ARTICLE"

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

        self.benefit_tables = []
        if self.benefit_tables_path.exists():
            with self.benefit_tables_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.benefit_tables.append(json.loads(line))

        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                self.manifest = json.load(f)

        # Load Parent-level embeddings first (preferred)
        self.parent_embeddings = None
        self.parent_id_order = []
        if self.parent_embeddings_path.exists():
            try:
                data = np.load(self.parent_embeddings_path, allow_pickle=False)
                arr = data["embeddings"].astype(np.float32)
                pids = [str(x) for x in data["parent_ids"].tolist()]
                if arr.shape[0] == len(pids) and len(pids) > 0:
                    self.parent_embeddings = arr
                    self.parent_id_order = pids
            except Exception:
                self.parent_embeddings = None
                self.parent_id_order = []

        # Optional child-level embeddings
        self.embeddings = None
        if self.embeddings_path.exists():
            try:
                data = np.load(self.embeddings_path, allow_pickle=False)
                arr = data["embeddings"]
                if arr.shape[0] == len(self.chunks):
                    self.embeddings = arr.astype(np.float32)
            except Exception:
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
        all_benefit_rows: list[dict] = []
        docs_meta: list[dict] = []

        for idx, pdf_path in enumerate(pdf_files):
            def _page_cb(cur: int, tot: int, name: str = pdf_path.name, i: int = idx) -> None:
                if progress_callback:
                    base = i / len(pdf_files)
                    frac = (cur / max(tot, 1)) / len(pdf_files)
                    progress_callback(
                        f"PDF 정밀 파싱 중 (표/목차/띄어쓰기 복원): {name} ({cur}/{tot}p)",
                        base + frac,
                    )

            chunks, parents, b_rows, meta = parse_policy_pdf(pdf_path, progress_callback=_page_cb)
            all_chunks.extend(chunks)
            all_parents.update(parents)
            all_benefit_rows.extend(b_rows)
            docs_meta.append(meta)

        self.chunks = all_chunks
        self.parents = all_parents
        self.benefit_tables = all_benefit_rows
        self.embeddings = None
        self.parent_embeddings = None
        self.parent_id_order = []
        for stale in (self.embeddings_path, self.parent_embeddings_path):
            if stale.exists():
                stale.unlink()

        with self.chunks_path.open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False)

        with self.parents_path.open("w", encoding="utf-8") as f:
            json.dump(self.parents, f, ensure_ascii=False)

        with self.benefit_tables_path.open("w", encoding="utf-8") as f:
            for row in self.benefit_tables:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        self.manifest = {
            "schema_version": 5,
            "documents": docs_meta,
            "total_chunks": len(self.chunks),
            "total_parents": len(self.parents),
            "total_benefit_rows": len(self.benefit_tables),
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

    def _resolve_embed_model(self, client: genai.Client, embed_model: str | None) -> str:
        model_name = get_embed_model(embed_model)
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
        return model_name

    def build_parent_embeddings(
        self,
        api_key: str | None = None,
        embed_model: str | None = None,
        batch_size: int = 45,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Build compact float16 Parent-level Gemini embeddings with 429 auto-wait and resumable checkpointing."""
        if not self.parents:
            raise RuntimeError("먼저 PDF 파싱/청킹을 실행해야 합니다.")

        key = get_gemini_api_key(api_key)
        if not key:
            raise ValueError("GEMINI_API_KEY가 설정되어 있지 않습니다.")

        client = genai.Client(api_key=key)
        model_name = self._resolve_embed_model(client, embed_model)

        # Build ordered list of (parent_id, rich_text_for_embedding)
        ordered_pids = list(self.parents.keys())
        ckpt_path = self.index_dir / "parent_embeddings_ckpt.npz"

        done_map: dict[str, np.ndarray] = {}
        if ckpt_path.exists():
            try:
                ckpt = np.load(ckpt_path, allow_pickle=False)
                c_pids = [str(x) for x in ckpt["parent_ids"].tolist()]
                c_vecs = ckpt["embeddings"].astype(np.float32)
                for pid, vec in zip(c_pids, c_vecs):
                    if pid in self.parents:
                        done_map[pid] = vec
            except Exception:
                done_map = {}

        remaining = [pid for pid in ordered_pids if pid not in done_map]
        total = len(ordered_pids)

        if progress_callback and done_map:
            progress_callback(
                f"기존 체크포인트에서 이어서 진행 ({len(done_map)}/{total} Parent 완료)",
                len(done_map) / total,
            )

        for start in range(0, len(remaining), batch_size):
            batch_pids = remaining[start : start + batch_size]
            texts: list[str] = []
            for pid in batch_pids:
                c = self._parent_to_first_chunk.get(pid)
                prefix = (
                    f"[{c.doc_name} > {c.rider_name} > {c.article} | p.{c.page_start}]\n"
                    if c
                    else ""
                )
                texts.append((prefix + self.parents[pid])[:2200])

            for attempt in range(8):
                try:
                    resp = client.models.embed_content(
                        model=model_name,
                        contents=texts,
                        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                    )
                    for pid, emb in zip(batch_pids, resp.embeddings):
                        vec = np.asarray(emb.values, dtype=np.float32)
                        norm = float(np.linalg.norm(vec))
                        done_map[pid] = vec / norm if norm > 0 else vec
                    break
                except Exception as exc:
                    msg = str(exc).upper()
                    is_rate = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg
                    if not is_rate or attempt == 7:
                        raise RuntimeError(f"Parent 임베딩 생성 실패 ({len(done_map)}/{total}): {exc}") from exc
                    wait_s = _parse_retry_seconds(exc, default_sec=35.0)
                    if progress_callback:
                        progress_callback(
                            f"무료 티어 분당 한도 대기 중... {int(wait_s)}초 후 자동 재개 ({len(done_map)}/{total})",
                            len(done_map) / total,
                        )
                    time.sleep(wait_s)

            # Save checkpoint after every batch
            cur_pids = [p for p in ordered_pids if p in done_map]
            cur_mat = np.stack([done_map[p] for p in cur_pids]).astype(np.float16)
            np.savez_compressed(
                ckpt_path,
                parent_ids=np.asarray(cur_pids),
                embeddings=cur_mat,
            )
            if progress_callback:
                progress_callback(
                    f"Parent 벡터 임베딩 생성 중... ({len(cur_pids)}/{total})",
                    len(cur_pids) / total,
                )

        # Finalize compact float16 parent_embeddings.npz
        final_mat_f32 = np.stack([done_map[p] for p in ordered_pids]).astype(np.float32)
        np.savez_compressed(
            self.parent_embeddings_path,
            parent_ids=np.asarray(ordered_pids),
            embeddings=final_mat_f32.astype(np.float16),
        )
        if ckpt_path.exists():
            ckpt_path.unlink()

        self.parent_embeddings = final_mat_f32
        self.parent_id_order = ordered_pids
        self.manifest["has_embeddings"] = True
        self.manifest["embedding_level"] = "parent"
        self.manifest["embed_model"] = model_name
        self.manifest["embedding_dim"] = int(final_mat_f32.shape[1])
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)

        if progress_callback:
            progress_callback("Parent 벡터 인덱스 생성 완료 (Hybrid 활성화)", 1.0)
        return self.manifest

    def build_embeddings(
        self,
        api_key: str | None = None,
        embed_model: str | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Default to compact Parent-level embeddings to stay fast and Free-Tier friendly."""
        return self.build_parent_embeddings(
            api_key=api_key,
            embed_model=embed_model,
            progress_callback=progress_callback,
        )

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
        """Hybrid search (Domain-enriched BM25 + Parent/Child Gemini Vector RRF + Main-Contract Boost)."""
        if not self.is_loaded:
            return [], "unloaded"

        allowed_indices: set[int] | None = None
        allowed_pids: set[str] | None = None
        if doc_filter or rider_filter:
            doc_set = set(doc_filter) if doc_filter else None
            rider_set = set(rider_filter) if rider_filter else None
            allowed_indices = set()
            allowed_pids = set()
            for i, c in enumerate(self.chunks):
                if (doc_set is None or c.doc_name in doc_set) and (
                    rider_set is None or c.rider_name in rider_set
                ):
                    allowed_indices.add(i)
                    allowed_pids.add(c.parent_id or c.chunk_id)
            if not allowed_indices:
                return [], "empty_filter"

        # Enrich query with insurance domain synonyms for higher recall
        enriched_query = expand_domain_synonyms(query)
        wants_specific_rider = bool(rider_filter) or ("특약" in query)
        wants_numeric_table = any(h in query for h in NUMERIC_INTENT_HINTS)

        # 1) BM25 scores on child chunks, aggregated to best rank per parent_id
        q_tokens = tokenize_korean(enriched_query)
        bm25_scores = (
            self.bm25.get_scores(q_tokens)
            if (self.bm25 and q_tokens)
            else np.zeros(len(self.chunks))
        )
        bm25_order = np.argsort(bm25_scores)[::-1]

        parent_bm25_rank: dict[str, int] = {}
        parent_best_chunk: dict[str, PolicyChunk] = {}
        rank_counter = 0
        for idx in bm25_order:
            i = int(idx)
            if allowed_indices is not None and i not in allowed_indices:
                continue
            if bm25_scores[i] <= 0:
                break
            c = self.chunks[i]
            pid = c.parent_id or c.chunk_id
            if pid not in parent_bm25_rank:
                rank_counter += 1
                parent_bm25_rank[pid] = rank_counter
                parent_best_chunk[pid] = c
                if rank_counter >= 80:
                    break

        # 2) Optional dense vector scores (Parent-level preferred, child-level fallback)
        parent_vec_rank: dict[str, int] = {}
        mode = "BM25 키워드 검색"
        key = get_gemini_api_key(api_key)
        if use_semantic and self.has_embeddings and key:
            try:
                model_name = self.manifest.get("embed_model") or get_embed_model(embed_model)
                client = genai.Client(api_key=key)
                resp = client.models.embed_content(
                    model=model_name,
                    contents=enriched_query,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
                )
                q_vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
                norm = float(np.linalg.norm(q_vec))
                if norm > 0:
                    q_vec = q_vec / norm

                if self.has_parent_embeddings and self.parent_embeddings is not None:
                    sims = self.parent_embeddings @ q_vec
                    vec_order = np.argsort(sims)[::-1]
                    v_rank = 0
                    for idx in vec_order:
                        pid = self.parent_id_order[int(idx)]
                        if allowed_pids is not None and pid not in allowed_pids:
                            continue
                        v_rank += 1
                        parent_vec_rank[pid] = v_rank
                        if pid not in parent_best_chunk and pid in self._parent_to_first_chunk:
                            parent_best_chunk[pid] = self._parent_to_first_chunk[pid]
                        if v_rank >= 80:
                            break
                    mode = "Hybrid 검색 (Parent 벡터 + BM25)"
                elif self.embeddings is not None:
                    sims = self.embeddings @ q_vec
                    vec_order = np.argsort(sims)[::-1]
                    v_rank = 0
                    for idx in vec_order:
                        i = int(idx)
                        if allowed_indices is not None and i not in allowed_indices:
                            continue
                        c = self.chunks[i]
                        pid = c.parent_id or c.chunk_id
                        if pid not in parent_vec_rank:
                            v_rank += 1
                            parent_vec_rank[pid] = v_rank
                            if pid not in parent_best_chunk:
                                parent_best_chunk[pid] = c
                            if v_rank >= 80:
                                break
                    mode = "Hybrid 검색 (Gemini 벡터 + BM25)"
            except Exception:
                mode = "BM25 키워드 검색 (임베딩 쿼리 폴백)"

        # 3) Reciprocal Rank Fusion (RRF) + domain weighting (main contract, tables, TOC/summary)
        rrf_k = 60.0
        candidate_pids = set(parent_bm25_rank.keys()) | set(parent_vec_rank.keys())
        scored: list[RetrievedChunk] = []

        for pid in candidate_pids:
            chunk = parent_best_chunk.get(pid) or self._parent_to_first_chunk.get(pid)
            if chunk is None:
                continue

            score = 0.0
            b_rank = parent_bm25_rank.get(pid)
            v_rank = parent_vec_rank.get(pid)
            if b_rank is not None:
                score += 1.0 / (rrf_k + b_rank)
            if v_rank is not None:
                score += 1.30 / (rrf_k + v_rank)

            # Domain weighting
            if chunk.is_toc:
                score *= 0.25
            elif chunk.section_type == "부록/법령":
                score *= 0.35
            elif chunk.section_type == "부록/안내":
                score *= 0.75
            elif chunk.section_type == "약관 가이드/요약서":
                score *= 0.85
            elif not wants_specific_rider and (
                "주계약" in chunk.rider_name or "보통약관" in chunk.section_type
            ):
                score *= 1.18

            if wants_numeric_table and chunk.has_table:
                score *= 1.12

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
        return scored[:top_k], mode

    def expand_references(
        self,
        hits: list[RetrievedChunk],
        max_extra: int = 4,
    ) -> list[RetrievedChunk]:
        """Automatically pull in cross-referenced 별표 / 제N조 clauses AND companion clauses (세부규정·면책·한도)."""
        if not hits or max_extra <= 0:
            return hits

        existing_parents = {h.chunk.parent_id or h.chunk.chunk_id for h in hits}
        extras: list[RetrievedChunk] = []

        def _try_add(target: PolicyChunk | None, score: float, reason: str) -> bool:
            if target is None or len(extras) >= max_extra:
                return False
            t_pid = target.parent_id or target.chunk_id
            if t_pid in existing_parents:
                return False
            existing_parents.add(t_pid)
            extras.append(
                RetrievedChunk(
                    chunk=target,
                    score=score,
                    parent_text=self.get_parent_text(target),
                    is_reference=True,
                    referenced_by=reason,
                )
            )
            return True

        # Pass 1: Explicit cross-references (별표 N, 별첨, 주계약:제N조, 제N조) across top 6 hits
        for hit in hits[:6]:
            if len(extras) >= max_extra:
                break
            c = hit.chunk
            if c.section_type == "부록/법령" or not c.references:
                continue
            ordered_refs = sorted(
                c.references,
                key=lambda r: (
                    0 if (r.startswith("별표") or r.startswith("별첨")) else (1 if r.startswith("주계약:") else 2),
                    r,
                ),
            )
            for ref_key in ordered_refs:
                if len(extras) >= max_extra:
                    break
                target, _ref_type = self.resolve_reference(c, ref_key)
                _try_add(target, hit.score * 0.78, f"{c.article} (p.{c.page_start}) → {ref_key}")

        # Pass 2: Companion clauses (짝 조항) in the same rider/contract
        # e.g., 지급사유/보상내용 -> 세부규정, 지급하지 않는 사유(면책), 한도
        companion_keywords = ("세부규정", "지급하지 않는", "보상하지 않는", "한도")
        for hit in hits[:4]:
            if len(extras) >= max_extra:
                break
            c = hit.chunk
            if c.section_type == "부록/법령":
                continue
            if not any(k in c.article for k in ("지급사유", "보상내용", "진단확정", "정의")):
                continue
            siblings = self._rider_articles.get((c.doc_name, c.rider_name), [])
            for sib in siblings:
                if len(extras) >= max_extra:
                    break
                if any(ck in sib.article for ck in companion_keywords):
                    _try_add(sib, hit.score * 0.72, f"{c.article} 연관 조항")

        return hits + extras

    def search_benefit_tables(
        self,
        query: str,
        doc_filter: list[str] | None = None,
        rider_filter: list[str] | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Search structured payout/deductible table rows by Korean token overlap."""
        if not self.benefit_tables or not query:
            return []

        enriched = expand_domain_synonyms(query)
        q_tokens = set(tokenize_korean(enriched))
        if not q_tokens:
            return []

        doc_set = set(doc_filter) if doc_filter else None
        rider_set = set(rider_filter) if rider_filter else None

        scored: list[tuple[float, dict]] = []
        for row in self.benefit_tables:
            if doc_set and row.get("product_name") not in doc_set:
                continue
            if rider_set and row.get("rider_name") not in rider_set:
                continue
            blob = " ".join(
                [
                    row.get("product_name", ""),
                    row.get("rider_name", ""),
                    row.get("appendix_or_article", ""),
                    row.get("benefit_name", ""),
                    row.get("trigger_condition", ""),
                    row.get("payout_raw", ""),
                ]
            )
            r_tokens = set(tokenize_korean(blob))
            overlap = len(q_tokens & r_tokens)
            if overlap < 2:
                continue
            score = overlap / (len(q_tokens) ** 0.5)
            # Slight preference for main contract payout/deductible rows unless a rider is explicitly specified
            if not rider_set and ("주계약" in row.get("rider_name", "") or "보통약관" in row.get("rider_name", "")):
                score *= 1.15
            if row.get("payout_tiers") or row.get("table_type") == "DEDUCTIBLE_TABLE":
                score *= 1.10
            scored.append((score, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]
