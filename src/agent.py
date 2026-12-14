from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from src.config import get_chat_model, get_gemini_api_key
from src.retriever import PolicyRAGIndex, RetrievedChunk

SYSTEM_INSTRUCTION = """당신은 생명보험사 약관 전문 AI 어시스턴트입니다.
반드시 제공된 [참고 약관 발췌] 내용만을 근거로 정확하고 이해하기 쉽게 한국어로 답변하세요.

[답변 원칙]
1. 근거 기반: 제공된 약관 조항(본문, Markdown 표, 자동 연결된 별표/참조조항)에 명시된 내용만 사실로 안내하고, 약관에 없는 수치·조건·특약 내용은 절대 추측하거나 지어내지 마세요.
2. 정확한 출처 인용: 핵심 수치, 지급사유, 면책사유, 자기부담금 등을 설명할 때마다 반드시 `[상품명 > 주계약/특약명 > 조항 | p.쪽수]` 형식으로 출처를 표기하세요.
3. 주계약과 특약 명확 구분: 같은 조항 번호(예: 제3조, 제8조)라도 주계약과 특별약관(특약)의 내용이 다르므로, 어느 약관(주계약인지 특정 특약인지) 기준인지 반드시 밝혀주세요.
4. 표·수치 정확성: Markdown 표에 담긴 자기부담금 비율, 연간 한도, 공제금액, 질병코드(C00-C97 등)는 빠뜨리지 말고 정확히 정리하세요.
5. 비교 질문 대응: 두 약관이나 담보를 비교하는 질문이면 마크다운 표를 활용해 항목별로 명확히 비교하세요.
6. 근거 부족 시 안내: 제공된 발췌 내용만으로 단정하기 어려운 경우, 어떤 조항이나 특약을 추가로 확인해야 하는지 솔직하게 안내하세요.
7. 답변 마지막 줄에 "※ 실제 보험금 지급 여부는 가입하신 주계약·특약 구성 및 개별 진단·청구 서류에 따라 달라질 수 있습니다." 안내 문구를 덧붙이세요.
"""


@dataclass
class AgentResponse:
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    retrieval_mode: str = ""
    model_used: str = ""
    target_docs: list[str] = field(default_factory=list)
    reranked: bool = False
    expanded_ref_count: int = 0


class PolicyQAAgent:
    """Agentic RAG Q&A engine with Parent-Child retrieval, Gemini Reranking, and Cross-Reference Expansion."""

    def __init__(
        self,
        index: PolicyRAGIndex,
        api_key: str | None = None,
        chat_model: str | None = None,
    ) -> None:
        self.index = index
        self.api_key = get_gemini_api_key(api_key)
        self.chat_model = get_chat_model(chat_model)

    def _plan_queries(
        self,
        client: genai.Client,
        question: str,
        history: list[dict],
        available_docs: list[str],
        explicit_doc_filter: list[str] | None,
    ) -> tuple[list[str], list[str] | None]:
        """Rewrite follow-up questions and expand Korean insurance terms into 1~3 search queries."""
        recent_turns = history[-4:] if history else []
        history_text = "\n".join(
            f"{'사용자' if m['role'] == 'user' else '어시스턴트'}: {m['content'][:300]}"
            for m in recent_turns
        )

        prompt = f"""사용자 질문을 보험 약관 검색에 최적화된 검색 쿼리(1~3개)로 변환하세요.

[보유 약관 목록]
{json.dumps(available_docs, ensure_ascii=False)}

[최근 대화]
{history_text or "(없음)"}

[현재 질문]
{question}

[규칙]
- 일상 용어를 보험 약관 용어로 확장하세요.
  예) "유사암" -> "제자리암 경계성종양 기타피부암 갑상선암"
  예) "도수치료" -> "비급여 도수치료 체외충격파 증식치료 자기부담금 연간 한도"
  예) "면책기간" -> "암보장개시일 계약일부터 90일"
- 질문이 특정 1개 약관만 명확히 가리키면 target_docs에 해당 약관명만 넣고, 두 약관 비교이거나 불분명하면 null로 두세요.
- 반드시 아래 JSON 형식으로만 응답하세요:
{{"queries": ["검색어1", "검색어2"], "target_docs": null}}"""

        try:
            resp = client.models.generate_content(
                model=self.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            raw = (resp.text or "").strip()
            data = json.loads(raw)
            queries = [
                str(q).strip()
                for q in data.get("queries", [])
                if isinstance(q, str) and q.strip()
            ][:3]
            if not queries:
                queries = [question]

            if explicit_doc_filter:
                target_docs = explicit_doc_filter
            else:
                planned_docs = data.get("target_docs")
                if isinstance(planned_docs, list):
                    valid = [d for d in planned_docs if d in available_docs]
                    target_docs = valid if valid else None
                else:
                    target_docs = None
            return queries, target_docs
        except Exception:
            return [question], explicit_doc_filter

    def _multi_query_retrieve(
        self,
        queries: list[str],
        doc_filter: list[str] | None,
        rider_filter: list[str] | None,
        candidate_k: int = 16,
        use_semantic: bool = True,
    ) -> tuple[list[RetrievedChunk], str]:
        merged_by_parent: dict[str, RetrievedChunk] = {}
        mode_label = "BM25 키워드 검색"

        per_query_k = max(candidate_k, 12)
        for q in queries:
            hits, mode = self.index.search(
                query=q,
                top_k=per_query_k,
                doc_filter=doc_filter,
                rider_filter=rider_filter,
                api_key=self.api_key,
                use_semantic=use_semantic,
                dedup_parent=True,
            )
            if "Hybrid" in mode:
                mode_label = mode
            elif mode_label == "BM25 키워드 검색":
                mode_label = mode

            for hit in hits:
                pid = hit.chunk.parent_id or hit.chunk.chunk_id
                if pid not in merged_by_parent or hit.score > merged_by_parent[pid].score:
                    merged_by_parent[pid] = hit
                else:
                    merged_by_parent[pid].score += hit.score * 0.15

        ranked = sorted(merged_by_parent.values(), key=lambda x: x.score, reverse=True)

        # Balance candidates across docs when comparing multiple policies without filter
        if not doc_filter and len(self.index.doc_names) >= 2 and len(ranked) > candidate_k:
            selected: list[RetrievedChunk] = []
            seen_pids: set[str] = set()
            top_pool = ranked[: candidate_k * 2]
            for dname in self.index.doc_names:
                doc_hits = [r for r in top_pool if r.chunk.doc_name == dname][:4]
                for h in doc_hits:
                    pid = h.chunk.parent_id or h.chunk.chunk_id
                    if pid not in seen_pids and len(selected) < candidate_k:
                        selected.append(h)
                        seen_pids.add(pid)
            for h in ranked:
                if len(selected) >= candidate_k:
                    break
                pid = h.chunk.parent_id or h.chunk.chunk_id
                if pid not in seen_pids:
                    selected.append(h)
                    seen_pids.add(pid)
            selected.sort(key=lambda x: x.score, reverse=True)
            return selected[:candidate_k], mode_label

        return ranked[:candidate_k], mode_label

    def _rerank_candidates(
        self,
        client: genai.Client,
        question: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Use Gemini to rerank top candidate clauses by exact relevance to the question."""
        if len(candidates) <= top_k:
            return candidates, False

        cand_lines: list[str] = []
        for idx, hit in enumerate(candidates):
            c = hit.chunk
            p_label = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
            snippet = re.sub(r"\s+", " ", hit.context_text)[:280]
            tbl_tag = " [표 포함]" if c.has_table else ""
            cand_lines.append(
                f"[{idx}] {c.doc_name} > {c.rider_name} > {c.article} ({p_label}){tbl_tag}\n"
                f"    {snippet}"
            )

        prompt = f"""사용자 질문에 가장 직접적이고 정확하게 답할 수 있는 약관 후보 상위 {top_k}개의 번호를 중요도 순으로 고르세요.

[사용자 질문]
{question}

[약관 후보 목록]
{chr(10).join(cand_lines)}

[선정 기준]
- 질문의 핵심 조건·수치·지급사유·자기부담금·면책조항이 직접 적힌 본문/표를 최우선으로 고르세요.
- 단순 목차나 요약보다 구체적 조항(`제N조`)과 보상표/별표를 우선하세요.
- 반드시 아래 JSON 형식으로만 응답하세요:
{{"selected_indices": [0, 3, 1]}}"""

        try:
            resp = client.models.generate_content(
                model=self.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads((resp.text or "").strip())
            indices = data.get("selected_indices", [])
            chosen: list[RetrievedChunk] = []
            seen: set[int] = set()
            for idx in indices:
                if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    chosen.append(candidates[idx])
                    if len(chosen) >= top_k:
                        break
            if chosen:
                # Pad remaining slots if Gemini returned fewer than top_k
                for i, cand in enumerate(candidates):
                    if len(chosen) >= top_k:
                        break
                    if i not in seen:
                        chosen.append(cand)
                return chosen, True
        except Exception:
            pass

        return candidates[:top_k], False

    def retrieve_only(
        self,
        question: str,
        doc_filter: list[str] | None = None,
        rider_filter: list[str] | None = None,
        top_k: int = 6,
        expand_refs: bool = True,
    ) -> AgentResponse:
        """Fallback mode when GEMINI_API_KEY is not yet configured."""
        hits, mode = self.index.search(
            query=question,
            top_k=top_k,
            doc_filter=doc_filter,
            rider_filter=rider_filter,
            api_key=None,
            use_semantic=False,
            dedup_parent=True,
        )
        ref_count = 0
        if expand_refs and hits:
            before = len(hits)
            hits = self.index.expand_references(hits, max_extra=2)
            ref_count = len(hits) - before

        if not hits:
            msg = "관련 약관 조항을 찾지 못했습니다. 다른 키워드로 검색해 보세요."
        else:
            lines = [
                "⚠️ **Gemini API 키가 설정되지 않아 약관 검색 미리보기 모드로 동작 중입니다.**",
                "좌측 사이드바에 `GEMINI_API_KEY`를 입력하면 AI 요약·비교 답변이 활성화됩니다.\n",
                f"질문과 가장 관련성 높은 약관 조항 **{len(hits)}건**을 찾았습니다:",
            ]
            for i, h in enumerate(hits, 1):
                c = h.chunk
                p_label = (
                    f"p.{c.page_start}"
                    if c.page_start == c.page_end
                    else f"p.{c.page_start}-{c.page_end}"
                )
                ref_prefix = "🔗[참조자동연결] " if h.is_reference else ""
                snippet = re.sub(r"\s+", " ", h.context_text)[:180]
                lines.append(
                    f"{i}. {ref_prefix}**[{c.doc_name} > {c.rider_name} > {c.article} | {p_label}]** — {snippet}..."
                )
            msg = "\n".join(lines)

        return AgentResponse(
            answer=msg,
            sources=hits,
            search_queries=[question],
            retrieval_mode=mode,
            model_used="검색 미리보기 (API 키 미설정)",
            target_docs=doc_filter or self.index.doc_names,
            reranked=False,
            expanded_ref_count=ref_count,
        )

    def answer(
        self,
        question: str,
        history: list[dict] | None = None,
        doc_filter: list[str] | None = None,
        rider_filter: list[str] | None = None,
        top_k: int = 8,
        use_semantic: bool = True,
        use_rerank: bool = True,
        expand_refs: bool = True,
    ) -> AgentResponse:
        """Run full Agentic RAG: query planning -> hybrid retrieval -> reranking -> cross-ref expansion -> grounded answer."""
        if not self.api_key:
            return self.retrieve_only(
                question=question,
                doc_filter=doc_filter,
                rider_filter=rider_filter,
                top_k=top_k,
                expand_refs=expand_refs,
            )

        client = genai.Client(api_key=self.api_key)
        available_docs = self.index.doc_names

        # 1) Agentic query planning
        queries, target_docs = self._plan_queries(
            client=client,
            question=question,
            history=history or [],
            available_docs=available_docs,
            explicit_doc_filter=doc_filter,
        )

        # 2) Multi-query hybrid retrieval (pull wider candidate pool for reranking)
        candidate_k = max(top_k * 2, 14) if use_rerank else top_k
        candidates, retrieval_mode = self._multi_query_retrieve(
            queries=queries,
            doc_filter=target_docs,
            rider_filter=rider_filter,
            candidate_k=candidate_k,
            use_semantic=use_semantic,
        )

        if not candidates:
            return AgentResponse(
                answer="검색된 약관 조항이 없습니다. 약관/특약 필터를 '전체'로 변경하거나 다른 키워드로 질문해 보세요.",
                sources=[],
                search_queries=queries,
                retrieval_mode=retrieval_mode,
                model_used=self.chat_model,
                target_docs=target_docs or available_docs,
            )

        # 3) Gemini LLM Reranking
        reranked = False
        if use_rerank and len(candidates) > top_k:
            sources, reranked = self._rerank_candidates(
                client=client,
                question=question,
                candidates=candidates,
                top_k=top_k,
            )
        else:
            sources = candidates[:top_k]

        # 4) Cross-Reference Auto-Expansion (별표 / 제N조)
        expanded_ref_count = 0
        if expand_refs:
            before_cnt = len(sources)
            sources = self.index.expand_references(sources, max_extra=2)
            expanded_ref_count = len(sources) - before_cnt

        # 5) Build grounded prompt using full Parent clause text
        context_blocks: list[str] = []
        for idx, hit in enumerate(sources, 1):
            c = hit.chunk
            p_label = (
                f"p.{c.page_start}"
                if c.page_start == c.page_end
                else f"p.{c.page_start}-{c.page_end}"
            )
            ref_note = f" [자동 연결 참조: {hit.referenced_by}]" if hit.is_reference else ""
            context_blocks.append(
                f"--- [출처 {idx}] {c.doc_name} > {c.rider_name} > {c.article} | {p_label}{ref_note} ---\n"
                f"{hit.context_text}"
            )
        context_str = "\n\n".join(context_blocks)

        recent_turns = (history or [])[-4:]
        history_str = "\n".join(
            f"{'사용자' if m['role'] == 'user' else '어시스턴트'}: {m['content'][:400]}"
            for m in recent_turns
        )

        user_prompt = f"""[참고 약관 발췌]
{context_str}

[이전 대화 요약]
{history_str or "(첫 질문)"}

[사용자 질문]
{question}

위 [참고 약관 발췌]를 근거로 정확하고 친절하게 답변해 주세요."""

        resp = client.models.generate_content(
            model=self.chat_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        answer_text = (resp.text or "").strip() or "답변을 생성하지 못했습니다."

        return AgentResponse(
            answer=answer_text,
            sources=sources,
            search_queries=queries,
            retrieval_mode=retrieval_mode,
            model_used=self.chat_model,
            target_docs=target_docs or available_docs,
            reranked=reranked,
            expanded_ref_count=expanded_ref_count,
        )
