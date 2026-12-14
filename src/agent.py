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
1. 근거 기반: 제공된 약관 조항에 명시된 내용만 사실로 안내하고, 약관에 없는 수치·조건·특약 내용은 절대 추측하거나 지어내지 마세요.
2. 정확한 출처 인용: 핵심 수치, 지급사유, 면책사유, 자기부담금 등을 설명할 때마다 반드시 `[상품명 | 조항 | p.쪽수]` 형식으로 출처를 함께 표기하세요.
3. 구조화된 설명:
   - 먼저 핵심 결론을 1~2문장으로 요약하세요.
   - 이어서 지급 조건, 보상 한도·자기부담금, 면책/지급제한 사유, 주계약과 특별약관(특약)의 구분 등을 글머리 기호나 표로 정리하세요.
4. 비교 질문 대응: 두 약관을 비교하는 질문이면 마크다운 표를 활용해 항목별로 명확히 비교하세요.
5. 근거 부족 시 안내: 제공된 발췌 내용만으로 단정하기 어려운 경우, 어떤 조항이나 특약을 추가로 확인해야 하는지 솔직하게 안내하세요.
6. 답변 마지막 줄에 "※ 실제 보험금 지급 여부는 가입하신 주계약·특약 구성 및 개별 진단·청구 서류에 따라 달라질 수 있습니다." 안내 문구를 덧붙이세요.
"""


@dataclass
class AgentResponse:
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    retrieval_mode: str = ""
    model_used: str = ""
    target_docs: list[str] = field(default_factory=list)


class PolicyQAAgent:
    """Agentic RAG Q&A engine over Kyobo Life insurance policy documents."""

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
        """Use Gemini to rewrite follow-up questions and expand Korean insurance terms."""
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
        top_k: int = 8,
        use_semantic: bool = True,
    ) -> tuple[list[RetrievedChunk], str]:
        merged: dict[str, RetrievedChunk] = {}
        mode_label = "BM25 키워드 검색"

        per_query_k = max(top_k, 8)
        for q in queries:
            hits, mode = self.index.search(
                query=q,
                top_k=per_query_k,
                doc_filter=doc_filter,
                api_key=self.api_key,
                use_semantic=use_semantic,
            )
            if "Hybrid" in mode:
                mode_label = mode
            elif mode_label == "BM25 키워드 검색":
                mode_label = mode

            for hit in hits:
                cid = hit.chunk.chunk_id
                if cid not in merged or hit.score > merged[cid].score:
                    merged[cid] = hit
                else:
                    # Small boost when multiple expanded queries agree on the same clause
                    merged[cid].score += hit.score * 0.15

        ranked = sorted(merged.values(), key=lambda x: x.score, reverse=True)

        # When querying across multiple docs without filter, ensure top results aren't monopolized if both docs have strong matches
        if not doc_filter and len(self.index.doc_names) >= 2 and len(ranked) > top_k:
            selected: list[RetrievedChunk] = []
            seen_ids: set[str] = set()
            # Reserve at least 2 slots per doc if available in top 2*top_k
            top_pool = ranked[: top_k * 2]
            for dname in self.index.doc_names:
                doc_hits = [r for r in top_pool if r.chunk.doc_name == dname][:2]
                for h in doc_hits:
                    if h.chunk.chunk_id not in seen_ids and len(selected) < top_k:
                        selected.append(h)
                        seen_ids.add(h.chunk.chunk_id)
            for h in ranked:
                if len(selected) >= top_k:
                    break
                if h.chunk.chunk_id not in seen_ids:
                    selected.append(h)
                    seen_ids.add(h.chunk.chunk_id)
            selected.sort(key=lambda x: x.score, reverse=True)
            return selected[:top_k], mode_label

        return ranked[:top_k], mode_label

    def retrieve_only(
        self,
        question: str,
        doc_filter: list[str] | None = None,
        top_k: int = 6,
    ) -> AgentResponse:
        """Fallback mode when GEMINI_API_KEY is not yet configured."""
        hits, mode = self.index.search(
            query=question,
            top_k=top_k,
            doc_filter=doc_filter,
            api_key=None,
            use_semantic=False,
        )
        if not hits:
            msg = "관련 약관 조항을 찾지 못했습니다. 다른 키워드로 검색해 보세요."
        else:
            lines = [
                "⚠️ **Gemini API 키가 설정되지 않아 약관 검색 미리보기 모드로 동작 중입니다.**",
                "좌측 사이드바에 `GEMINI_API_KEY`를 입력하면 AI 요약·비교 답변이 활성화됩니다.\n",
                f"질문과 가장 관련성 높은 약관 조항 **{len(hits)}건**을 찾았습니다:",
            ]
            for i, h in enumerate(hits, 1):
                p_label = (
                    f"p.{h.chunk.page_start}"
                    if h.chunk.page_start == h.chunk.page_end
                    else f"p.{h.chunk.page_start}-{h.chunk.page_end}"
                )
                snippet = re.sub(r"\s+", " ", h.chunk.raw_text)[:180]
                lines.append(
                    f"{i}. **[{h.chunk.doc_name} | {h.chunk.article} | {p_label}]** — {snippet}..."
                )
            msg = "\n".join(lines)

        return AgentResponse(
            answer=msg,
            sources=hits,
            search_queries=[question],
            retrieval_mode=mode,
            model_used="검색 미리보기 (API 키 미설정)",
            target_docs=doc_filter or self.index.doc_names,
        )

    def answer(
        self,
        question: str,
        history: list[dict] | None = None,
        doc_filter: list[str] | None = None,
        top_k: int = 8,
        use_semantic: bool = True,
    ) -> AgentResponse:
        """Run full Agentic RAG: query planning -> hybrid retrieval -> grounded Gemini answer."""
        if not self.api_key:
            return self.retrieve_only(question=question, doc_filter=doc_filter, top_k=top_k)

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

        # 2) Multi-query hybrid retrieval
        sources, retrieval_mode = self._multi_query_retrieve(
            queries=queries,
            doc_filter=target_docs,
            top_k=top_k,
            use_semantic=use_semantic,
        )

        if not sources:
            return AgentResponse(
                answer="검색된 약관 조항이 없습니다. 약관 필터를 '전체'로 변경하거나 다른 키워드로 질문해 보세요.",
                sources=[],
                search_queries=queries,
                retrieval_mode=retrieval_mode,
                model_used=self.chat_model,
                target_docs=target_docs or available_docs,
            )

        # 3) Build grounded prompt with numbered citations
        context_blocks: list[str] = []
        for idx, hit in enumerate(sources, 1):
            c = hit.chunk
            p_label = (
                f"p.{c.page_start}"
                if c.page_start == c.page_end
                else f"p.{c.page_start}-{c.page_end}"
            )
            context_blocks.append(
                f"--- [출처 {idx}] {c.doc_name} | {c.section_type} | {c.article} | {p_label} ---\n"
                f"{c.raw_text}"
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
        )
