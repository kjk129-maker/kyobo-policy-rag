from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from src.config import get_chat_model, get_gemini_api_key
from src.retriever import PolicyRAGIndex, RetrievedChunk

SYSTEM_INSTRUCTION = """당신은 생명보험사 약관 전문 AI 상담사입니다.
제공된 [참고 약관 발췌]만을 근거로 답변하되, **사용자가 약관 원문을 다시 읽지 않아도 3초 안에 답을 알 수 있도록 '결론 선제시(두괄식)' 방식**으로 답변하세요.

[필수 내부 검산 단계 — 사용자에게 숨김 처리됨]
답변을 시작하기 전, 반드시 `<scratchpad>...</scratchpad>` 태그 안에 아래 항목을 먼저 짧게 정리·검산하세요(이 태그는 화면에 표시되지 않습니다):
- 적용 약관/담보 구분 (주계약 vs 특약, 입원 vs 통원, 급여 vs 비급여, 의원 vs 종합병원)
- 금액 계산 질문이라면 반드시 아래 공식으로 정확히 검산:
  1) 공제금액(자기부담금) = max(정액 공제금액, 본인부담금 × 자기부담비율)
  2) 최종 지급 보험금 = 본인부담금 − 공제금액 (0원 미만이면 0원)
  ※ 주의: '공제금액(내가 부담하는 돈)'과 '지급 보험금(보험사가 주는 돈)'을 절대 혼동하지 말고, `본인부담금 - 공제금액` 결과를 그대로 최종 지급액으로 확정하세요.

[필수 답변 형식 — `<scratchpad>` 닫는 태그 바로 다음부터 반드시 아래 4개 제목과 순서를 정확히 지키세요]

### 💡 결론
- 질문에 대한 **직접적인 결론(가능/불가능/조건부 가능, 정확한 지급금액·비율·한도·기간 등)**을 맨 첫 문장에 바로 제시하세요.
- 절대로 "약관 제N조에 따르면..."이나 조항 원문 나열로 시작하지 마세요.
- 금액 계산 질문(자기부담금·공제·감액 등)이면 `<scratchpad>`에서 검산한 결과 그대로 **🧮 계산 예시 1~2줄**을 바로 덧붙이세요.
- 항목이 여러 개(예: 제자리암·경계성종양·갑상선암 등)라면 핵심 결론을 **한눈에 보는 요약 표 또는 짧은 불릿**으로 바로 정리하세요.

### 📄 근거 약관
- 적용되는 **대상 약관명과 주계약/특약 구분**을 명시하고, 결론을 뒷받침하는 핵심 적용 기준(지급 요건, 공제 기준, 연간 한도, 예외·주의사항)을 실무적으로 이해하기 쉽게 간결히 정리하세요.
- 비교 질문이면 마크다운 표로 항목별 차이를 명확히 비교하세요.

### 📌 필수 근거 조항
- 결론과 핵심 수치를 **직접 결정하는 핵심 본문 조항**(지급사유, 보상내용, 정의 및 진단확정, 공제·한도 기준 등)을 빠짐없이 나열하세요:
  - `[상품명 > 주계약/특약명 > 조항 | p.쪽수]`: 해당 조항의 핵심 규정 1줄 요약

### 📎 보조 근거 조항
- 결론과 함께 반드시 참고해야 할 **세부규정, 단서·감액 규정, 면책(지급/보상하지 않는 사유), 별표(지급기준표·질병분류표), 연관 특약 조항**을 나열하세요:
  - `[상품명 > 주계약/특약명 > 조항 | p.쪽수]`: 해당 조항의 보조·예외·세부 내용 1줄 요약
- 발췌된 자료에 보조 근거 조항이 별도로 없다면 "제공된 약관 발췌 기준 추가 보조 조항 없음"으로 간결히 표기하세요.

[정확성 원칙]
1. 제공된 [참고 약관 발췌]에 없는 수치·조건·특약 내용은 절대 추측하지 마세요. 발췌에 근거가 부족하면 "제공된 약관 발췌에서는 해당 내용이 확인되지 않습니다"라고 핵심 답변에 솔직히 밝히고, 확인이 필요한 조항/특약을 안내하세요.
2. 같은 조항 번호라도 주계약과 특별약관(특약)의 내용이 다르므로, 어느 기준(주계약 vs 특정 특약)인지 명확히 구분하세요.
3. 답변 마지막 줄에 아래 안내 문구를 덧붙이세요:
   "※ 실제 보험금 지급 여부는 가입하신 주계약·특약 구성 및 개별 진단·청구 서류에 따라 달라질 수 있습니다."
"""


def _parse_json_safe(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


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
    """Agentic RAG Q&A engine with Domain Synonyms, Parent-Child Retrieval, Gemini Reranking, and Cross-Reference Expansion."""

    def __init__(
        self,
        index: PolicyRAGIndex,
        api_key: str | None = None,
        chat_model: str | None = None,
    ) -> None:
        self.index = index
        self.api_key = get_gemini_api_key(api_key)
        self.chat_model = get_chat_model(chat_model)
        self._active_model: str = self.chat_model
        self._active_model_label: str = self.chat_model

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        msg = str(exc).upper()
        return any(
            code in msg
            for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "OVERLOADED", "DEADLINE_EXCEEDED")
        )

    @staticmethod
    def _is_not_found_error(exc: Exception) -> bool:
        msg = str(exc).upper()
        return "404" in msg or "NOT_FOUND" in msg

    def _fallback_models(self, client: genai.Client, exclude: str) -> list[str]:
        """Discover actually available generateContent Gemini models from the user's API key."""
        available: list[str] = []
        skip = ("embed", "imagen", "veo", "tts", "audio", "robotics", "computer-use", "aqa", "preview")
        try:
            for m in client.models.list():
                short = (getattr(m, "name", "") or "").removeprefix("models/")
                if not short.startswith("gemini-") or short == exclude:
                    continue
                if any(sk in short.lower() for sk in skip):
                    continue
                actions = [str(a).lower() for a in (getattr(m, "supported_actions", None) or [])]
                if actions and not any("generatecontent" in a for a in actions):
                    continue
                available.append(short)
        except Exception:
            pass

        preferred_order = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-pro", "gemini-2.5-flash"]
        ordered = [m for m in preferred_order if m in available]
        for m in sorted(available, reverse=True):
            if m not in ordered:
                ordered.append(m)
        if not ordered and exclude != "gemini-3.5-flash-lite":
            ordered = ["gemini-3.5-flash-lite"]
        return ordered[:4]

    def _generate_with_retry(
        self,
        client: genai.Client,
        contents: str,
        config: types.GenerateContentConfig,
        max_primary_attempts: int = 2,
    ) -> tuple[object, str]:
        """Call generate_content with retry + live model fallback, caching the working model across sub-steps."""
        primary_model = self._active_model
        primary_exc: Exception | None = None

        for attempt in range(max_primary_attempts):
            try:
                resp = client.models.generate_content(
                    model=primary_model,
                    contents=contents,
                    config=config,
                )
                return resp, self._active_model_label
            except Exception as exc:
                primary_exc = exc
                if self._is_not_found_error(exc):
                    break
                if not self._is_transient_error(exc):
                    raise
                if attempt + 1 < max_primary_attempts:
                    time.sleep(1.2 * (attempt + 1))

        # Primary model unavailable or overloaded -> switch to first working live model and cache it
        for fb_model in self._fallback_models(client, exclude=primary_model):
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=fb_model,
                        contents=contents,
                        config=config,
                    )
                    self._active_model = fb_model
                    self._active_model_label = f"{fb_model} (자동 전환)"
                    return resp, self._active_model_label
                except Exception as exc:
                    if self._is_transient_error(exc) and attempt == 0:
                        time.sleep(1.2)
                        continue
                    break

        if primary_exc is not None and self._is_transient_error(primary_exc):
            raise RuntimeError(
                "현재 Google Gemini 무료 서버에 일시적으로 요청이 몰려 응답이 지연되고 있습니다. "
                "10~20초 뒤에 다시 질문해 주세요."
            ) from primary_exc
        raise primary_exc if primary_exc is not None else RuntimeError("Gemini 응답 생성에 실패했습니다.")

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
            resp, _ = self._generate_with_retry(
                client=client,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
                max_primary_attempts=1,
            )
            data = _parse_json_safe(resp.text or "")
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
        """Use Gemini (via _generate_with_retry) to rerank top candidate clauses by exact relevance."""
        if len(candidates) <= top_k:
            return candidates, False

        cand_lines: list[str] = []
        for idx, hit in enumerate(candidates):
            c = hit.chunk
            p_label = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
            snippet = re.sub(r"\s+", " ", hit.context_text)[:300]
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
- 질문의 핵심 조건·수치·지급사유·자기부담금·면책조항이 직접 적힌 본문(`제N조`)과 보상표/별표를 최우선으로 고르세요.
- 사용자가 특정 특약을 지정하지 않았다면 주계약(보통약관)과 질문에 직결되는 핵심 특약을 우선하세요.
- 단순 목차나 개요 안내는 뒤로 미루세요.
- 반드시 아래 JSON 형식으로만 응답하세요:
{{"selected_indices": [0, 3, 1]}}"""

        try:
            resp, _ = self._generate_with_retry(
                client=client,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
                max_primary_attempts=1,
            )
            data = _parse_json_safe(resp.text or "")
            indices = data.get("selected_indices", [])
            chosen: list[RetrievedChunk] = []
            seen: set[int] = set()
            for raw_idx in indices:
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    chosen.append(candidates[idx])
                    if len(chosen) >= top_k:
                        break
            if chosen:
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
        top_k: int = 10,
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

        # 1) Agentic query planning (with auto-fallback model resolution)
        queries, target_docs = self._plan_queries(
            client=client,
            question=question,
            history=history or [],
            available_docs=available_docs,
            explicit_doc_filter=doc_filter,
        )

        # 2) Multi-query domain-enriched hybrid retrieval
        candidate_k = max(top_k * 2, 16) if use_rerank else top_k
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
                model_used=self._active_model_label,
                target_docs=target_docs or available_docs,
            )

        # 3) Gemini LLM Reranking (uses cached working model)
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

        # 4) Cross-Reference & Companion Clause Auto-Expansion (별표 / 제N조 / 세부규정·면책·한도)
        expanded_ref_count = 0
        if expand_refs:
            before_cnt = len(sources)
            sources = self.index.expand_references(sources, max_extra=4)
            expanded_ref_count = len(sources) - before_cnt

        # 5) Build grounded prompt using structured benefit table rows + full Parent clause text
        structured_rows = self.index.search_benefit_tables(
            query=question,
            doc_filter=target_docs,
            rider_filter=rider_filter,
            top_k=4,
        )
        structured_section = ""
        if structured_rows:
            s_lines = []
            for s_idx, row in enumerate(structured_rows, 1):
                tiers_txt = (
                    " / ".join(f"{t['period']}: {t['amount']}" for t in row.get("payout_tiers", []))
                    if row.get("payout_tiers")
                    else row.get("payout_raw", "")
                )
                basis = f" (기준: {row['basis_amount']})" if row.get("basis_amount") else ""
                s_lines.append(
                    f"- [표 {s_idx}] {row['product_name']} > {row['rider_name']} > {row['appendix_or_article']} | p.{row['page_num']}{basis}\n"
                    f"  항목: {row['benefit_name']} | 지급/공제: {tiers_txt}"
                )
            structured_section = "[구조화 지급/공제표]\n" + "\n".join(s_lines) + "\n\n"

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

        user_prompt = f"""{structured_section}[참고 약관 발췌]
{context_str}

[이전 대화 요약]
{history_str or "(첫 질문)"}

[사용자 질문]
{question}

위 [참고 약관 발췌]를 근거로 답변하되, 반드시 `### 💡 결론` → `### 📄 근거 약관` → `### 📌 필수 근거 조항` → `### 📎 보조 근거 조항` 4단계 형식을 정확히 지켜 작성해 주세요."""

        resp, used_model = self._generate_with_retry(
            client=client,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
            ),
            max_primary_attempts=3,
        )
        raw_answer = (resp.text or "").strip()
        # Strip hidden <scratchpad>...</scratchpad> reasoning block before showing answer-first output
        answer_text = re.sub(r"<scratchpad>[\s\S]*?</scratchpad>\s*", "", raw_answer, flags=re.IGNORECASE).strip()
        if not answer_text:
            answer_text = raw_answer or "답변을 생성하지 못했습니다."

        return AgentResponse(
            answer=answer_text,
            sources=sources,
            search_queries=queries,
            retrieval_mode=retrieval_mode,
            model_used=used_model,
            target_docs=target_docs or available_docs,
            reranked=reranked,
            expanded_ref_count=expanded_ref_count,
        )
