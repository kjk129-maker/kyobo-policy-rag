from __future__ import annotations

import html
import re

import streamlit as st

from src.agent import AgentResponse, PolicyQAAgent
from src.config import DEFAULT_CHAT_MODEL, POLICIES_DIR, get_gemini_api_key
from src.retriever import PolicyRAGIndex, RetrievedChunk

st.set_page_config(
    page_title="교보생명 약관 RAG 질의응답 에이전트",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.source-card {
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
    background-color: #f8fafc;
}
.source-card-ref {
    border-left: 4px solid #0d9488;
    background-color: #f0fdfa;
}
.source-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
}
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.badge-doc { background: #dbeafe; color: #1e40af; }
.badge-rider { background: #e0e7ff; color: #3730a3; }
.badge-art { background: #dcfce7; color: #166534; }
.badge-page { background: #fef3c7; color: #92400e; }
.badge-table { background: #f3e8ff; color: #6b21a8; }
.badge-ref { background: #ccfbf1; color: #115e59; }
.source-excerpt {
    font-size: 0.87rem;
    line-height: 1.55;
    color: #1e293b;
    white-space: pre-wrap;
    max-height: 300px;
    overflow-y: auto;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 10px;
}
.source-excerpt mark {
    background-color: #fde68a;
    color: #0f172a;
    padding: 0 2px;
    border-radius: 3px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SAMPLE_QUESTIONS = [
    "4세대 실손의료비보험에서 비급여 도수치료·체외충격파·증식치료의 자기부담금 비율과 연간 보상 한도는 어떻게 되나요?",
    "무배당 교보암보험(갱신형)Ⅲ에서 제자리암, 경계성종양, 기타피부암, 갑상선암의 정의와 보험금 지급 조건을 알려주세요.",
    "교보암보험(갱신형)Ⅲ의 암보장개시일(면책기간 90일)과 계약 후 감액 규정은 어떻게 되나요?",
    "4세대 실손의료비보험과 교보암보험의 보험금을 지급하지 않는 사유(면책사유)를 비교해 주세요.",
]


@st.cache_data(ttl=300, show_spinner=False)
def list_available_chat_models(api_key: str) -> list[str]:
    defaults = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"]
    if not api_key:
        return defaults
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        found: list[str] = []
        skip_keywords = ("embed", "imagen", "veo", "tts", "audio", "robotics", "computer-use", "aqa")
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short = raw_name.removeprefix("models/")
            if not short.startswith("gemini-"):
                continue
            if any(sk in short.lower() for sk in skip_keywords):
                continue
            actions = [str(a).lower() for a in (getattr(m, "supported_actions", None) or [])]
            if actions and not any("generatecontent" in a for a in actions):
                continue
            found.append(short)
        if not found:
            return defaults
        ordered: list[str] = []
        for pref in defaults:
            if pref in found and pref not in ordered:
                ordered.append(pref)
        for name in sorted(found, reverse=True):
            if name not in ordered:
                ordered.append(name)
        return ordered
    except Exception:
        return defaults


@st.cache_resource(show_spinner="약관 RAG 정밀 인덱스를 준비하는 중 (표/목차/상호참조 파싱)...")
def load_rag_index() -> PolicyRAGIndex:
    idx = PolicyRAGIndex()
    loaded = idx.load()
    needs_upgrade = loaded and idx.manifest.get("schema_version", 1) < 2
    if (not loaded or needs_upgrade) and POLICIES_DIR.exists() and list(POLICIES_DIR.glob("*.pdf")):
        idx.build_chunks_from_dir(POLICIES_DIR)
    return idx


def get_server_api_key() -> str:
    """Read GEMINI_API_KEY from Streamlit Cloud secrets or local .env/environment."""
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return get_gemini_api_key()


def highlight_excerpt(text: str, queries: list[str]) -> str:
    escaped = html.escape(text)
    keywords: set[str] = set()
    for q in queries:
        for tok in re.findall(r"[가-힣A-Za-z0-9]{2,}", q):
            if tok not in {"어떻게", "알려주세요", "비교해", "주세요", "무엇인가요", "되나요", "있나요"}:
                keywords.add(tok)
    if not keywords:
        return escaped
    sorted_kws = sorted(keywords, key=len, reverse=True)[:15]
    pattern = re.compile("(" + "|".join(re.escape(k) for k in sorted_kws) + ")", re.IGNORECASE)
    return pattern.sub(r"<mark>\1</mark>", escaped)


def render_sources(sources: list[RetrievedChunk], queries: list[str]) -> None:
    if not sources:
        return
    with st.expander(f"📑 근거 약관 원문 및 페이지 출처 ({len(sources)}건)", expanded=False):
        for i, hit in enumerate(sources, 1):
            c = hit.chunk
            page_str = (
                f"p.{c.page_start}"
                if c.page_start == c.page_end
                else f"p.{c.page_start}-{c.page_end}"
            )
            rank_bits = []
            if hit.vector_rank is not None:
                rank_bits.append(f"벡터 #{hit.vector_rank}")
            if hit.bm25_rank is not None:
                rank_bits.append(f"키워드 #{hit.bm25_rank}")
            rank_info = " · ".join(rank_bits)

            table_badge = '<span class="badge badge-table">📊 표 포함</span>' if c.has_table else ""
            ref_badge = (
                f'<span class="badge badge-ref">🔗 참조 자동연결 ({html.escape(hit.referenced_by)})</span>'
                if hit.is_reference
                else ""
            )
            card_cls = "source-card source-card-ref" if hit.is_reference else "source-card"

            highlighted = highlight_excerpt(hit.context_text, queries)
            card_html = f"""
            <div class="{card_cls}">
                <div class="source-badges">
                    <span class="badge badge-doc">#{i} {html.escape(c.doc_name)}</span>
                    <span class="badge badge-rider">{html.escape(c.rider_name)}</span>
                    <span class="badge badge-art">{html.escape(c.article)}</span>
                    <span class="badge badge-page">{page_str}</span>
                    {table_badge}
                    {ref_badge}
                    <span style="font-size:0.75rem;color:#64748b;align-self:center;">{html.escape(rank_info)}</span>
                </div>
                <div class="source-excerpt">{highlighted}</div>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    index = load_rag_index()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # --- Sidebar ---
    with st.sidebar:
        st.title("⚙️ 약관 RAG 설정")

        server_key = get_server_api_key()
        if server_key and server_key.isascii():
            st.success("🔒 서버 API 키가 연결되어 있습니다.")
            effective_key = server_key
        else:
            api_key_input = st.text_input(
                "Gemini API Key",
                value="",
                type="password",
                placeholder="AIza... (직접 입력)",
                help="Google AI Studio에서 복사한 영문/숫자 API 키(AIza로 시작)를 입력하세요.",
            )
            effective_key = api_key_input.strip()
            if effective_key and not effective_key.isascii():
                st.error(
                    "API 키에 한글이나 특수문자가 포함되어 있습니다. "
                    "Google AI Studio에서 키 이름(한글)이 아닌 **`AIza...`로 시작하는 영문 API 키 값**을 복사해 붙여넣어 주세요."
                )
                effective_key = ""

        model_options = list_available_chat_models(effective_key)
        default_idx = (
            model_options.index(DEFAULT_CHAT_MODEL)
            if DEFAULT_CHAT_MODEL in model_options
            else 0
        )
        chat_model = st.selectbox(
            "답변 생성 모델",
            options=model_options,
            index=default_idx,
            help="입력하신 API 키에서 사용 가능한 Gemini 모델을 자동으로 불러옵니다.",
        )
        top_k = st.slider("참고 약관 조항 수 (Top-K)", min_value=4, max_value=12, value=8)

        use_rerank = st.checkbox(
            "Gemini Reranking 사용 (정밀 재정렬)",
            value=True,
            help="1차 검색 후보를 Gemini가 질문 적합도 순으로 다시 정렬해 정확도를 높입니다.",
        )
        expand_refs = st.checkbox(
            "별표·조항 상호참조 자동 확장",
            value=True,
            help="본문에서 인용한 '별표 N'이나 관련 '제N조'를 자동으로 함께 불러옵니다.",
        )

        st.divider()
        st.subheader("📚 인덱싱된 약관 (v2 정밀 파싱)")
        if index.is_loaded:
            docs_meta = index.manifest.get("documents", [])
            for d in docs_meta:
                st.markdown(
                    f"- **{d['doc_name']}**  \n"
                    f"  `{d['total_pages']}p` · `표 {d.get('table_pages', 0)}p` · "
                    f"`특약/구분 {d.get('num_riders', 0)}개` · `Parent {d.get('num_parents', 0)}` / `Child {d['num_chunks']}`"
                )
            st.caption(
                f"BM25 + Parent-Child + 상호참조: ✅ 활성  \n"
                f"Gemini 벡터 인덱스: {'✅ 활성 (Hybrid)' if index.has_embeddings else '⬜ 미생성 (BM25 모드)'}"
            )

            selected_docs = st.multiselect(
                "검색 대상 약관 필터 (비워두면 전체 검색)",
                options=index.doc_names,
                default=[],
            )
            avail_riders = index.rider_names(selected_docs if selected_docs else None)
            selected_riders = st.multiselect(
                "주계약 / 특약 필터 (선택)",
                options=avail_riders,
                default=[],
                help="특정 특약이나 주계약만 좁혀서 질문할 때 사용하세요.",
            )
        else:
            st.warning("아직 약관 인덱스가 구축되지 않았습니다.")
            selected_docs = []
            selected_riders = []

        if index.is_loaded and not index.has_embeddings:
            if st.button(
                "✨ Gemini 벡터 임베딩 생성 (Hybrid 활성화)",
                use_container_width=True,
                disabled=not bool(effective_key),
                help="API 키 연결 후 클릭하면 의미 기반 하이브리드 검색이 활성화됩니다.",
            ):
                prog = st.progress(0.0, text="임베딩 준비 중...")
                try:
                    def _emb_cb(msg: str, ratio: float) -> None:
                        prog.progress(min(max(ratio, 0.0), 1.0), text=msg)

                    index.build_embeddings(api_key=effective_key, progress_callback=_emb_cb)
                    st.cache_resource.clear()
                    st.success("Gemini 벡터 인덱스 생성 완료! 하이브리드 검색이 활성화되었습니다.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"임베딩 생성 중 오류: {exc}")

        st.divider()
        st.subheader("➕ 약관 PDF 추가 / 재구축")
        uploaded_files = st.file_uploader(
            "새 약관 PDF 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("업로드 PDF 반영 및 재인덱싱", use_container_width=True):
            POLICIES_DIR.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                dest = POLICIES_DIR / uf.name
                dest.write_bytes(uf.getvalue())
            prog = st.progress(0.0, text="PDF 정밀 파싱 시작...")
            index.build_chunks_from_dir(
                POLICIES_DIR,
                progress_callback=lambda msg, r: prog.progress(min(max(r, 0.0), 1.0), text=msg),
            )
            st.cache_resource.clear()
            st.success("새 약관 반영 및 정밀 청킹 완료!")
            st.rerun()

        if st.button("🔄 전체 PDF 정밀 재파싱 (표/목차/Parent-Child)", use_container_width=True):
            prog = st.progress(0.0, text="PDF 정밀 재파싱 시작...")
            index.build_chunks_from_dir(
                POLICIES_DIR,
                progress_callback=lambda msg, r: prog.progress(min(max(r, 0.0), 1.0), text=msg),
            )
            st.cache_resource.clear()
            st.success("약관 정밀 재파싱 완료!")
            st.rerun()

        if st.button("🗑️ 대화 내용 초기화", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # --- Main Area ---
    st.title("📘 생명보험 약관 RAG 질의응답 에이전트")
    st.caption(
        "교보생명 약관 PDF 원문을 **표(Markdown)·목차 계층(주계약/특약)·Parent-Child 조항·별표 상호참조·Gemini Reranking**으로 정밀 RAG 처리하여 "
        "출처 페이지와 원문 하이라이트를 함께 제공합니다."
    )

    if not effective_key:
        st.info(
            "💡 현재 `GEMINI_API_KEY`가 입력되지 않아 **약관 조항 검색 미리보기 모드**로 동작합니다. "
            "좌측 사이드바에 Gemini API 키를 입력하면 AI 요약·비교·Reranking 답변을 바로 사용할 수 있습니다."
        )

    if not st.session_state.messages:
        st.markdown("#### 💬 자주 묻는 약관 질문으로 바로 시작해 보세요")
        cols = st.columns(2)
        for idx_q, q_text in enumerate(SAMPLE_QUESTIONS):
            with cols[idx_q % 2]:
                if st.button(q_text, key=f"sample_{idx_q}", use_container_width=True):
                    st.session_state.pending_prompt = q_text
                    st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                meta = msg.get("meta")
                if meta:
                    with st.expander("🔎 에이전트 검색 전략", expanded=False):
                        st.markdown(
                            f"- **검색 방식**: {meta.get('retrieval_mode', '-')}\n"
                            f"- **Gemini Reranking**: {'✅ 적용' if meta.get('reranked') else '미적용'}\n"
                            f"- **상호참조 자동 연결**: {meta.get('expanded_ref_count', 0)}건\n"
                            f"- **사용 모델**: `{meta.get('model_used', '-')}`\n"
                            f"- **확장 검색 쿼리**: {', '.join(f'`{q}`' for q in meta.get('search_queries', []))}"
                        )
                sources = msg.get("sources") or []
                if sources:
                    render_sources(sources, meta.get("search_queries", []) if meta else [])

    user_input = st.chat_input("약관에 대해 궁금한 점을 질문하세요 (예: 4세대 실손 도수치료 자기부담금은?)")
    if st.session_state.pending_prompt:
        user_input = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_input:
        if not index.is_loaded:
            st.error("인덱싱된 약관이 없습니다. 좌측 사이드바에서 '전체 PDF 정밀 재파싱'을 먼저 실행해 주세요.")
            return

        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("관련 약관 조항을 정밀 검색·재정렬하고 답변을 작성 중입니다..."):
                agent = PolicyQAAgent(
                    index=index,
                    api_key=effective_key,
                    chat_model=chat_model,
                )
                history_payload = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                try:
                    response: AgentResponse = agent.answer(
                        question=user_input,
                        history=history_payload,
                        doc_filter=selected_docs if selected_docs else None,
                        rider_filter=selected_riders if selected_riders else None,
                        top_k=top_k,
                        use_semantic=index.has_embeddings,
                        use_rerank=use_rerank,
                        expand_refs=expand_refs,
                    )
                except Exception as exc:
                    st.error(f"답변 생성 중 오류가 발생했습니다: {exc}")
                    return

            st.markdown(response.answer)
            meta = {
                "retrieval_mode": response.retrieval_mode,
                "model_used": response.model_used,
                "search_queries": response.search_queries,
                "reranked": response.reranked,
                "expanded_ref_count": response.expanded_ref_count,
            }
            with st.expander("🔎 에이전트 검색 전략", expanded=False):
                st.markdown(
                    f"- **검색 방식**: {meta['retrieval_mode']}\n"
                    f"- **Gemini Reranking**: {'✅ 적용' if meta['reranked'] else '미적용'}\n"
                    f"- **상호참조 자동 연결**: {meta['expanded_ref_count']}건\n"
                    f"- **사용 모델**: `{meta['model_used']}`\n"
                    f"- **확장 검색 쿼리**: {', '.join(f'`{q}`' for q in meta['search_queries'])}"
                )
            render_sources(response.sources, response.search_queries)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.answer,
                "sources": response.sources,
                "meta": meta,
            }
        )


if __name__ == "__main__":
    main()
