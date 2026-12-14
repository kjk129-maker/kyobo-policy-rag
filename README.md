# 생명보험 약관 RAG 질의응답 에이전트

교보생명 상품공시실에서 다운로드한 약관 PDF를 조항(`제N조`)·별표 단위로 파싱·청킹하고, **Hybrid 검색(Gemini 벡터 임베딩 + 띄어쓰기 무관 한국어 BM25)**과 **Gemini API**를 결합해 출처 페이지·원문 하이라이트와 함께 답변하는 Streamlit 기반 질의응답 에이전트입니다.

## 포함된 대상 약관 (`data/policies/`)
1. **교보실손의료비보험(갱신형)Ⅲ 2107 4세대 (24.01.01)** — 425페이지
2. **무배당 교보암보험(갱신형)Ⅲ (18.04.01)** — 557페이지

## 프로젝트 구조
- `data/policies/` : 대상 생명보험 약관 PDF 저장 폴더
- `data/index/` : 파싱된 조항 청크(`chunks.json`), 매니페스트(`manifest.json`), Gemini 벡터(`embeddings.npz`)
- `src/pdf_parser.py` : `PyMuPDF` 기반 조항(`제N조`)·별표 인식 및 컨텍스트 헤더 청킹
- `src/retriever.py` : 한국어 n-gram BM25 + Gemini `gemini-embedding-001` RRF 하이브리드 검색기
- `src/agent.py` : 질문 재작성/보험용어 확장 → 멀티쿼리 검색 → 출처 인용 답변 생성 에이전트
- `src/ingest.py` : CLI 인덱싱 스크립트
- `app.py` : Streamlit 웹 채팅 UI (출처 조항/페이지 배지 & 키워드 하이라이트)

## 실행 방법

### 1. 환경 변수 설정
`.env.example`을 복사해 `.env` 파일을 만들고 `GEMINI_API_KEY`를 입력합니다. (또는 Streamlit 좌측 사이드바에 직접 입력할 수도 있습니다.)

```powershell
Copy-Item .env.example .env
```

### 2. (선택) CLI로 벡터 임베딩까지 미리 구축하기
BM25 인덱스는 이미 생성되어 있습니다. Gemini 벡터 임베딩까지 CLI로 미리 생성하려면:

```powershell
uv run python -m src.ingest
```

*(Streamlit UI 좌측 사이드바의 `✨ Gemini 벡터 임베딩 생성` 버튼으로도 원클릭 생성 가능합니다.)*

### 3. Streamlit 웹 채팅 UI 실행
```powershell
uv run streamlit run app.py
```
