from __future__ import annotations

import argparse
import sys

from src.config import POLICIES_DIR, get_gemini_api_key
from src.retriever import PolicyRAGIndex


def main() -> int:
    parser = argparse.ArgumentParser(
        description="교보생명 약관 PDF를 파싱하여 RAG 인덱스(BM25 + Gemini 벡터)를 구축합니다."
    )
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Gemini 벡터 임베딩 없이 PDF 파싱 및 BM25 키워드 인덱스만 생성합니다.",
    )
    parser.add_argument(
        "--embed-only",
        action="store_true",
        help="기존 청크에 대해 Gemini 벡터 임베딩만 추가로 생성합니다.",
    )
    args = parser.parse_args()

    index = PolicyRAGIndex()

    def _progress(msg: str, ratio: float) -> None:
        pct = int(ratio * 100)
        print(f"[{pct:3d}%] {msg}")

    if not args.embed_only:
        manifest = index.build_chunks_from_dir(POLICIES_DIR, progress_callback=_progress)
        print(
            f"\n[완료] 총 {len(manifest['documents'])}개 약관 / "
            f"{manifest['total_pages']}페이지 (표 {manifest.get('total_table_pages', 0)}p) / "
            f"{manifest.get('total_parents', 0)}개 조항(Parent) / {manifest['total_chunks']}개 검색청크(Child) 생성"
        )
        for d in manifest["documents"]:
            print(
                f"  - {d['doc_name']} ({d['total_pages']}p, 표 {d.get('table_pages', 0)}p, "
                f"특약/구분 {d.get('num_riders', 0)}개, Parent {d.get('num_parents', 0)}, Child {d['num_chunks']})"
            )
    else:
        if not index.load():
            print("기존 청크 인덱스가 없습니다. 먼저 --embed-only 없이 실행하세요.", file=sys.stderr)
            return 1

    if not args.bm25_only:
        api_key = get_gemini_api_key()
        if not api_key:
            print(
                "\n[안내] GEMINI_API_KEY가 설정되지 않아 BM25 인덱스만 구축되었습니다.\n"
                "       .env 파일에 GEMINI_API_KEY를 입력한 뒤 `uv run python -m src.ingest --embed-only`를\n"
                "       실행하면 Parent 868개 벡터 임베딩(Hybrid 검색)이 429 자동 대기와 함께 안전하게 생성됩니다."
            )
            return 0
        index.build_parent_embeddings(api_key=api_key, progress_callback=_progress)
        print("[완료] Parent 벡터 임베딩 인덱스(parent_embeddings.npz) 저장 완료!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
