"""
RAG 벡터 저장소 및 웹 검색 도구 모듈 (tools.py)

- GoogleGenerativeAIEmbeddings(model="models/text-embedding-004") + Chroma 영구 저장소
- Tavily 기반 웹 검색(`web_search`), 웹 페이지 크롤링(`load_web_page`),
  JSON -> Document 변환, 청크 분할(`split_documents`), Chroma 적재(`documents_to_chroma`,
  `add_web_pages_json_to_chroma`), 벡터 유사도 검색(`retrieve`) 제공
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tavily import TavilyClient

logger = logging.getLogger(__name__)

# 현재 모듈 디렉토리 기준으로 경로 및 .env 로드
CURRENT_PATH = Path(__file__).resolve().parent
load_dotenv(CURRENT_PATH / ".env")
load_dotenv()

# Cloud Run 등에서 GEMINI_API_KEY만 제공된 경우 GOOGLE_API_KEY로 호환 매핑
if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
CHROMA_PERSIST_DIR = CURRENT_PATH / "data" / "chroma_store"
CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_COLLECTION_NAME = "book_writer_rag"

# 전역 임베딩 및 Chroma 인스턴스 초기화
embeddings: Optional[GoogleGenerativeAIEmbeddings] = None
vectorstore: Optional[Chroma] = None


def validate_api_keys(require_tavily: bool = False) -> dict[str, bool]:
    """GOOGLE_API_KEY 및 TAVILY_API_KEY 환경변수 설정 상태를 검증합니다."""
    google_ok = bool(os.getenv("GOOGLE_API_KEY"))
    tavily_ok = bool(os.getenv("TAVILY_API_KEY"))
    if not google_ok:
        raise EnvironmentError(
            "GOOGLE_API_KEY 환경변수가 설정되지 않았습니다. "
            ".env 파일 또는 Cloud Run 환경변수에 GOOGLE_API_KEY를 등록해 주세요."
        )
    if require_tavily and not tavily_ok:
        raise EnvironmentError(
            "TAVILY_API_KEY 환경변수가 설정되지 않았습니다. "
            ".env 파일 또는 Cloud Run 환경변수에 TAVILY_API_KEY를 등록해 주세요."
        )
    return {"GOOGLE_API_KEY": google_ok, "TAVILY_API_KEY": tavily_ok}


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """전역 GoogleGenerativeAIEmbeddings 인스턴스를 반환(필요 시 지연 초기화)합니다."""
    global embeddings
    if embeddings is None:
        validate_api_keys(require_tavily=False)
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return embeddings


def get_vectorstore() -> Chroma:
    """전역 Chroma 벡터 저장소 인스턴스를 반환(필요 시 지연 초기화)합니다."""
    global vectorstore
    if vectorstore is None:
        vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=str(CHROMA_PERSIST_DIR),
        )
    return vectorstore


# 모듈 임포트 시 GOOGLE_API_KEY가 이미 설정되어 있다면 전역 인스턴스를 즉시 초기화
if os.getenv("GOOGLE_API_KEY"):
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_PERSIST_DIR),
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("초기 벡터스토어 초기화 중 경고 발생: %s", exc)


def load_web_page(url: str, timeout: int = 12) -> dict[str, str]:
    """지정된 URL의 HTML을 내려받아 본문 텍스트와 제목을 추출합니다."""
    cleaned_url = url.strip()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/128.0.0.0 Safari/537.36"
        )
    }
    try:
        req = urllib.request.Request(cleaned_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
            charset = resp.headers.get_content_charset() or "utf-8"
            html = raw_bytes.decode(charset, errors="replace")

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "iframe", "svg", "footer", "nav"]):
            tag.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else cleaned_url
        body_text = soup.get_text(separator="\n")
        lines = [line.strip() for line in body_text.splitlines() if line.strip()]
        content = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
        # 과도한 길이 제한 (안정적인 임베딩 및 토큰 사용량 관리)
        if len(content) > 25000:
            content = content[:25000]

        return {
            "url": cleaned_url,
            "title": title,
            "content": content,
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as exc:
        logger.warning("웹 페이지 로드 실패 (%s): %s", cleaned_url, exc)
        return {
            "url": cleaned_url,
            "title": cleaned_url,
            "content": "",
            "error": str(exc),
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }


def web_page_to_document(web_page: dict[str, Any]) -> Document:
    """웹 페이지 딕셔너리를 LangChain Document 객체로 변환합니다."""
    url = str(web_page.get("url", "") or web_page.get("source", "")).strip()
    title = str(web_page.get("title", "") or url or "Untitled Web Document").strip()
    content = str(web_page.get("content", "") or web_page.get("raw_content", "") or "").strip()

    metadata = {
        "source": url,
        "url": url,
        "title": title,
        "query": str(web_page.get("query", "")),
        "fetched_at": str(
            web_page.get("fetched_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        ),
    }
    return Document(page_content=content, metadata=metadata)


def web_page_json_to_documents(json_file: str | os.PathLike) -> List[Document]:
    """웹 검색 결과가 저장된 JSON 파일을 읽어 유효한 Document 리스트로 변환합니다."""
    path = Path(json_file)
    if not path.exists():
        logger.warning("JSON 파일이 존재하지 않습니다: %s", path)
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    pages = raw if isinstance(raw, list) else raw.get("results", [])

    docs: List[Document] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        doc = web_page_to_document(page)
        if doc.page_content.strip():
            docs.append(doc)
    return docs


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[Document]:
    """Document 리스트를 지정된 크기와 중첩(overlap)으로 분할합니다."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata = dict(chunk.metadata or {})
        chunk.metadata["chunk_index"] = idx
    return chunks


def _make_chunk_id(doc: Document) -> str:
    """동일 출처·동일 본문 청크의 중복 적재를 방지하기 위한 결정론적 ID를 생성합니다."""
    source = str(doc.metadata.get("source", doc.metadata.get("url", "manual")))
    digest = hashlib.sha256(f"{source}::{doc.page_content}".encode("utf-8")).hexdigest()[:24]
    return f"chunk_{digest}"


def documents_to_chroma(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[Document]:
    """Document 리스트를 청크 분할하여 영구 Chroma 벡터 저장소에 적재합니다."""
    if not documents:
        return []
    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return []

    store = get_vectorstore()
    ids = [_make_chunk_id(c) for c in chunks]
    # 동일 배치 내 중복 ID 제거
    unique_chunks: List[Document] = []
    unique_ids: List[str] = []
    seen: set[str] = set()
    for cid, chunk in zip(ids, chunks):
        if cid not in seen:
            seen.add(cid)
            unique_ids.append(cid)
            unique_chunks.append(chunk)

    store.add_documents(documents=unique_chunks, ids=unique_ids)
    return unique_chunks


def add_web_pages_json_to_chroma(
    json_file: str | os.PathLike,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> List[Document]:
    """저장된 웹 검색 JSON 파일을 Document로 변환해 Chroma 벡터 저장소에 적재합니다."""
    docs = web_page_json_to_documents(json_file)
    if not docs:
        return []
    return documents_to_chroma(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _fallback_duckduckgo_search(query: str, max_results: int = 5) -> List[dict[str, Any]]:
    """TAVILY_API_KEY가 미설정된 환경에서 DuckDuckGo HTML 검색으로 보완 결과를 수집합니다."""
    encoded = urllib.parse.urlencode({"q": query})
    url = f"https://html.duckduckgo.com/html/?{encoded}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        )
    }
    pages: List[dict[str, Any]] = []
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        for result in soup.select(".result")[:max_results]:
            link_el = result.select_one("a.result__a")
            snippet_el = result.select_one(".result__snippet")
            if not link_el:
                continue
            href = link_el.get("href", "")
            if "uddg=" in href:
                parsed_qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                target_url = (parsed_qs.get("uddg") or [href])[0]
            else:
                target_url = href
            if not target_url.startswith("http"):
                continue
            title = link_el.get_text(strip=True) or target_url
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            crawled = load_web_page(target_url, timeout=8)
            content = crawled.get("content") or snippet
            if content:
                pages.append(
                    {
                        "url": target_url,
                        "title": title,
                        "content": content,
                        "query": query,
                        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
    except Exception as exc:
        logger.warning("DuckDuckGo 보완 검색 실패: %s", exc)
    return pages


@tool
def web_search(query: str) -> str:
    """
    Tavily API를 사용해 최신 웹 문서를 검색하고, 본문을 수집해 JSON 파일로 저장한 뒤
    저장된 JSON 파일 경로를 반환합니다. (TAVILY_API_KEY 미설정 시 DuckDuckGo 폴백 사용)
    """
    pages: List[dict[str, Any]] = []
    if os.getenv("TAVILY_API_KEY"):
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_raw_content=True,
        )

        for item in response.get("results", []):
            url = str(item.get("url", "")).strip()
            if not url:
                continue
            title = str(item.get("title", "") or url).strip()
            raw_content = str(item.get("raw_content") or item.get("content") or "").strip()

            # Tavily raw_content가 부족할 경우 직접 페이지 크롤링 보완
            if len(raw_content) < 400:
                crawled = load_web_page(url)
                if len(crawled.get("content", "")) > len(raw_content):
                    raw_content = crawled["content"]
                    if not title or title == url:
                        title = crawled.get("title", title)

            if raw_content:
                pages.append(
                    {
                        "url": url,
                        "title": title,
                        "content": raw_content,
                        "query": query,
                        "score": item.get("score"),
                        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
    else:
        logger.info("TAVILY_API_KEY 미설정: DuckDuckGo 폴백 웹 검색을 사용합니다.")
        pages = _fallback_duckduckgo_search(query, max_results=5)

    data_dir = CURRENT_PATH / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    safe_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    json_path = data_dir / f"web_search_{safe_ts}.json"
    json_path.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(json_path)


@tool
def retrieve(query: str, top_k: int = 5) -> List[Document]:
    """
    Chroma 벡터 저장소에서 질의(query)와 가장 유사한 상위 top_k개의 문서를 검색하여 반환합니다.
    """
    store = get_vectorstore()
    try:
        results_with_scores = store.similarity_search_with_relevance_scores(query, k=top_k)
        docs: List[Document] = []
        for doc, score in results_with_scores:
            meta = dict(doc.metadata or {})
            meta["similarity"] = round(float(score), 4)
            docs.append(Document(page_content=doc.page_content, metadata=meta))
        return docs
    except Exception:
        return store.similarity_search(query, k=top_k)


def ingest_url_or_text(
    url: Optional[str] = None,
    text: Optional[str] = None,
    title: Optional[str] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
) -> dict[str, Any]:
    """FastAPI `/rag/ingest`용 URL 또는 원문 텍스트 적재 헬퍼."""
    docs: List[Document] = []
    source_label = ""

    if url and url.strip():
        page = load_web_page(url.strip())
        if not page.get("content"):
            raise ValueError(
                f"URL에서 본문을 추출하지 못했습니다: {url} ({page.get('error', '빈 본문')})"
            )
        if title and title.strip():
            page["title"] = title.strip()
        docs.append(web_page_to_document(page))
        source_label = page["url"]

    if text and text.strip():
        doc_title = (title or "사용자 직접 입력 참고 문서").strip()
        docs.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "source": source_label or f"manual://{doc_title}",
                    "url": source_label or "",
                    "title": doc_title,
                    "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
        )

    if not docs:
        raise ValueError("적재할 `url` 또는 `text` 중 최소 하나를 입력해야 합니다.")

    added_chunks = documents_to_chroma(
        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    stats = get_rag_chunks_snapshot(limit=30)
    stats["added_docs"] = len(docs)
    stats["added_chunks"] = len(added_chunks)
    return stats


def get_rag_chunks_snapshot(limit: int = 30) -> dict[str, Any]:
    """Chroma 벡터 저장소의 문서 수, 청크 수, 임베딩 차원, 청크 미리보기 목록을 반환합니다."""
    embedding_dim = 768  # text-embedding-004 기본 768차원 (실제 저장 벡터가 있으면 동적 측정)
    try:
        store = get_vectorstore()
        collection = store._collection
        total_chunks = collection.count()
        raw = collection.get(
            limit=max(1, min(limit, 200)),
            include=["documents", "metadatas", "embeddings"],
        )
    except Exception as exc:
        logger.warning("RAG 스냅샷 조회 중 경고: %s", exc)
        return {
            "doc_count": 0,
            "chunk_count": 0,
            "embedding_dim": embedding_dim,
            "embedding_model": EMBEDDING_MODEL,
            "chunks": [],
            "warning": str(exc),
        }

    ids = raw.get("ids") or []
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    raw_embeddings = raw.get("embeddings")

    if raw_embeddings is not None and len(raw_embeddings) > 0:
        first_vec = raw_embeddings[0]
        if first_vec is not None:
            embedding_dim = len(first_vec)

    # 고유 문서 수 집계 (전체 메타데이터 기준)
    try:
        all_meta = collection.get(include=["metadatas"]).get("metadatas") or []
        unique_sources = {
            str((m or {}).get("source") or (m or {}).get("url") or (m or {}).get("title") or idx)
            for idx, m in enumerate(all_meta)
        }
        doc_count = len(unique_sources)
    except Exception:
        doc_count = len(
            {
                str((m or {}).get("source") or (m or {}).get("title") or idx)
                for idx, m in enumerate(metadatas)
            }
        )

    chunks_payload: List[dict[str, Any]] = []
    for cid, text, meta in zip(ids, documents, metadatas):
        m = meta or {}
        chunks_payload.append(
            {
                "id": cid,
                "title": m.get("title") or m.get("source") or "Indexed Document",
                "source": m.get("source") or m.get("url") or "",
                "chunk_index": m.get("chunk_index", 0),
                "similarity": m.get("similarity"),
                "fetched_at": m.get("fetched_at", ""),
                "preview": (text or "")[:280],
            }
        )

    return {
        "doc_count": doc_count,
        "chunk_count": total_chunks,
        "embedding_dim": embedding_dim,
        "embedding_model": EMBEDDING_MODEL,
        "chunks": chunks_payload,
    }
