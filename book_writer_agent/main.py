"""
FastAPI 백엔드 서버 (main.py — Google Cloud Run 배포용)

필수 엔드포인트:
1. GET  /health           : 서버 연결 상태 반환 ({"status": "ok"})
2. GET  /graph            : 8개 정점 및 조건부/순환 간선 스키마 JSON 반환
3. POST /rag/ingest       : 외부 URL/텍스트를 Chroma DB에 적재
4. GET  /rag/chunks       : 문서 수·청크 수·임베딩 차원·청크 목록 반환
5. POST /chat             : thread_id, message, approve 기반 LangGraph 실행
6. GET  /state/{thread_id}: 현재 세션 상태 조회
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from book_writer import (
    CURRENT_PATH,
    GEMINI_MODEL,
    _extract_text,
    get_graph_schema,
    graph,
    make_initial_state,
)
from tools import (
    EMBEDDING_MODEL,
    get_rag_chunks_snapshot,
    ingest_url_or_text,
)
from utils import (
    DEFAULT_EMPTY_OUTLINE,
    get_book_proposal,
    get_outline,
)

load_dotenv(CURRENT_PATH / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("book_writer.server")

app = FastAPI(
    title="LangGraph ToC Studio API",
    description="8-노드 Human-in-the-Loop 협업 목차 작성 및 출간 기획서 생성 FastAPI 서버",
    version="1.0.0",
)

# GAS 웹 앱 및 로컬 프론트엔드 연동을 위한 CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 세션(thread_id)별 최근 실행 단계 이력 캐시
SESSION_EXECUTION_STEPS: Dict[str, List[Dict[str, Any]]] = {}


# ==============================================================================
# 요청/응답 스키마
# ==============================================================================
class RagIngestRequest(BaseModel):
    url: Optional[str] = Field(default=None, description="적재할 외부 웹 페이지 URL")
    text: Optional[str] = Field(default=None, description="적재할 직접 입력 참고 텍스트")
    title: Optional[str] = Field(default=None, description="문서 제목(선택)")
    chunk_size: int = Field(default=1000, ge=200, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)


class ChatRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="세션 식별자 (MemorySaver thread_id)")
    message: str = Field(default="", description="사용자 메시지 또는 목차 수정 피드백")
    approve: bool = Field(default=False, description="최종 목차 승인 플래그 (True 시 book_proposal_generator 실행)")


# ==============================================================================
# 직렬화 헬퍼
# ==============================================================================
def _serialize_tasks(tasks: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for t in tasks or []:
        if hasattr(t, "to_dict"):
            result.append(t.to_dict())
        elif hasattr(t, "model_dump"):
            result.append(t.model_dump())
        elif isinstance(t, dict):
            result.append(dict(t))
    return result


def _serialize_references(refs: Any) -> Dict[str, Any]:
    if not isinstance(refs, dict):
        return {"queries": [], "docs": []}
    queries = [str(q) for q in (refs.get("queries") or [])]
    docs_out: List[Dict[str, Any]] = []
    for doc in refs.get("docs") or []:
        meta = getattr(doc, "metadata", {}) if not isinstance(doc, dict) else doc.get("metadata", doc)
        content = getattr(doc, "page_content", "") if not isinstance(doc, dict) else doc.get("page_content", "")
        docs_out.append(
            {
                "title": (meta or {}).get("title") or (meta or {}).get("source") or "Reference",
                "url": (meta or {}).get("url") or (meta or {}).get("source") or "",
                "similarity": (meta or {}).get("similarity"),
                "preview": str(content)[:240],
            }
        )
    return {"queries": queries, "docs": docs_out}


def _build_output_files_info() -> Dict[str, Any]:
    data_outline = CURRENT_PATH / "data" / "outline.md"
    out_outline = CURRENT_PATH / "outputs" / "outline.md"
    out_proposal = CURRENT_PATH / "outputs" / "book_proposal.md"
    data_state = CURRENT_PATH / "data" / "state.json"

    return {
        "outline_md": {
            "path": "outputs/outline.md",
            "exists": out_outline.exists(),
            "size_bytes": out_outline.stat().st_size if out_outline.exists() else 0,
        },
        "data_outline_md": {
            "path": "data/outline.md",
            "exists": data_outline.exists(),
            "size_bytes": data_outline.stat().st_size if data_outline.exists() else 0,
        },
        "book_proposal_md": {
            "path": "outputs/book_proposal.md",
            "exists": out_proposal.exists(),
            "size_bytes": out_proposal.stat().st_size if out_proposal.exists() else 0,
        },
        "state_json": {
            "path": "data/state.json",
            "exists": data_state.exists(),
            "size_bytes": data_state.stat().st_size if data_state.exists() else 0,
        },
    }


def _summarize_node_output(node_name: str, node_out: Dict[str, Any]) -> str:
    msgs = node_out.get("messages") or []
    if msgs:
        text = _extract_text(getattr(msgs[-1], "content", msgs[-1])).strip()
        first_lines = " ".join(line.strip() for line in text.splitlines() if line.strip())
        return first_lines[:220] + ("..." if len(first_lines) > 220 else "")
    return f"{node_name} 실행 완료"


# ==============================================================================
# API 엔드포인트
# ==============================================================================
@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "LangGraph ToC Studio API",
        "status": "ok",
        "endpoints": [
            "GET /health",
            "GET /graph",
            "POST /rag/ingest",
            "GET /rag/chunks",
            "POST /chat",
            "GET /state/{thread_id}",
        ],
    }


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """1. 서버 연결 상태 반환."""
    google_ok = bool(os.getenv("GOOGLE_API_KEY"))
    gemini_ok = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return {
        "status": "ok",
        "service": "LangGraph ToC Studio",
        "model": GEMINI_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "node_count": 8,
        "google_api_key_configured": google_ok,
        "gemini_api_key_configured": gemini_ok,
        "tavily_api_key_configured": bool(os.getenv("TAVILY_API_KEY")),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.get("/graph")
def get_graph() -> Dict[str, Any]:
    """2. 8개 정점 및 조건부/순환 간선 스키마 JSON 반환."""
    return get_graph_schema()


@app.post("/rag/ingest")
def rag_ingest(req: RagIngestRequest) -> Dict[str, Any]:
    """3-A. 외부 URL/텍스트를 Chroma DB에 적재하고 최신 통계를 반환합니다."""
    if not (req.url and req.url.strip()) and not (req.text and req.text.strip()):
        raise HTTPException(
            status_code=400,
            detail="적재할 `url` 또는 `text` 중 최소 하나를 입력해 주세요.",
        )
    try:
        result = ingest_url_or_text(
            url=req.url,
            text=req.text,
            title=req.title,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
        )
        return {"status": "ok", **result}
    except EnvironmentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG 적재 실패")
        raise HTTPException(status_code=500, detail=f"RAG 적재 중 오류 발생: {exc}") from exc


@app.get("/rag/chunks")
def rag_chunks(limit: int = Query(default=30, ge=1, le=200)) -> Dict[str, Any]:
    """3-B. Chroma DB 문서 수·청크 수·임베딩 차원·청크 목록을 반환합니다."""
    snapshot = get_rag_chunks_snapshot(limit=limit)
    return {"status": "ok", **snapshot}


@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    """4. thread_id, message, approve 기반 MemorySaver LangGraph 실행."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="GOOGLE_API_KEY 환경변수가 설정되지 않았습니다.",
        )

    message_text = (req.message or "").strip()
    if not message_text:
        if req.approve:
            message_text = "최종 목차를 승인합니다. 출간 기획서와 장편 집필 명세서를 생성해 주세요."
        else:
            raise HTTPException(
                status_code=400,
                detail="메시지(message)를 입력하거나 approve=True를 전달해 주세요.",
            )

    config = {
        "configurable": {"thread_id": req.thread_id},
        "recursion_limit": 30,
    }

    existing_snapshot = graph.get_state(config)
    has_existing_session = bool(existing_snapshot and existing_snapshot.values)

    if has_existing_session:
        payload: Dict[str, Any] = {
            "messages": [HumanMessage(content=message_text)],
            "is_approved": bool(req.approve),
        }
    else:
        payload = make_initial_state(message_text, approve=bool(req.approve))

    execution_steps: List[Dict[str, Any]] = []
    step_idx = 0
    step_start = time.perf_counter()

    try:
        for event in graph.stream(payload, config=config, stream_mode="updates"):
            now_perf = time.perf_counter()
            elapsed_ms = int((now_perf - step_start) * 1000)
            step_start = now_perf

            for node_name, node_out in event.items():
                step_idx += 1
                execution_steps.append(
                    {
                        "step": step_idx,
                        "node": node_name,
                        "status": "completed",
                        "duration_ms": elapsed_ms,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "summary": _summarize_node_output(node_name, node_out or {}),
                    }
                )
    except Exception as exc:
        logger.exception("LangGraph 실행 실패 (thread_id=%s)", req.thread_id)
        raise HTTPException(
            status_code=500,
            detail=f"LangGraph 실행 중 오류가 발생했습니다: {exc}",
        ) from exc

    SESSION_EXECUTION_STEPS[req.thread_id] = execution_steps

    final_snapshot = graph.get_state(config)
    values = dict(final_snapshot.values or {})

    outline_text = get_outline(CURRENT_PATH)
    proposal_text = str(values.get("book_proposal") or "") or get_book_proposal(CURRENT_PATH)

    # 최근 에이전트 응답 추출
    assistant_message = ""
    for msg in reversed(values.get("messages") or []):
        if not isinstance(msg, HumanMessage):
            assistant_message = _extract_text(getattr(msg, "content", msg))
            break

    return {
        "status": "ok",
        "thread_id": req.thread_id,
        "execution_steps": execution_steps,
        "task_history": _serialize_tasks(values.get("task_history")),
        "user_request": str(values.get("user_request") or ""),
        "ai_recommendation": str(values.get("ai_recommendation") or ""),
        "review_feedback": str(values.get("review_feedback") or ""),
        "supervisor_call_count": int(values.get("supervisor_call_count") or 0),
        "outline": outline_text,
        "has_outline": outline_text != DEFAULT_EMPTY_OUTLINE,
        "is_approved": bool(values.get("is_approved", False)),
        "book_proposal": proposal_text,
        "references": _serialize_references(values.get("references")),
        "assistant_message": assistant_message,
        "output_files": _build_output_files_info(),
    }


@app.get("/state/{thread_id}")
def get_session_state(thread_id: str) -> Dict[str, Any]:
    """5. 현재 세션 상태 조회."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = dict(snapshot.values or {}) if snapshot else {}

    outline_text = get_outline(CURRENT_PATH)
    proposal_text = str(values.get("book_proposal") or "") or get_book_proposal(CURRENT_PATH)

    messages_serialized: List[Dict[str, str]] = []
    for msg in values.get("messages") or []:
        messages_serialized.append(
            {
                "role": type(msg).__name__,
                "content": _extract_text(getattr(msg, "content", msg)),
            }
        )

    return {
        "status": "ok",
        "thread_id": thread_id,
        "exists": bool(values),
        "execution_steps": SESSION_EXECUTION_STEPS.get(thread_id, []),
        "task_history": _serialize_tasks(values.get("task_history")),
        "user_request": str(values.get("user_request") or ""),
        "ai_recommendation": str(values.get("ai_recommendation") or ""),
        "review_feedback": str(values.get("review_feedback") or ""),
        "supervisor_call_count": int(values.get("supervisor_call_count") or 0),
        "outline": outline_text,
        "has_outline": outline_text != DEFAULT_EMPTY_OUTLINE,
        "is_approved": bool(values.get("is_approved", False)),
        "book_proposal": proposal_text,
        "references": _serialize_references(values.get("references")),
        "messages": messages_serialized,
        "output_files": _build_output_files_info(),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
