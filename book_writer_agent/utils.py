"""
파일 입출력 및 상태 영속화 유틸리티 모듈 (utils.py)

- data/state.json 상태 저장
- data/outline.md 및 outputs/outline.md 목차 읽기/저장
- outputs/book_proposal.md 출간 기획서 및 집필 명세서 읽기/저장
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping


DEFAULT_EMPTY_OUTLINE = "아직 작성된 목차가 없습니다."


def _serialize_message(msg: Any) -> list[str]:
    """LangChain 메시지 객체 또는 문자열을 [클래스명, content] 형태로 직렬화합니다."""
    if isinstance(msg, str):
        return ["str", msg]
    if isinstance(msg, (tuple, list)) and len(msg) == 2:
        return [str(msg[0]), str(msg[1])]
    cls_name = type(msg).__name__
    content = getattr(msg, "content", str(msg))
    if isinstance(content, list):
        # 멀티모달/구조화 content 방어 처리
        parts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
            else:
                parts.append(str(part))
        content = "\n".join(parts)
    return [cls_name, str(content)]


def _serialize_task(task: Any) -> dict:
    """Task 모델 또는 dict를 딕셔너리로 직렬화합니다."""
    if hasattr(task, "to_dict") and callable(task.to_dict):
        return task.to_dict()
    if hasattr(task, "model_dump") and callable(task.model_dump):
        return task.model_dump()
    if isinstance(task, Mapping):
        return dict(task)
    return {"raw": str(task)}


def _serialize_doc_metadata(doc: Any) -> dict:
    """LangChain Document의 metadata(또는 dict)를 추출합니다."""
    if hasattr(doc, "metadata") and isinstance(doc.metadata, Mapping):
        return dict(doc.metadata)
    if isinstance(doc, Mapping):
        return dict(doc.get("metadata", doc))
    return {"raw": str(doc)}


def save_state(current_path: str | os.PathLike, state: Mapping[str, Any]) -> str:
    """
    현재 그래프 상태(State)를 `{current_path}/data/state.json`에 UTF-8(indent=4)로 저장합니다.

    - messages: (클래스명, content) 튜플 리스트
    - task_history: 각 Task의 .to_dict() 리스트
    - references: {"queries": [...], "docs": [doc.metadata, ...]}
    - book_proposal 포함 전체 주요 필드 저장
    """
    base_dir = Path(current_path)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    state_path = data_dir / "state.json"

    raw_messages = state.get("messages", []) or []
    raw_tasks = state.get("task_history", []) or []
    raw_refs = state.get("references", {}) or {}
    raw_queries = raw_refs.get("queries", []) or []
    raw_docs = raw_refs.get("docs", []) or []

    payload = {
        "messages": [_serialize_message(m) for m in raw_messages],
        "task_history": [_serialize_task(t) for t in raw_tasks],
        "references": {
            "queries": [str(q) for q in raw_queries],
            "docs": [_serialize_doc_metadata(d) for d in raw_docs],
        },
        "user_request": str(state.get("user_request", "") or ""),
        "ai_recommendation": str(state.get("ai_recommendation", "") or ""),
        "review_feedback": str(state.get("review_feedback", "") or ""),
        "supervisor_call_count": int(state.get("supervisor_call_count", 0) or 0),
        "strategist_system_prompt": str(state.get("strategist_system_prompt", "") or ""),
        "is_approved": bool(state.get("is_approved", False)),
        "book_proposal": str(state.get("book_proposal", "") or ""),
    }

    state_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )
    return str(state_path)


def get_outline(current_path: str | os.PathLike) -> str:
    """`{current_path}/data/outline.md`를 읽어 반환합니다. 파일이 없으면 기본 안내 문구를 반환합니다."""
    outline_path = Path(current_path) / "data" / "outline.md"
    if not outline_path.exists():
        return DEFAULT_EMPTY_OUTLINE
    content = outline_path.read_text(encoding="utf-8").strip()
    return content if content else DEFAULT_EMPTY_OUTLINE


def save_outline(current_path: str | os.PathLike, outline: str) -> str:
    """
    목차 마크다운을 `{current_path}/data/outline.md` 및 `{current_path}/outputs/outline.md`에
    UTF-8로 저장하고 저장된 문자열을 반환합니다.
    """
    base_dir = Path(current_path)
    data_dir = base_dir / "data"
    outputs_dir = base_dir / "outputs"
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    text = str(outline or "")
    (data_dir / "outline.md").write_text(text, encoding="utf-8")
    (outputs_dir / "outline.md").write_text(text, encoding="utf-8")
    return text


def save_book_proposal(current_path: str | os.PathLike, proposal: str) -> str:
    """
    출간 기획서 및 장편 집필 명세서를 `{current_path}/outputs/book_proposal.md`에
    UTF-8로 저장하고 저장된 문자열을 반환합니다.
    """
    outputs_dir = Path(current_path) / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    text = str(proposal or "")
    (outputs_dir / "book_proposal.md").write_text(text, encoding="utf-8")
    return text


def get_book_proposal(current_path: str | os.PathLike) -> str:
    """`{current_path}/outputs/book_proposal.md`가 존재하면 읽어 반환하고, 없으면 빈 문자열을 반환합니다."""
    proposal_path = Path(current_path) / "outputs" / "book_proposal.md"
    if not proposal_path.exists():
        return ""
    return proposal_path.read_text(encoding="utf-8")
