"""
8-노드 Human-in-the-Loop 협업 목차 작성 및 출간 기획서 생성 LangGraph 에이전트 (book_writer.py)

노드 구성 (8개):
1. business_analyst        - 요구사항 분석(user_request) 및 AI 팀 추천안(ai_recommendation) 도출
2. supervisor              - 총괄 오케스트레이터 (호출 횟수 > 2 시 communicator 강제 전환)
3. vector_search_agent     - Chroma 벡터 DB 우선 검색 및 business_analyst 조언
4. web_search_agent        - Tavily 보완 웹 검색 및 Chroma DB 적재 -> vector_search_agent 위임
5. content_strategist      - 표준 템플릿 기반 목차 작성/수정 및 시스템 프롬프트 고도화
6. outline_reviewer        - 8대 기준(요구사항, 논리, 근거, 참고자료, 더미/대표 URL 등) 목차 자체 검수
7. communicator            - 사용자 보고, supervisor_call_count 리셋, 최종 승인(is_approved) 판별
8. book_proposal_generator - 최종 승인 즉시 출판사 투고용 출간 기획서 + 저자용 집필 명세서 자동 생성
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from models import BusinessAnalysisResult, Task
from tools import (
    add_web_pages_json_to_chroma,
    retrieve,
    validate_api_keys,
    web_search,
)
from utils import (
    DEFAULT_EMPTY_OUTLINE,
    get_outline,
    save_book_proposal,
    save_outline,
    save_state,
)

logger = logging.getLogger(__name__)

CURRENT_PATH = Path(__file__).resolve().parent
load_dotenv(CURRENT_PATH / ".env")
load_dotenv()

if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_llm_instance: Optional[ChatGoogleGenerativeAI] = None


def get_llm() -> ChatGoogleGenerativeAI:
    """ChatGoogleGenerativeAI(model='gemini-2.5-flash') 싱글턴 인스턴스를 반환합니다."""
    global _llm_instance
    if _llm_instance is None:
        validate_api_keys(require_tavily=False)
        _llm_instance = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=0.3,
        )
    return _llm_instance


if os.getenv("GOOGLE_API_KEY"):
    try:
        _llm_instance = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.3)
    except Exception as exc:  # pragma: no cover
        logger.warning("초기 LLM 인스턴스 생성 경고: %s", exc)


# ==============================================================================
# 1. 상태(State) 정의 (10개 필드)
# ==============================================================================
class State(TypedDict):
    messages: Annotated[List[AnyMessage | str], add_messages]
    task_history: List[Task]
    references: dict  # {"queries": List[str], "docs": List[Document]}
    user_request: str
    ai_recommendation: str
    review_feedback: str
    supervisor_call_count: int
    strategist_system_prompt: str
    is_approved: bool
    book_proposal: str


# ==============================================================================
# 2. 공통 헬퍼 함수
# ==============================================================================
def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _extract_text(content: Any) -> str:
    """AIMessage / 스트림 청크의 content를 순수 문자열로 정규화합니다."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def _format_messages(messages: List[AnyMessage | str], max_items: int = 12) -> str:
    """최근 대화 이력을 프롬프트 바인딩용 텍스트로 포매팅합니다."""
    recent = (messages or [])[-max_items:]
    lines: List[str] = []
    for msg in recent:
        role = type(msg).__name__ if not isinstance(msg, str) else "Message"
        text = _extract_text(getattr(msg, "content", msg)).strip()
        if len(text) > 1500:
            text = text[:1500] + "\n...(중략)..."
        lines.append(f"[{role}] {text}")
    return "\n\n".join(lines) if lines else "(대화 이력 없음)"


def _get_latest_human_message(messages: List[AnyMessage | str]) -> str:
    """가장 최근 HumanMessage의 본문을 추출합니다."""
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            return _extract_text(msg.content).strip()
    return ""


def _format_references(references: Optional[dict], max_docs: int = 12) -> str:
    """references 딕셔너리(queries, docs)를 프롬프트용 근거 텍스트로 포매팅합니다."""
    if not references:
        return "참고자료 없음 (아직 검색되지 않았습니다.)"
    queries = references.get("queries", []) or []
    docs = references.get("docs", []) or []

    lines: List[str] = [f"- 누적 검색 쿼리({len(queries)}건): {', '.join(queries) if queries else '없음'}"]
    if not docs:
        lines.append("- 누적 참고 문서: 없음")
        return "\n".join(lines)

    lines.append(f"- 누적 참고 문서(총 {len(docs)}건, 상위 {min(len(docs), max_docs)}건 표시):")
    for idx, doc in enumerate(docs[:max_docs], start=1):
        meta = getattr(doc, "metadata", {}) or {}
        title = meta.get("title") or meta.get("source") or f"Document #{idx}"
        url = meta.get("url") or meta.get("source") or "(URL 없음)"
        snippet = (getattr(doc, "page_content", str(doc)) or "").strip().replace("\n", " ")
        if len(snippet) > 450:
            snippet = snippet[:450] + "..."
        lines.append(f"  [{idx}] 제목: {title} | URL: {url}\n      요약: {snippet}")
    return "\n".join(lines)


def _format_task_history(task_history: Optional[List[Task]]) -> str:
    if not task_history:
        return "(아직 할당된 작업이 없습니다.)"
    lines: List[str] = []
    for idx, t in enumerate(task_history, start=1):
        status = f"완료({t.done_at})" if t.done else "진행중"
        lines.append(f"{idx}. [{t.agent}] ({status}) {t.description}")
    return "\n".join(lines)


def _clone_tasks(task_history: Optional[List[Task]]) -> List[Task]:
    """기존 Task 리스트의 얕은 복사본(모델 복제)을 생성합니다."""
    cloned: List[Task] = []
    for t in task_history or []:
        if isinstance(t, Task):
            cloned.append(t.model_copy(deep=True))
        elif isinstance(t, dict):
            cloned.append(Task(**t))
    return cloned


def _validate_current_task(task_history: List[Task], expected_agent: str) -> Task:
    """
    모든 실행 에이전트 노드 진입 시 task_history[-1].agent가 자신의 이름과 일치하는지 검증합니다.
    불일치 시 ValueError를 발생시킵니다.
    """
    if not task_history:
        raise ValueError(
            f"[{expected_agent}] task_history가 비어 있습니다. supervisor가 작업을 먼저 할당해야 합니다."
        )
    latest_task = task_history[-1]
    if latest_task.agent != expected_agent:
        raise ValueError(
            f"에이전트 불일치 오류: 현재 노드는 '{expected_agent}'이지만 "
            f"task_history[-1].agent는 '{latest_task.agent}'입니다."
        )
    return latest_task


def _load_outline_template(current_path: Path = CURRENT_PATH) -> str:
    template_path = current_path / "templates" / "outline_template.md"
    if template_path.exists():
        return template_path.read_text(encoding="utf-8")
    return ""


def _detect_user_approval(human_text: str, explicit_flag: bool, outline: str) -> bool:
    """
    명시적 API 승인 플래그(`approve=True`) 또는 직전 사용자 발화의 승인 의사를 판별합니다.
    단, 부정 표현(예: '승인 전', '미승인', '승인하지')이 있거나 목차가 아직 없는 경우는 승인 처리하지 않습니다.
    """
    if explicit_flag:
        return True
    if not outline or outline.strip() == DEFAULT_EMPTY_OUTLINE:
        return False

    normalized = (human_text or "").strip().lower()
    if not normalized:
        return False

    negative_patterns = [
        r"승인\s*전",
        r"승인\s*안",
        r"미승인",
        r"보류",
        r"수정\s*후",
        r"다시\s*작성",
        r"고쳐",
        r"바꿔",
        r"추가해",
        r"삭제해",
        r"not\s+approv",
        r"reject",
    ]
    for pat in negative_patterns:
        if re.search(pat, normalized):
            return False

    positive_patterns = [
        r"최종\s*목차\s*승인",
        r"목차\s*승인",
        r"목차\s*확정",
        r"승인합니다",
        r"승인할게",
        r"승인해",
        r"확정합니다",
        r"기획서\s*생성",
        r"출간\s*기획서\s*작성",
        r"\bapprove(d)?\b",
        r"이대로\s*(좋아|진행|확정)",
    ]
    return any(re.search(pat, normalized) for pat in positive_patterns)


def _merge_state_for_save(state: State, updates: Dict[str, Any]) -> Dict[str, Any]:
    """save_state 호출을 위해 기존 상태와 신규 업데이트를 병합합니다."""
    merged = dict(state)
    existing_msgs = list(state.get("messages", []) or [])
    new_msgs = list(updates.get("messages", []) or [])
    merged.update(updates)
    merged["messages"] = existing_msgs + new_msgs
    return merged


# ==============================================================================
# 3. 8개 노드(Node) 구현
# ==============================================================================
def business_analyst(state: State) -> dict:
    """
    [Node 1] business_analyst (시작 진입점 · 요구사항 분석 · ai_recommendation 판단)
    """
    llm = get_llm()
    messages = state.get("messages", []) or []
    prev_request = state.get("user_request", "") or "없음"
    references = state.get("references") or {"queries": [], "docs": []}
    outline = get_outline(CURRENT_PATH)
    review_feedback = state.get("review_feedback", "") or "없음"
    latest_human = _get_latest_human_message(messages)

    system_prompt = (
        "당신은 출판 기획 및 기술서/보고서 목차 작성 팀의 수석 Business Analyst입니다.\n"
        "사용자의 최근 발언, 이전 요구사항, 누적 참고자료(references), 현재 목차(outline), "
        "그리고 outline_reviewer의 검수 피드백(review_feedback)을 종합 분석하여 다음 두 필드를 도출하세요.\n\n"
        "1. `user_request`: 반드시 아래 2줄 형식으로 구체화하세요.\n"
        "   목표: (핵심 산출물 목표, 대상 독자, 주제 범위)\n"
        "   방법: (벡터 DB/웹 검색 전략, 목차 구성 및 보완 방향)\n"
        "2. `ai_recommendation`: 현재 시점에서 AI 팀이 판단한 최적의 다음 단계 방향과 "
        "사용자에게 제안할 핵심 권고사항을 명확히 작성하세요.\n"
        "   - 참고자료가 부족하면 벡터 DB 검색 또는 웹 검색 보강을 제안하세요.\n"
        "   - 리뷰어 피드백에 수정 사항이 있으면 목차 보완을 제안하세요.\n"
        "   - 목차가 충분히 완성되고 리뷰를 통과했다면 사용자에게 최종 목차 승인(is_approved=True) 및 "
        "출간 기획서 생성 진행을 권고하세요."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "## 최근 사용자 발언\n{latest_human}\n\n"
                "## 이전 요구사항(user_request)\n{prev_request}\n\n"
                "## 현재 목차(outline)\n{outline}\n\n"
                "## 참고자료 현황(references)\n{references}\n\n"
                "## 리뷰어 피드백(review_feedback)\n{review_feedback}\n\n"
                "## 최근 대화 및 에이전트 로그\n{history}",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(BusinessAnalysisResult)
    result: BusinessAnalysisResult = chain.invoke(
        {
            "latest_human": latest_human or "(최근 사용자 발화 없음)",
            "prev_request": prev_request,
            "outline": outline,
            "references": _format_references(references),
            "review_feedback": review_feedback,
            "history": _format_messages(messages, max_items=10),
        }
    )

    user_req_text = result.user_request.strip()
    if "목표:" not in user_req_text or "방법:" not in user_req_text:
        user_req_text = f"목표: {user_req_text}\n방법: 벡터 DB 우선 검색 및 보완 웹 검색 후 표준 템플릿 기반 목차 설계 및 자체 검수 수행"

    ai_rec_text = result.ai_recommendation.strip()
    new_message = AIMessage(
        content=(
            f"[Business Analyst]\n"
            f"{user_req_text}\n\n"
            f"AI 팀 추천안:\n{ai_rec_text}"
        )
    )

    updates = {
        "messages": [new_message],
        "user_request": user_req_text,
        "ai_recommendation": ai_rec_text,
    }
    save_state(CURRENT_PATH, _merge_state_for_save(state, updates))
    return updates


def supervisor(state: State) -> dict:
    """
    [Node 2] supervisor (총괄 오케스트레이터 · 무한 루프 방지)
    """
    messages = state.get("messages", []) or []
    task_history = _clone_tasks(state.get("task_history"))
    outline = get_outline(CURRENT_PATH)
    review_feedback = state.get("review_feedback", "") or "없음"
    ai_recommendation = state.get("ai_recommendation", "") or "없음"
    references = state.get("references") or {"queries": [], "docs": []}
    latest_human = _get_latest_human_message(messages)

    call_count = int(state.get("supervisor_call_count", 0) or 0) + 1

    # 명시적 승인(approve=True) 또는 사용자 승인 발화 시 즉시 communicator로 라우팅
    if _detect_user_approval(latest_human, bool(state.get("is_approved", False)), outline):
        assigned_task = Task(
            agent="communicator",
            done=False,
            description=(
                "사용자의 최종 목차 승인을 확인하고 확정 저장한 뒤, "
                "book_proposal_generator로 출간 기획서 및 집필 명세서 생성을 연계합니다."
            ),
        )
    # 무한 루프 방지: 누적 호출 횟수 2회 초과 시 LLM 호출 없이 즉시 communicator 강제 전환
    elif call_count > 2:
        assigned_task = Task(
            agent="communicator",
            done=False,
            description=(
                f"Supervisor 누적 판단 횟수({call_count}회)가 제한(2회)을 초과했습니다. "
                "현재까지의 진행상황, 작성된 목차, 리뷰 결과 및 AI 팀 추천안을 사용자에게 "
                "명확히 보고하고 추가 피드백 또는 최종 목차 승인을 요청하세요."
            ),
        )
    else:
        llm = get_llm()
        system_prompt = (
            "당신은 협업형 목차 작성 멀티 에이전트 팀의 총괄 오케스트레이터(Supervisor)입니다.\n"
            "현재 상태와 대화 이력을 검토하여 다음 실행할 단일 에이전트와 구체적 작업 지시(Task)를 결정하세요.\n\n"
            "선택 가능한 에이전트(4종)와 엄격한 우선순위 규칙:\n"
            "1. `vector_search_agent`: 자료 확보가 필요할 때 최우선으로 지시합니다.\n"
            "2. `web_search_agent`: `vector_search_agent`를 이미 시도했으나 `references`에 "
            "충분한 근거 문서나 실제 페이지 URL이 부족한 경우에만 지시합니다.\n"
            "3. `content_strategist`: 요구사항과 참고자료가 충분하여 목차 초안을 작성해야 하거나, "
            "`outline_reviewer`의 수정 제안 또는 사용자의 수정 요청을 반영해 목차를 개정해야 할 때 지시합니다.\n"
            "4. `communicator`: 스스로 판단하기 어렵거나, 목차가 `outline_reviewer` 검수를 통과하여 "
            "사용자에게 결과를 보고하고 피드백 또는 최종 승인을 받아야 할 때 지시합니다.\n\n"
            "반드시 done=False, done_at='' 상태로 Task를 생성하세요."
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                (
                    "human",
                    "## 현재 supervisor_call_count\n{call_count} / 2\n\n"
                    "## AI 팀 추천안(ai_recommendation)\n{ai_recommendation}\n\n"
                    "## 현재 목차(outline)\n{outline}\n\n"
                    "## 참고자료 현황(references)\n{references}\n\n"
                    "## 리뷰어 피드백(review_feedback)\n{review_feedback}\n\n"
                    "## 이전 작업 이력(task_history)\n{task_history}\n\n"
                    "## 최근 메시지\n{messages}",
                ),
            ]
        )

        chain = prompt | llm.with_structured_output(Task)
        assigned_task = chain.invoke(
            {
                "call_count": call_count,
                "ai_recommendation": ai_recommendation,
                "outline": outline,
                "references": _format_references(references),
                "review_feedback": review_feedback,
                "task_history": _format_task_history(task_history),
                "messages": _format_messages(messages, max_items=10),
            }
        )
        assigned_task.done = False
        assigned_task.done_at = ""

    task_history.append(assigned_task)
    new_message = AIMessage(
        content=(
            f"[Supervisor] (호출 {call_count}회차)\n"
            f"- 할당 에이전트: `{assigned_task.agent}`\n"
            f"- 작업 지시: {assigned_task.description}"
        )
    )

    return {
        "messages": [new_message],
        "task_history": task_history,
        "supervisor_call_count": call_count,
    }


def vector_search_agent(state: State) -> dict:
    """
    [Node 3] vector_search_agent (벡터 DB 검색 및 business_analyst 조언)
    """
    task_history = _clone_tasks(state.get("task_history"))
    current_task = _validate_current_task(task_history, "vector_search_agent")

    llm = get_llm()
    messages = state.get("messages", []) or []
    outline = get_outline(CURRENT_PATH)
    existing_refs = state.get("references") or {"queries": [], "docs": []}
    queries: List[str] = list(existing_refs.get("queries", []) or [])
    docs: List[Document] = list(existing_refs.get("docs", []) or [])

    llm_with_tools = llm.bind_tools([retrieve])
    plan_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 Vector Search Agent입니다. 주어진 작업 지시를 수행하기 위해 "
                "`retrieve` 도구를 1~3회 호출하여 Chroma 벡터 DB에서 관련 문서를 검색하세요. "
                "구체적이고 핵심 키워드 중심의 쿼리를 작성하세요.",
            ),
            (
                "human",
                "## 할당된 작업\n{task_desc}\n\n"
                "## 현재 목차\n{outline}\n\n"
                "## 기존 검색 쿼리\n{existing_queries}\n\n"
                "## 최근 대화\n{history}",
            ),
        ]
    )

    ai_plan = (plan_prompt | llm_with_tools).invoke(
        {
            "task_desc": current_task.description,
            "outline": outline,
            "existing_queries": ", ".join(queries) if queries else "없음",
            "history": _format_messages(messages, max_items=6),
        }
    )

    tool_calls = getattr(ai_plan, "tool_calls", None) or []
    if not tool_calls:
        tool_calls = [{"name": "retrieve", "args": {"query": current_task.description, "top_k": 5}}]

    seen_contents = {d.page_content.strip() for d in docs if getattr(d, "page_content", None)}
    executed_queries: List[str] = []
    newly_added_count = 0

    for tc in tool_calls:
        args = dict(tc.get("args") or {})
        q = str(args.get("query") or current_task.description).strip()
        top_k = int(args.get("top_k", 5) or 5)
        if not q:
            continue
        executed_queries.append(q)
        if q not in queries:
            queries.append(q)
        try:
            retrieved_docs = retrieve.invoke({"query": q, "top_k": top_k})
        except Exception as exc:
            logger.warning("vector_search_agent retrieve 실패 (query=%s): %s", q, exc)
            retrieved_docs = []

        for doc in retrieved_docs or []:
            if not isinstance(doc, Document):
                continue
            key = doc.page_content.strip()
            if key and key not in seen_contents:
                seen_contents.add(key)
                docs.append(doc)
                newly_added_count += 1

    current_task.done = True
    current_task.done_at = _now_str()

    # business_analyst가 자료 충분성 및 웹 검색 필요 여부를 판단할 수 있도록 조언 메시지 작성
    if len(docs) == 0:
        advice = (
            "벡터 DB에서 관련 문서를 찾지 못했습니다. "
            "`web_search_agent`를 호출해 최신 공식 문서 및 신뢰할 수 있는 웹 자료를 수집·적재할 것을 권장합니다."
        )
    elif newly_added_count == 0 and len(docs) < 3:
        advice = (
            f"신규 문서가 추가되지 않았고 누적 문서({len(docs)}건)가 부족합니다. "
            "`web_search_agent`로 추가 보완 검색을 권장합니다."
        )
    else:
        sample_titles = [
            str((d.metadata or {}).get("title") or (d.metadata or {}).get("source") or "문서")
            for d in docs[-5:]
        ]
        advice = (
            f"신규 {newly_added_count}건 확보(누적 {len(docs)}건). "
            f"주요 출처: {', '.join(sample_titles)}. "
            "충분한 근거와 실제 URL이 확보되었다면 `content_strategist`로 목차 작성/수정을 진행하고, "
            "특정 세부 주제 근거가 부족하면 `web_search_agent`로 보완하세요."
        )

    new_message = AIMessage(
        content=(
            f"[VECTOR SEARCH AGENT]\n"
            f"- 실행 쿼리: {', '.join(executed_queries)}\n"
            f"- 신규 추가 문서: {newly_added_count}건 / 누적 문서: {len(docs)}건\n"
            f"- Business Analyst 전달 조언: {advice}"
        )
    )

    return {
        "messages": [new_message],
        "task_history": task_history,
        "references": {"queries": queries, "docs": docs},
    }


def web_search_agent(state: State) -> dict:
    """
    [Node 4] web_search_agent (보완 웹 검색 -> Chroma 적재 -> vector_search_agent 작업 위임)
    """
    task_history = _clone_tasks(state.get("task_history"))
    current_task = _validate_current_task(task_history, "web_search_agent")

    llm = get_llm()
    messages = state.get("messages", []) or []
    outline = get_outline(CURRENT_PATH)
    references = state.get("references") or {"queries": [], "docs": []}

    llm_with_tools = llm.bind_tools([web_search])
    search_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 Web Search Agent입니다. 벡터 DB에 부족한 최신 정보와 실제 페이지 URL을 확보하기 위해 "
                "`web_search` 도구를 1~2회 호출하세요. 구체적이고 검색 정확도가 높은 쿼리를 작성하세요.",
            ),
            (
                "human",
                "## 할당된 작업\n{task_desc}\n\n"
                "## 현재 목차\n{outline}\n\n"
                "## 기존 참고자료 현황\n{references}\n\n"
                "## 최근 대화\n{history}",
            ),
        ]
    )

    ai_plan = (search_prompt | llm_with_tools).invoke(
        {
            "task_desc": current_task.description,
            "outline": outline,
            "references": _format_references(references, max_docs=5),
            "history": _format_messages(messages, max_items=6),
        }
    )

    tool_calls = getattr(ai_plan, "tool_calls", None) or []
    if not tool_calls:
        tool_calls = [{"name": "web_search", "args": {"query": current_task.description}}]

    searched_queries: List[str] = []
    indexed_chunks_total = 0
    saved_json_paths: List[str] = []
    errors: List[str] = []

    for tc in tool_calls:
        args = dict(tc.get("args") or {})
        q = str(args.get("query") or current_task.description).strip()
        if not q:
            continue
        searched_queries.append(q)
        try:
            json_path = web_search.invoke({"query": q})
            saved_json_paths.append(str(json_path))
            chunks = add_web_pages_json_to_chroma(json_path)
            indexed_chunks_total += len(chunks)
        except Exception as exc:
            logger.warning("web_search_agent 실행 오류 (query=%s): %s", q, exc)
            errors.append(f"{q}: {exc}")

    # 현재 web_search_agent 작업 완료 처리
    current_task.done = True
    current_task.done_at = _now_str()

    # 적재된 웹 문서를 벡터 DB에서 즉시 조회하도록 vector_search_agent용 새 Task 추가
    next_vector_task = Task(
        agent="vector_search_agent",
        done=False,
        description=(
            f"방금 웹 검색({', '.join(searched_queries)})으로 Chroma DB에 적재한 "
            f"신규 문서({indexed_chunks_total} 청크)를 포함해 관련 참고자료를 조회하세요."
        ),
    )
    task_history.append(next_vector_task)

    error_note = f"\n- 주의/오류: {'; '.join(errors)}" if errors else ""
    new_message = AIMessage(
        content=(
            f"[WEB SEARCH AGENT]\n"
            f"- 웹 검색 쿼리: {', '.join(searched_queries)}\n"
            f"- 저장 JSON: {', '.join(saved_json_paths) if saved_json_paths else '없음'}\n"
            f"- Chroma DB 신규 적재 청크: {indexed_chunks_total}건"
            f"{error_note}\n"
            f"- 후속 조치: `vector_search_agent`로 적재 문서 조회를 위임합니다."
        )
    )

    return {
        "messages": [new_message],
        "task_history": task_history,
    }


def content_strategist(state: State) -> dict:
    """
    [Node 5] content_strategist (목차 기획·수정 및 시스템 프롬프트 발전)
    """
    task_history = _clone_tasks(state.get("task_history"))
    current_task = _validate_current_task(task_history, "content_strategist")

    llm = get_llm()
    user_request = state.get("user_request", "") or ""
    messages = state.get("messages", []) or []
    outline = get_outline(CURRENT_PATH)
    references = state.get("references") or {"queries": [], "docs": []}
    review_feedback = state.get("review_feedback", "") or "없음"
    prev_system_prompt = state.get("strategist_system_prompt", "") or ""
    template_md = _load_outline_template(CURRENT_PATH)

    # 기존 outline, review_feedback, user_request를 반영해 strategist_system_prompt를 점진적으로 고도화
    base_rules = (
        "당신은 최고의 IT/비즈니스 도서 및 전문 보고서 목차 기획자(Content Strategist)입니다.\n"
        "반드시 표준 목차 템플릿의 섹션 구조와 구분자(`:---OUTLINE STARTS HERE:---:`, "
        "`:---CHAPTER DIVIDER---:`, `-----: DONE :-----`)를 정확히 준수하여 목차를 작성하세요.\n\n"
        "[필수 인용 및 URL 검증 지침]\n"
        "1. `example.com` 같은 더미 URL, 가짜 URL, 추측성 URL을 절대 작성하지 마세요.\n"
        "2. 도메인 루트만 적힌 대표 URL(예: `https://docs.python.org/`, `https://langchain.com`)은 금지하며, "
        "반드시 `references`에 실제로 존재하는 구체적인 전체 페이지 URL만 인용하세요.\n"
        "3. `references`에 실제 페이지 URL이 없는 섹션에는 임의 URL을 지어내지 말고 "
        "'추가 참고자료 확보 필요'로 정직하게 표기하세요.\n"
        "4. 종료 구분자 `-----: DONE :-----` 하단에 반드시 `## 6. 목차 작성 후기`를 작성해 "
        "요구사항 반영 여부와 개선점을 자가 진단하세요."
    )

    if prev_system_prompt:
        evolved_system_prompt = (
            f"{prev_system_prompt}\n\n"
            f"[누적 고도화 지침 ({_now_str()})]\n"
            f"- 반영할 사용자 요구사항: {user_request}\n"
            f"- 반드시 해소할 리뷰어 피드백: {review_feedback}\n"
            f"- 이전 목차 대비 개선 및 더미/대표 URL 완전 제거 원칙을 엄격히 적용할 것."
        )
        # 프롬프트 무한 비대화 방지
        if len(evolved_system_prompt) > 6000:
            evolved_system_prompt = (
                f"{base_rules}\n\n"
                f"[최신 고도화 지침 ({_now_str()})]\n"
                f"- 사용자 요구사항: {user_request}\n"
                f"- 핵심 리뷰 피드백 반영: {review_feedback[:2000]}"
            )
    else:
        evolved_system_prompt = (
            f"{base_rules}\n\n"
            f"[초기 기획 지침 ({_now_str()})]\n"
            f"- 사용자 요구사항: {user_request}\n"
            f"- 리뷰어 피드백: {review_feedback}"
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{strategist_system_prompt}"),
            (
                "human",
                "## 표준 목차 템플릿 (outline_template.md)\n{template}\n\n"
                "## 할당된 작업 지시\n{task_desc}\n\n"
                "## 사용자 요구사항(user_request)\n{user_request}\n\n"
                "## 기존 목차(previous_outline)\n{outline}\n\n"
                "## 참고자료(references — 실제 URL만 인용할 것)\n{references}\n\n"
                "## 리뷰어 피드백(review_feedback)\n{review_feedback}\n\n"
                "## 최근 대화 이력\n{history}\n\n"
                "위 정보를 모두 반영하여 완성도 높은 한국어 목차 전문을 작성하세요.",
            ),
        ]
    )

    chain = prompt | llm
    inputs = {
        "strategist_system_prompt": evolved_system_prompt,
        "template": template_md,
        "task_desc": current_task.description,
        "user_request": user_request,
        "outline": outline,
        "references": _format_references(references),
        "review_feedback": review_feedback,
        "history": _format_messages(messages, max_items=8),
    }

    chunks: List[str] = []
    for chunk in chain.stream(inputs):
        chunks.append(_extract_text(getattr(chunk, "content", chunk)))
    gathered = "".join(chunks).strip()

    # 목차 저장 (data/outline.md & outputs/outline.md)
    save_outline(CURRENT_PATH, gathered)

    # '-----: DONE :-----' 이후 후기 추출
    done_marker = "-----: DONE :-----"
    if done_marker in gathered:
        afterword = gathered.split(done_marker, 1)[1].strip()
    else:
        afterword = "목차 작성을 완료했습니다. (표준 종료 구분자 이후 별도 후기 섹션 요약)"

    current_task.done = True
    current_task.done_at = _now_str()

    new_message = AIMessage(
        content=(
            f"[Content Strategist]\n"
            f"목차를 작성/갱신하여 `data/outline.md` 및 `outputs/outline.md`에 저장했습니다.\n\n"
            f"[목차 작성 후기]\n{afterword}"
        )
    )

    return {
        "messages": [new_message],
        "task_history": task_history,
        "strategist_system_prompt": evolved_system_prompt,
    }


def outline_reviewer(state: State) -> dict:
    """
    [Node 6] outline_reviewer (목차 품질·근거·URL 8대 기준 자체 검수)
    """
    llm = get_llm()
    user_request = state.get("user_request", "") or ""
    references = state.get("references") or {"queries": [], "docs": []}
    outline = get_outline(CURRENT_PATH)
    messages = state.get("messages", []) or []

    reviewer_system_prompt = (
        "당신은 출판 기획 품질 관리 및 팩트체크를 담당하는 엄격한 Outline Reviewer입니다.\n"
        "제출된 목차(`outline`)를 아래 8가지 기준으로 철저히 검토하고 문제점을 구체적으로 지적하세요.\n\n"
        "1. `outline`이 사용자의 요구사항을 충족시키는지 여부\n"
        "2. `outline`의 논리적인 흐름이 적절한지 여부\n"
        "3. 근거에 기반하지 않은 내용이 있는지 여부\n"
        "4. 주어진 참고자료(`references`)를 충분히 활용했는지 여부\n"
        "5. 참고자료가 충분한지, 혹은 잘못된 참고자료가 있는지 여부\n"
        "6. `example.com` 같은 더미 URL이 있는지 여부\n"
        "7. 실제 페이지 URL이 아닌 대표 URL로 되어 있는 경우 삭제해야 함 (어떤 URL이 삭제되어야 하는지 명시)\n"
        "8. 기타 리뷰 사항\n\n"
        "반드시 아래 출력 형식을 정확히 지키세요:\n"
        "분석결과:\n"
        "(1~8번 항목별 구체적 검수 결과와 삭제/수정 대상 명시)\n\n"
        "제안사항:\n"
        "(`vector_search_agent`, `communicator` 중 어떤 agent를 호출할지 명확히 지정하고 이유를 설명하세요. "
        "추가 자료 검색이 필요하면 `vector_search_agent`, 검수를 통과해 사용자에게 보고 및 최종 승인을 요청할 "
        "수준이면 `communicator`를 제안하세요. 목차 수정이 필요하면 구체적 수정 지시도 함께 적으세요.)"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", reviewer_system_prompt),
            (
                "human",
                "## 사용자 요구사항(user_request)\n{user_request}\n\n"
                "## 참고자료(references)\n{references}\n\n"
                "## 검수 대상 목차(outline)\n{outline}\n\n"
                "## 최근 대화 이력(messages)\n{messages}",
            ),
        ]
    )

    response = (prompt | llm).invoke(
        {
            "user_request": user_request,
            "references": _format_references(references),
            "outline": outline,
            "messages": _format_messages(messages, max_items=8),
        }
    )

    review_feedback = _extract_text(response.content).strip()
    new_message = AIMessage(content=f"[Outline Reviewer]\n{review_feedback}")

    return {
        "messages": [new_message],
        "review_feedback": review_feedback,
    }


def communicator(state: State) -> dict:
    """
    [Node 7] communicator (사용자 소통 · supervisor_call_count 리셋 · 최종 승인 판별)
    """
    task_history = _clone_tasks(state.get("task_history"))
    current_task = _validate_current_task(task_history, "communicator")

    llm = get_llm()
    messages = state.get("messages", []) or []
    outline = get_outline(CURRENT_PATH)
    ai_recommendation = state.get("ai_recommendation", "") or ""
    latest_human = _get_latest_human_message(messages)

    is_approved = _detect_user_approval(
        latest_human,
        bool(state.get("is_approved", False)),
        outline,
    )

    if is_approved:
        system_prompt = (
            "당신은 사용자와 AI 목차 기획 팀을 잇는 Communicator입니다.\n"
            "사용자가 최종 목차를 승인(`is_approved = True`)했습니다.\n"
            "최종 목차가 확정 저장되었음을 간결하고 정중하게 안내하고, "
            "즉시 `book_proposal_generator`가 출판사 투고용 출간 기획서와 저자용 장편 집필 명세서를 "
            "자동 생성한다는 사실을 알려주세요."
        )
    else:
        system_prompt = (
            "당신은 사용자와 AI 목차 기획 팀을 잇는 Communicator입니다.\n"
            "현재까지의 진행상황, 작성/수정된 목차의 핵심 요약, 리뷰 검수 결과, 그리고 "
            "`ai_recommendation`을 포함해 사용자에게 명료하게 보고하세요.\n"
            "마지막에는 사용자가 수정 피드백을 입력하거나 [최종 목차 승인]을 진행할 수 있도록 안내하세요."
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "## 할당된 작업 지시\n{task_desc}\n\n"
                "## AI 팀 추천안(ai_recommendation)\n{ai_recommendation}\n\n"
                "## 현재 목차(outline)\n{outline}\n\n"
                "## 최근 대화 및 에이전트 작업 로그\n{messages}",
            ),
        ]
    )

    chain = prompt | llm
    chunks: List[str] = []
    for chunk in chain.stream(
        {
            "task_desc": current_task.description,
            "ai_recommendation": ai_recommendation,
            "outline": outline,
            "messages": _format_messages(messages, max_items=10),
        }
    ):
        chunks.append(_extract_text(getattr(chunk, "content", chunk)))
    report_text = "".join(chunks).strip()

    current_task.done = True
    current_task.done_at = _now_str()

    new_message = AIMessage(content=f"[Communicator]\n{report_text}")
    updates: Dict[str, Any] = {
        "messages": [new_message],
        "task_history": task_history,
        "supervisor_call_count": 0,
        "is_approved": is_approved,
    }

    if is_approved:
        if outline and outline != DEFAULT_EMPTY_OUTLINE:
            save_outline(CURRENT_PATH, outline)
        save_state(CURRENT_PATH, _merge_state_for_save(state, updates))

    return updates


def book_proposal_generator(state: State) -> dict:
    """
    [Node 8] book_proposal_generator (출간 기획서 및 장편 집필 명세서 자동 생성)
    communicator에서 is_approved == True 확정 직후 자동 실행됩니다.
    """
    llm = get_llm()
    user_request = state.get("user_request", "") or ""
    outline = get_outline(CURRENT_PATH)
    references = state.get("references") or {"queries": [], "docs": []}
    messages = state.get("messages", []) or []

    system_prompt = (
        "당신은 베스트셀러 IT/비즈니스 전문 출판사의 수석 편집자이자 집필 아키텍트입니다.\n"
        "사용자가 최종 승인한 목차(`outline.md`), 요구사항(`user_request`), 참고자료(`references`)를 바탕으로 "
        "출판사에 바로 투고할 수 있는 수준의 **출간 기획서**와 저자가 즉시 집필에 착수할 수 있는 "
        "**장편 집필 명세서**를 하나의 체계적인 한국어 마크다운 문서로 작성하세요.\n\n"
        "반드시 아래 두 파트를 모두 상세하게 포함해야 합니다:\n\n"
        "# Part 1. 출판사 투고용 출간 기획서 (Book Proposal)\n"
        "1. **가제 및 부제 제안**: 메인 가제, Hook 부제, 대안 제목 2~3개\n"
        "2. **기획 의도**: 출간 배경, 시장의 빈틈, 독자가 얻게 될 핵심 가치\n"
        "3. **타겟 독자 분석**:\n"
        "   - 핵심 독자층 (1순위 대상, 선수 지식, 직면한 페인포인트)\n"
        "   - 확장 독자층 (2순위 대상, 활용 시나리오)\n"
        "4. **경쟁 도서 비교표**: 반드시 Markdown 표(`| 도서명 | 핵심 강점 | 한계점 | 본서 차별화 포인트 |`) 형식으로 3~4권 비교\n\n"
        "# Part 2. 저자용 장편 집필 명세서 (Writing Specification)\n"
        "- 확정 목차의 **모든 장(Chapter)**에 대해 아래 4가지 항목을 빠짐없이 작성하세요:\n"
        "  - **예상 페이지 수** (예: 약 55p — 전체 총 예상 분량 요약표 포함)\n"
        "  - **핵심 메시지** (독자가 해당 장을 마친 후 반드시 기억해야 할 핵심 통찰)\n"
        "  - **필요한 도표 / 코드 예제 목록** (구체적 아키텍처 다이어그램, 시퀀스 도표, 실행 가능한 코드 예제 목록)\n"
        "  - **집필 시 주의사항** (기술 버전 주의, 난이도 조절, 오해 방지 포인트 등)"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "## 사용자 요구사항(user_request)\n{user_request}\n\n"
                "## 최종 확정 목차(outline.md)\n{outline}\n\n"
                "## 참고자료(references)\n{references}\n\n"
                "## 최근 협업 맥락\n{messages}",
            ),
        ]
    )

    response = (prompt | llm).invoke(
        {
            "user_request": user_request,
            "outline": outline,
            "references": _format_references(references),
            "messages": _format_messages(messages, max_items=6),
        }
    )

    proposal_text = _extract_text(response.content).strip()

    # 산출물 저장 및 동기화
    save_book_proposal(CURRENT_PATH, proposal_text)
    if outline and outline != DEFAULT_EMPTY_OUTLINE:
        save_outline(CURRENT_PATH, outline)

    new_message = AIMessage(
        content=(
            "[Book Proposal Generator]\n"
            "최종 승인된 목차를 바탕으로 출판사 투고용 출간 기획서(Part 1)와 "
            "저자용 장편 집필 명세서(Part 2)를 생성했습니다.\n"
            "- 저장 경로: `outputs/book_proposal.md`, `outputs/outline.md`, `data/state.json`"
        )
    )

    updates = {
        "messages": [new_message],
        "book_proposal": proposal_text,
    }
    save_state(CURRENT_PATH, _merge_state_for_save(state, updates))
    return updates


# ==============================================================================
# 4. 조건부 분기 라우터 및 그래프 컴파일
# ==============================================================================
def supervisor_router(state: State) -> str:
    """조건부 분기 1: supervisor 이후 task_history[-1].agent로 4갈래 라우팅."""
    task_history = state.get("task_history") or []
    if not task_history:
        return "communicator"
    return task_history[-1].agent


def approval_router(state: State) -> str:
    """조건부 분기 2: communicator 이후 is_approved 여부에 따라 book_proposal_generator 또는 END."""
    if state.get("is_approved"):
        return "book_proposal_generator"
    return "END"


def _create_checkpointer() -> MemorySaver:
    """Task 모델의 msgpack 체크포인트 역직렬화를 허용하는 MemorySaver를 생성합니다."""
    try:
        serde = JsonPlusSerializer(allowed_msgpack_modules=[("models", "Task")])
        return MemorySaver(serde=serde)
    except TypeError:
        return MemorySaver()


def build_graph(checkpointer: Optional[MemorySaver] = None):
    """8-노드 협업 목차 작성 및 출간 기획서 생성 StateGraph를 구성하고 컴파일합니다."""
    builder = StateGraph(State)

    # 8개 노드 등록
    builder.add_node("business_analyst", business_analyst)
    builder.add_node("supervisor", supervisor)
    builder.add_node("vector_search_agent", vector_search_agent)
    builder.add_node("web_search_agent", web_search_agent)
    builder.add_node("content_strategist", content_strategist)
    builder.add_node("outline_reviewer", outline_reviewer)
    builder.add_node("communicator", communicator)
    builder.add_node("book_proposal_generator", book_proposal_generator)

    # 고정 엣지 연결
    builder.add_edge(START, "business_analyst")
    builder.add_edge("business_analyst", "supervisor")
    builder.add_edge("content_strategist", "outline_reviewer")
    builder.add_edge("outline_reviewer", "business_analyst")
    builder.add_edge("web_search_agent", "vector_search_agent")
    builder.add_edge("vector_search_agent", "business_analyst")
    builder.add_edge("book_proposal_generator", END)

    # 조건부 분기 1: supervisor_router
    builder.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "content_strategist": "content_strategist",
            "communicator": "communicator",
            "vector_search_agent": "vector_search_agent",
            "web_search_agent": "web_search_agent",
        },
    )

    # 조건부 분기 2: approval_router
    builder.add_conditional_edges(
        "communicator",
        approval_router,
        {
            "book_proposal_generator": "book_proposal_generator",
            "END": END,
        },
    )

    memory = checkpointer or _create_checkpointer()
    return builder.compile(checkpointer=memory)


def get_graph_schema() -> dict:
    """FastAPI `GET /graph` 및 프론트엔드 SVG 시각화용 8-노드 그래프 스키마를 반환합니다."""
    return {
        "name": "LangGraph Collaborative ToC & Book Proposal Agent",
        "node_count": 8,
        "nodes": [
            {"id": "business_analyst", "label": "business_analyst", "role": "요구사항 분석 & AI 추천", "type": "entry"},
            {"id": "supervisor", "label": "supervisor", "role": "총괄 라우팅 (호출 제한 2회)", "type": "router"},
            {"id": "vector_search_agent", "label": "vector_search_agent", "role": "Chroma 벡터 DB 검색", "type": "worker"},
            {"id": "web_search_agent", "label": "web_search_agent", "role": "Tavily 보완 웹 검색", "type": "worker"},
            {"id": "content_strategist", "label": "content_strategist", "role": "표준 템플릿 목차 설계", "type": "worker"},
            {"id": "outline_reviewer", "label": "outline_reviewer", "role": "8대 기준 자체 검수", "type": "reviewer"},
            {"id": "communicator", "label": "communicator", "role": "HITL 보고 & 승인 판별", "type": "hitl"},
            {"id": "book_proposal_generator", "label": "book_proposal_generator", "role": "출간 기획서 & 집필 명세서", "type": "generator"},
        ],
        "edges": [
            {"source": "START", "target": "business_analyst", "kind": "fixed"},
            {"source": "business_analyst", "target": "supervisor", "kind": "fixed"},
            {"source": "supervisor", "target": "vector_search_agent", "kind": "conditional", "router": "supervisor_router"},
            {"source": "supervisor", "target": "web_search_agent", "kind": "conditional", "router": "supervisor_router"},
            {"source": "supervisor", "target": "content_strategist", "kind": "conditional", "router": "supervisor_router"},
            {"source": "supervisor", "target": "communicator", "kind": "conditional", "router": "supervisor_router"},
            {"source": "web_search_agent", "target": "vector_search_agent", "kind": "fixed"},
            {"source": "vector_search_agent", "target": "business_analyst", "kind": "cyclic"},
            {"source": "content_strategist", "target": "outline_reviewer", "kind": "fixed"},
            {"source": "outline_reviewer", "target": "business_analyst", "kind": "cyclic"},
            {"source": "communicator", "target": "book_proposal_generator", "kind": "conditional", "router": "approval_router", "condition": "is_approved == True"},
            {"source": "communicator", "target": "END", "kind": "conditional", "router": "approval_router", "condition": "is_approved == False"},
            {"source": "book_proposal_generator", "target": "END", "kind": "fixed"},
        ],
    }


checkpointer = _create_checkpointer()
graph = build_graph(checkpointer=checkpointer)


def make_initial_state(user_message: str, approve: bool = False) -> dict:
    """신규 세션 첫 턴 실행을 위한 초기 상태 딕셔너리를 생성합니다."""
    return {
        "messages": [HumanMessage(content=user_message)],
        "task_history": [],
        "references": {"queries": [], "docs": []},
        "user_request": "",
        "ai_recommendation": "",
        "review_feedback": "",
        "supervisor_call_count": 0,
        "strategist_system_prompt": "",
        "is_approved": approve,
        "book_proposal": "",
    }


if __name__ == "__main__":
    print("=== LangGraph 8-노드 협업 목차 작성 & 출간 기획서 에이전트 (CLI 모드) ===")
    thread_id = f"cli_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}
    first_turn = True

    while True:
        user_input = input("\n사용자 입력 (종료: q / 최종 승인: approve): ").strip()
        if not user_input or user_input.lower() == "q":
            break

        is_approve = user_input.lower() in {"approve", "승인", "최종 목차 승인"}
        msg_text = (
            "최종 목차를 승인합니다. 출간 기획서와 집필 명세서를 생성해 주세요."
            if is_approve
            else user_input
        )

        if first_turn:
            payload = make_initial_state(msg_text, approve=is_approve)
            first_turn = False
        else:
            payload = {"messages": [HumanMessage(content=msg_text)], "is_approved": is_approve}

        for event in graph.stream(payload, config=config, stream_mode="updates"):
            for node_name, node_out in event.items():
                print(f"\n--- [{node_name}] 실행 완료 ---")
                for m in node_out.get("messages", []):
                    print(_extract_text(getattr(m, "content", m))[:600])

        snapshot = graph.get_state(config)
        if snapshot.values.get("is_approved") and snapshot.values.get("book_proposal"):
            print("\n✅ 최종 목차 승인 및 출간 기획서 생성 완료! outputs/book_proposal.md를 확인하세요.")
            break
