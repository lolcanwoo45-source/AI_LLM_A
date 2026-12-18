"""
데이터 스키마 정의 모듈 (models.py)

LangGraph 8-노드 협업 목차 작성 및 출간 기획서 생성 에이전트에서
작업 할당(Task)과 요구사항 분석 결과(BusinessAnalysisResult)를 구조화하기 위한
Pydantic 모델을 정의합니다.
"""

from typing import Literal
from pydantic import BaseModel, Field


AgentName = Literal[
    "content_strategist",
    "communicator",
    "web_search_agent",
    "vector_search_agent",
]


class Task(BaseModel):
    """Supervisor가 하위 실행 에이전트에게 위임하는 작업 단위 모델."""

    agent: AgentName = Field(
        ...,
        description=(
            "작업을 수행할 에이전트 이름 "
            "(content_strategist, communicator, web_search_agent, vector_search_agent 중 택 1)"
        ),
    )
    done: bool = Field(default=False, description="작업 완료 여부")
    description: str = Field(..., description="에이전트가 수행해야 할 구체적인 작업 지시사항")
    done_at: str = Field(default="", description="작업 완료 시각 (YYYY-MM-DD HH:MM:SS)")

    def to_dict(self) -> dict:
        """JSON 직렬화 및 API 응답을 위한 딕셔너리 변환."""
        return {
            "agent": self.agent,
            "done": self.done,
            "description": self.description,
            "done_at": self.done_at,
        }


class BusinessAnalysisResult(BaseModel):
    """business_analyst 노드의 구조화 출력 모델."""

    user_request: str = Field(
        ...,
        description=(
            "사용자의 요구사항을 구체화한 문자열. 반드시 다음 형식을 따를 것:\n"
            "목표: OOOO\n방법: OOOO"
        ),
    )
    ai_recommendation: str = Field(
        ...,
        description="현재 상태, 목차, 참고자료, 리뷰 피드백을 종합해 AI 팀이 판단한 최적의 다음 단계 방향 및 사용자 제안 내용",
    )
