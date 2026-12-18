# LangGraph ToC Studio — 협업형 목차 작성 및 출간 기획서 생성 에이전트

Google Gemini API(`ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings`) + FastAPI(Google Cloud Run) + Google Apps Script(GAS) 기반의 **8-노드 Human-in-the-Loop 협업 목차 작성 및 출간 기획서 생성 시스템**입니다. (UI 디자인: Stitch Project `6632865330563883763`)

## 1. 프로젝트 디렉토리 구조

```text
book_writer_agent/
├── templates/
│   └── outline_template.md       # 표준 목차 마크다운 템플릿 (구분자 포함)
├── gas/
│   ├── appsscript.json           # GAS 웹 앱 매니페스트
│   ├── code.gs                   # GAS ↔ Cloud Run UrlFetchApp 브릿지 컨트롤러
│   └── index.html                # Stitch(6632865330563883763) 기반 4-컴포넌트 대시보드
├── models.py                     # Task, BusinessAnalysisResult Pydantic 모델
├── utils.py                      # 상태/목차/출간 기획서 파일 영속화 유틸리티
├── tools.py                      # Chroma 벡터 DB + Tavily 웹 검색 도구
├── book_writer.py                # 8-노드 LangGraph StateGraph 및 MemorySaver
├── main.py                       # FastAPI 서버 (CORS, /health, /graph, /rag/*, /chat, /state/*)
├── requirements.txt              # Python 의존성 목록
├── Dockerfile                    # Google Cloud Run 배포용 컨테이너 이미지
├── .dockerignore
└── .env.example
```

## 2. Google Cloud Run 배포 (`gcloud run deploy`)

```bash
gcloud run deploy book-writer-agent \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300 \
  --set-env-vars "GOOGLE_API_KEY=${GOOGLE_API_KEY},GEMINI_API_KEY=${GEMINI_API_KEY},GEMINI_MODEL=gemini-3.5-flash-lite,GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001"
```
