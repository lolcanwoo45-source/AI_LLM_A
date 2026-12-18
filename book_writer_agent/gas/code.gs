/**
 * ============================================================================
 * 파일명: gas/code.gs
 * 역할: LangGraph ToC Studio — Google Apps Script 웹 앱 컨트롤러 & Cloud Run 브릿지
 * 연동 대상: FastAPI (main.py) on Google Cloud Run
 *   - GET  /health
 *   - GET  /graph
 *   - POST /rag/ingest
 *   - GET  /rag/chunks
 *   - POST /chat
 *   - GET  /state/{thread_id}
 * ============================================================================
 */

const PROP_CLOUD_RUN_URL = 'CLOUD_RUN_URL';
// Cloud Run 배포 완료 후 자동 동기화된 기본 서비스 URL (Script Properties가 우선 적용됩니다.)
const DEFAULT_CLOUD_RUN_URL = 'https://book-writer-agent-jxnhup4waa-uc.a.run.app';

/**
 * 웹 앱 진입점 (GET 요청 시 Stitch 기반 index.html 대시보드 서빙)
 */
function doGet(e) {
  return HtmlService.createTemplateFromFile('index')
    .evaluate()
    .setTitle('LangGraph ToC Studio — 협업형 목차 작성 및 출간 기획서 생성 대시보드')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL)
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

/**
 * 선택적 웹훅 엔드포인트 (Cloud Run 배포 완료 후 URL 자동 동기화용)
 */
function doPost(e) {
  try {
    const body = JSON.parse((e && e.postData && e.postData.contents) || '{}');
    const rawUrl = body.serviceUrl || body.cloud_run_url || body.service_url || body.url;
    if (rawUrl) {
      const targetUrl = String(rawUrl).trim().replace(/\/+$/, '');
      const props = PropertiesService.getScriptProperties();
      props.setProperty(PROP_CLOUD_RUN_URL, targetUrl);
      props.setProperty('SERVICE_URL', targetUrl);
      if (body.serviceName) {
        props.setProperty('SERVICE_NAME', String(body.serviceName).trim());
      }
      return ContentService.createTextOutput(
        JSON.stringify({
          status: 'ok',
          serviceName: body.serviceName || 'book-writer-agent',
          serviceUrl: targetUrl,
          cloud_run_url: targetUrl
        })
      ).setMimeType(ContentService.MimeType.JSON);
    }
    return ContentService.createTextOutput(
      JSON.stringify({ status: 'error', message: 'serviceUrl 또는 url 파라미터가 없습니다.' })
    ).setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(
      JSON.stringify({ status: 'error', message: err.message })
    ).setMimeType(ContentService.MimeType.JSON);
  }
}

function getCloudRunBaseUrl_() {
  const props = PropertiesService.getScriptProperties();
  const saved = (props.getProperty(PROP_CLOUD_RUN_URL) || DEFAULT_CLOUD_RUN_URL || '').trim();
  return saved.replace(/\/+$/, '');
}

function isLocalAddress_(url) {
  if (!url) return false;
  return /^https?:\/\/(localhost|127\.0\.0\.1|0\.0\.0\.0)(:\d+)?(\/|$)/i.test(url.trim());
}

/**
 * Cloud Run 서버 URL을 Script Properties에 저장합니다.
 */
function saveCloudRunUrl(cloudRunUrl) {
  const cleaned = String(cloudRunUrl || '').trim().replace(/\/+$/, '');
  PropertiesService.getScriptProperties().setProperty(PROP_CLOUD_RUN_URL, cleaned);
  return checkHealth();
}

/**
 * 현재 저장된 서버 설정을 반환합니다.
 */
function getServerConfig() {
  const baseUrl = getCloudRunBaseUrl_();
  return {
    cloudRunUrl: baseUrl,
    isLocal: isLocalAddress_(baseUrl)
  };
}

/**
 * 공통 UrlFetchApp JSON 요청 래퍼
 */
function requestCloudRun_(path, method, payloadObj) {
  const baseUrl = getCloudRunBaseUrl_();
  if (!baseUrl) {
    return {
      ok: false,
      status: 'CONFIG_REQUIRED',
      cloudRunUrl: '',
      message: 'Script Properties에 CLOUD_RUN_URL이 설정되지 않았습니다. 상단 연결 배지를 눌러 서버 URL을 저장하세요.'
    };
  }

  if (isLocalAddress_(baseUrl)) {
    return {
      ok: false,
      status: 'LOCALHOST_DIRECT_MODE',
      cloudRunUrl: baseUrl,
      message: '로컬호스트 주소 감지: 브라우저 직접 호출 모드로 전환합니다.'
    };
  }

  const options = {
    method: method || 'get',
    muteHttpExceptions: true,
    headers: {
      Accept: 'application/json'
    }
  };

  if (payloadObj !== undefined && payloadObj !== null) {
    options.contentType = 'application/json';
    options.payload = JSON.stringify(payloadObj);
  }

  try {
    const response = UrlFetchApp.fetch(baseUrl + path, options);
    const httpCode = response.getResponseCode();
    const rawText = response.getContentText() || '{}';
    let parsed = {};
    try {
      parsed = JSON.parse(rawText);
    } catch (parseErr) {
      parsed = { raw: rawText };
    }

    if (httpCode >= 200 && httpCode < 300) {
      return {
        ok: true,
        status: 'ONLINE',
        httpCode: httpCode,
        cloudRunUrl: baseUrl,
        data: parsed
      };
    }

    return {
      ok: false,
      status: 'HTTP_ERROR',
      httpCode: httpCode,
      cloudRunUrl: baseUrl,
      message: parsed.detail || parsed.message || ('서버 오류 응답 (HTTP ' + httpCode + ')'),
      data: parsed
    };
  } catch (err) {
    return {
      ok: false,
      status: 'NETWORK_ERROR',
      cloudRunUrl: baseUrl,
      message: 'Cloud Run 서버 통신 실패: ' + err.message
    };
  }
}

/**
 * 1. GET /health — 서버 연결 상태 확인
 */
function checkHealth() {
  return requestCloudRun_('/health', 'get');
}

/**
 * 2. GET /graph — 8-노드 LangGraph 그래프 스키마 조회
 */
function getGraphSchema() {
  return requestCloudRun_('/graph', 'get');
}

/**
 * 3. POST /rag/ingest — 외부 URL 또는 참고 텍스트를 Chroma DB에 적재
 * @param {Object} payload - { url, text, title, chunk_size, chunk_overlap }
 */
function ingestRagDocument(payload) {
  return requestCloudRun_('/rag/ingest', 'post', payload || {});
}

/**
 * 4. GET /rag/chunks — 적재 문서 수, 청크 수, 임베딩 차원, 청크 목록 조회
 * @param {number} limit
 */
function getRagChunks(limit) {
  const safeLimit = Number(limit) > 0 ? Number(limit) : 30;
  return requestCloudRun_('/rag/chunks?limit=' + encodeURIComponent(String(safeLimit)), 'get');
}

/**
 * 5. POST /chat — LangGraph 에이전트 1턴 실행 또는 최종 목차 승인(approve=true)
 * @param {Object} payload - { thread_id, message, approve }
 */
function sendChatMessage(payload) {
  const body = {
    thread_id: String((payload && payload.thread_id) || 'toc_default'),
    message: String((payload && payload.message) || ''),
    approve: Boolean(payload && payload.approve)
  };
  return requestCloudRun_('/chat', 'post', body);
}

/**
 * 6. GET /state/{thread_id} — 특정 세션 상태 조회
 * @param {string} threadId
 */
function getSessionState(threadId) {
  const safeId = encodeURIComponent(String(threadId || 'toc_default'));
  return requestCloudRun_('/state/' + safeId, 'get');
}
