"""에러 메시지 → 사람이 읽을 수 있는 카테고리 매핑.

cli.py의 _is_permanent_failure()/_is_permanent_channel_failure()(영구실패
판정)와 monitor의 에러 통계 패널이 이 모듈 하나를 같이 참조해, 분류 기준이
두 곳에서 어긋나지 않게 한다. 순수 표준 라이브러리만 사용 — monitor
컨테이너(Flask만 설치, yt-dlp/feedparser 없음)에서도 안전하게 import 가능.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorCategory:
    code: str
    label: str          # 모니터 표에 보일 한글 이름
    description: str    # 설명(모니터 표 2열)
    permanent: bool      # True면 재시도해도 의미 없음(failed_permanent 대상)
    patterns: tuple[str, ...]


UNKNOWN_CATEGORY = ErrorCategory(
    "UNKNOWN", "기타/미분류", "아래 어느 패턴에도 해당하지 않는 에러", False, (),
)

# 순서 중요 — 위에서부터 첫 매치를 채택한다. 메시지 하나가 여러 패턴을
# 동시에 포함할 수 있어(예: 채널 접근 실패 메시지 안에 구체적 원인 문구가
# 같이 들어있는 경우), 더 구체적인 원인을 위쪽에 둔다.
DOWNLOAD_ERROR_CATEGORIES: tuple[ErrorCategory, ...] = (
    ErrorCategory(
        "MEMBERSHIP", "멤버십/유료 전용", "채널 소유자가 유료 회원에게만 공개한 콘텐츠 — 접근 권한 자체가 없어 재시도해도 불가",
        True, ("유료/멤버십 전용 콘텐츠",),
    ),
    ErrorCategory(
        "AGE_RESTRICTED", "연령 제한", "로그인 계정이 유튜브 자체 성인(연령) 인증을 완료해야 접근 가능 — 단순 쿠키 인증만으로는 안 풀림(실측 2026-08-22, 계정에 성인 인증 필요)",
        True, ("Sign in to confirm your age", "age-restricted and only available"),
    ),
    ErrorCategory(
        "PREMIERE_NOT_STARTED", "예약 영상(프리미어) 대기", "아직 방영 시작 전인 예약(프리미어) 영상 — 에러가 아니라 방영되면 자연히 성공함",
        False, ("Premieres in",),
    ),
    ErrorCategory(
        "BOT_DETECTION", "봇 감지", "유튜브가 자동화 요청으로 의심해 로그인 확인을 요구 — 대량 요청 시 간헐적으로 발생, 대개 다음 사이클에 자연 복구됨",
        False, ("not a bot",),
    ),
    ErrorCategory(
        "RATE_LIMIT", "요청 제한(429)", "짧은 시간에 너무 많은 요청을 보내 일시적으로 차단됨",
        False, ("429", "Too Many Requests", "Rate limited"),
    ),
    ErrorCategory(
        "SSL_CERT", "SSL 인증서 오류", "서버가 중간 인증서를 보내지 않는 등 인증서 체인이 깨짐 — 사이트 설정 문제라 재시도해도 안 고쳐짐",
        True, ("CERTIFICATE_VERIFY_FAILED",),
    ),
    ErrorCategory("NOT_FOUND", "찾을 수 없음(404)", "요청한 파일/페이지가 서버에 없음", True, ("HTTP Error 404",)),
    ErrorCategory("BAD_GATEWAY", "게이트웨이 오류(502)", "서버/CDN이 응답하지 못함", True, ("HTTP Error 502",)),
    ErrorCategory("FORBIDDEN", "접근 금지(403)", "서버가 요청을 거부함(봇차단/권한만료로 추정)", True, ("HTTP Error 403",)),
    ErrorCategory(
        "UNSUPPORTED_MEDIA", "미지원 미디어 타입(415)", "서버가 요청 형식을 이상하게 처리 — 옛날 방식 생 IP 호스팅 등에서 관측됨(실측 2026-08-22, 1건)",
        False, ("HTTP Error 415",),
    ),
    ErrorCategory(
        "DNS_FAILURE", "DNS 조회 실패", "도메인 자체가 존재하지 않음",
        True, ("Name or service not known", "No address associated with hostname"),
    ),
    ErrorCategory(
        "UNSUPPORTED_URL", "지원하지 않는 URL", "죽은 링크가 무관한 페이지로 리다이렉트됐거나, 망가진 피드에 URL이 아닌 텍스트가 들어간 경우",
        True, ("Unsupported URL", "is not a valid URL"),
    ),
    ErrorCategory(
        "RANGE_NOT_SATISFIABLE", "요청 범위 오류(416)", "유튜브 SABR 스트리밍과의 호환성 문제로 추정되는 간헐적 오류(실측 2026-08-21) — 수동 재시도 시 성공하는 경우가 많음",
        False, ("HTTP Error 416",),
    ),
    ErrorCategory(
        "SERVER_ERROR", "서버 오류(500/503)", "서버가 일시적으로 과부하 상태이거나 점검 중",
        False, ("HTTP Error 500", "HTTP Error 503"),
    ),
    ErrorCategory(
        "NETWORK_ERROR", "네트워크 연결 오류", "연결 끊김/재설정/EOF 등 — 대부분 일시적이지만 같은 호스트에서 반복되면 서킷브레이커가 격리로 전환함",
        False, ("Did not get any data blocks", "Connection reset by peer",
                 "UNEXPECTED_EOF_WHILE_READING", "Connection refused"),
    ),
)

# 채널 레벨(에피소드 목록 자체를 못 가져오는 경우) 전용 — 다운로드 에러와는
# 다른 모집단(jobs가 아니라 channels.last_error)이라 별도 목록으로 관리한다.
CHANNEL_ERROR_CATEGORIES: tuple[ErrorCategory, ...] = (
    ErrorCategory(
        "CHANNEL_GONE", "채널 삭제/해지 확인됨", "플랫폼이 명시적으로 채널이 사라졌다고 알려줌 — 재시도 의미 없음(tier=99)",
        True, ("This channel does not exist", "does not have a videos tab",
                "This channel was removed", "account has been terminated",
                "playlistNotFound"),
    ),
    ErrorCategory(
        "CHANNEL_ACCESS_FAILED", "채널 접근 실패", "에피소드 목록(RSS 피드/채널 페이지) 자체를 가져오지 못함 — 호스트 장애일 수 있어 격리(tier=10) 후 재시도",
        False, ("RSS 피드 접근 실패", "채널 접근 실패"),
    ),
)


def _classify(error_text: str | None, categories: tuple[ErrorCategory, ...]) -> ErrorCategory:
    if not error_text:
        return UNKNOWN_CATEGORY
    for cat in categories:
        if any(p in error_text for p in cat.patterns):
            return cat
    return UNKNOWN_CATEGORY


def classify_download_error(error_text: str | None) -> ErrorCategory:
    return _classify(error_text, DOWNLOAD_ERROR_CATEGORIES)


def classify_channel_error(error_text: str | None) -> ErrorCategory:
    return _classify(error_text, CHANNEL_ERROR_CATEGORIES)
