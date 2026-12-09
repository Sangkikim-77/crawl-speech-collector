class CrawlSpeechError(Exception):
    pass

# ── Crawler ───────────────────────────────────────────────────────
class ChannelUnreachableError(CrawlSpeechError):
    pass

class YouTubeQuotaExceededError(CrawlSpeechError):
    """YouTube Data API 일일 쿼터 초과 — 채널 문제가 아니라 프로젝트 전체
    쿼터 문제라 ChannelUnreachableError와 분리(재시도/격리 정책이 다름).
    매일 PT 자정 자동 리셋되는 임시 상태 — 호출부는 이 경우 레거시
    yt-dlp 스크래핑으로 폴백한다."""
    pass

class DownloadFailedError(CrawlSpeechError):
    pass

class RateLimitError(CrawlSpeechError):
    def __init__(self, message: str = "", retry_after: int = 60):
        super().__init__(message or f"Rate limited. Retry after {retry_after}s")
        self.retry_after = retry_after

# ── Processor ─────────────────────────────────────────────────────
class ProcessorError(CrawlSpeechError):
    pass

class DiarizationError(ProcessorError):
    pass

class SliceError(ProcessorError):
    pass

class ArtifactDetectedError(ProcessorError):
    pass

class NormalizeError(ProcessorError):
    pass

class TranscribeError(ProcessorError):
    pass

# ── State Manager ─────────────────────────────────────────────────
class StateManagerError(CrawlSpeechError):
    pass

class DBConnectionError(StateManagerError):
    pass

class DBPoolTimeoutError(StateManagerError):
    pass

# ── NAS ───────────────────────────────────────────────────────────
class NASFullError(CrawlSpeechError):
    pass
