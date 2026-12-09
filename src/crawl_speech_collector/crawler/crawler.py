from __future__ import annotations

import time
from pathlib import Path

from crawl_speech_collector.models import RawAudioRecord
from crawl_speech_collector.exceptions import DownloadFailedError, RateLimitError
from crawl_speech_collector.youtube_gate import (
    apply_cookies_if_bot_detected,
    bot_detected_flag,
    is_bot_detection_error,
)

MAX_RETRIES = 3
RETRY_BACKOFF_SEC = 5.0

# 유튜브가 "세션이 최대 1시간 rate-limit됨"을 알려올 때 전체 유튜브 다운로드를
# 멈춰둘 시간(초). YouTube가 말한 최댓값(1시간) 그대로 보수적으로 사용 —
# 실제로 더 일찍 풀렸는데도 기다리는 손해보다, 덜 기다려서 계속 두들기다
# 제재가 더 길어지는 손해가 훨씬 크다고 판단(2026-08-22).
YOUTUBE_SESSION_COOLDOWN_SEC = 3600


class _YdlLogger:
    """yt-dlp의 내부 debug/warning/error 메시지를 호출자의 log_fn으로 라우팅.

    ydl_opts의 quiet/noprogress는 각각 일반 상태 메시지와 진행률 바만
    끄고, ERROR 레벨 메시지는 그대로 stderr에 직접 찍어버린다 — 그러면
    타임스탬프/워커태그 없이 로그 포맷이 깨지고 여러 워커가 동시에 쓸 때
    다른 워커 로그와 뒤섞인다. log_fn(msg, tag=...)로 통일해서 라우팅한다.
    """

    def __init__(self, log_fn=None, tag: str = "") -> None:
        self._log_fn = log_fn
        self._tag = tag

    def debug(self, msg: str) -> None:
        pass  # [debug] 라인은 너무 많고 저수준이라 버림

    def warning(self, msg: str) -> None:
        pass  # 대부분 액션 불가능한 잡음(포맷 폴백 등) — 표시하지 않음

    def error(self, msg: str) -> None:
        # yt-dlp가 실제 예외를 담은 두 번째 호출 직전에 빈 문자열로 한 번
        # 더 호출하는 경우가 있어(내용 없는 "✘ " 줄만 남음) 걸러낸다.
        if self._log_fn and msg and msg.strip():
            self._log_fn(f"✘ {msg}", tag=self._tag)


def _probe_actual_duration_sec(path: str) -> float | None:
    """다운로드된 로컬 파일을 ffprobe로 직접 실측한 재생시간(초).

    실측(2026-08-28): RSS <itunes:duration> 태그/yt-dlp info['duration']은
    피드·플랫폼이 "주장"하는 메타데이터일 뿐이라 라디오 소스 jobs.duration_sec의
    38.3%가 NULL이었고, 일부(SBS 등)는 실제 파일과 수 초 어긋나 있었다 —
    다운로드가 끝난 실제 파일을 직접 재는 것만이 신뢰 가능한 값이다.
    ffprobe 미설치/타임아웃/디코드 실패 시 None을 반환해 호출자가 기존
    메타데이터 경로로 폴백할 수 있게 한다.
    """
    import subprocess

    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def _safe_dirname(name: str) -> str:
    """채널명을 폴더명으로 쓸 때 경로 구분자를 치환.

    "로빈의 역사 기록 / Robin's Historical R" 같은 국영문 병기 채널명에 포함된
    "/"를 그대로 두면 Path가 이를 디렉터리 구분자로 해석해 의도치 않게
    한 단계 더 깊은 하위 폴더가 생긴다.
    """
    return name.replace("/", "_").replace("\\", "_")


class Crawler:
    def __init__(self, raw_root: str | Path):
        """
        raw_root: NAS 원본 저장 루트 (예: /data/shared/crawled_speech/raw_source)
        """
        self.raw_root = Path(raw_root)

    def fetch_episode(self, channel_id: str, episode_url: str,
                      source_type: str = "podcast",
                      duration_hint_sec: float | None = None,
                      log_fn=None, log_tag: str = "") -> RawAudioRecord:
        """
        yt-dlp로 오디오 다운로드.
        - 원본 포맷 그대로 저장 (변환 금지 — Normalizer 단계에서 처리)
        - MP3-only 소스: format="mp3_transcoded" 플래그
        - 최대 MAX_RETRIES 재시도
        - source_type: 저장 폴더(raw_source/{source_type}/...) — 채널의 실제
          DB source_type(podcast/radio/interview)을 호출자가 전달해야 함

        Raises:
            DownloadFailedError: MAX_RETRIES 후 실패
            RateLimitError: HTTP 429 감지 시
        """
        try:
            import yt_dlp
        except ImportError as exc:
            raise DownloadFailedError(f"yt-dlp 미설치: {exc}") from exc

        out_dir = self.raw_root / source_type / _safe_dirname(channel_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        last_exc: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                return self._download(episode_url, out_dir, duration_hint_sec, log_fn, log_tag)
            except RateLimitError:
                raise
            except DownloadFailedError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFF_SEC * attempt)

        raise DownloadFailedError(
            f"{episode_url} 다운로드 실패 ({MAX_RETRIES}회 재시도): {last_exc}"
        ) from last_exc

    def _download(self, episode_url: str, out_dir: Path,
                  duration_hint_sec: float | None = None,
                  log_fn=None, log_tag: str = "") -> RawAudioRecord:
        import yt_dlp

        downloaded: dict = {}

        def _progress_hook(d: dict) -> None:
            if d["status"] in ("finished", "already_downloaded"):
                downloaded["path"] = d.get("filename") or d.get("info_dict", {}).get("filename", "")

        ydl_opts = {
            "format": "bestaudio/best",
            # %(id).100s — 일부 CDN(예: SoundCloud cf-media.sndcdn.com)의
            # 서명된 스트림 URL은 generic 추출기가 id를 Policy/Signature 쿼리
            # 전체로 채워서 파일명이 OS/NFS 한계(255바이트)를 넘어
            # "File name too long"으로 실패하는 경우가 있어 100자로 제한.
            "outtmpl": str(out_dir / "%(id).100s.%(ext)s"),
            "progress_hooks": [_progress_hook],
            "quiet": True,
            # quiet만으로는 진행률 퍼센트 라인이 안 꺼짐(별도 옵션) — 8개
            # 워커가 동시에 찍으면 한 줄로 뒤섞여 로그를 거의 못 읽게 되므로
            # 완전히 끄고, 시작/완료는 cli.py._download_until()이 깔끔하게
            # 한 줄씩 찍는다.
            "noprogress": True,
            "no_warnings": True,
            "nooverwrites": True,       # 파일 이미 있으면 재다운로드 생략
            "postprocessors": [],
            "sleep_interval": 2,
            "max_sleep_interval": 5,
            # Android 클라이언트로 봇 감지 우회
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            # socket_timeout 미설정 시 yt-dlp가 소켓에 타임아웃을 안 걸어서,
            # 서버가 연결만 받아놓고 응답을 안 주면 이 스레드가 영원히 블로킹됨 —
            # ThreadPoolExecutor의 as_completed()가 그 결과를 기다리는 구조라
            # 데몬 전체가 멈추는 원인이었다(실측: 2026-08-20 새벽 무한 대기 발생).
            "socket_timeout": 30,
            "logger": _YdlLogger(log_fn, log_tag),
        }

        # 2026-08-23: 봇 감지 전까지는 쿠키를 붙이지 않는다 — 처음부터 항상
        # 붙이면 그 쿠키 계정 자체가 먼저 세션 rate-limit에 걸릴 위험이 있어
        # (실측 2026-08-22), 실제 "Sign in to confirm you're not a bot" 에러가
        # 뜬 뒤부터만 전역으로 전환한다(youtube_gate.bot_detected_flag).
        with apply_cookies_if_bot_detected(ydl_opts, url=episode_url):
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                try:
                    info = ydl.extract_info(episode_url, download=True)
                except yt_dlp.utils.DownloadError as exc:
                    err = str(exc)
                    if is_bot_detection_error(err):
                        bot_detected_flag.trigger()
                    if "429" in err or "Too Many Requests" in err:
                        raise RateLimitError(err, retry_after=60)
                    # 실측(2026-08-22): 새 쿠키 계정 + 8워커 병렬로 15~20분 돌리자
                    # 유튜브가 "세션 자체를 최대 1시간 rate-limit" 걸어버림 —
                    # 429와 달리 개별 요청이 아니라 세션(쿠키 계정) 단위 제재라
                    # 계속 재시도하면 오히려 더 악화될 수 있다. YOUTUBE_SESSION_
                    # COOLDOWN_SEC(cli.py, 공유 쿨다운 게이트)만큼 전체 유튜브
                    # 다운로드를 일시 정지시키기 위해 RateLimitError로 승격한다.
                    if "rate-limited by YouTube" in err or "has been rate-limited" in err:
                        raise RateLimitError(err, retry_after=YOUTUBE_SESSION_COOLDOWN_SEC)
                    if "members" in err.lower() or "membership" in err.lower() or "subscriber" in err.lower():
                        raise DownloadFailedError(f"유료/멤버십 전용 콘텐츠 — 스킵: {episode_url}")
                    raise

        local_path = downloaded.get("path")
        if not local_path:
            # nooverwrites로 건너뛴 경우 — 디렉터리에서 실제 파일 탐색
            candidate = out_dir / f"{info['id']}.{info.get('ext', 'webm')}"
            existing = list(out_dir.glob(f"{info['id']}.*"))
            local_path = str(existing[0]) if existing else str(candidate)
        ext = Path(local_path).suffix.lower().lstrip(".")
        fmt = "mp3_transcoded" if ext == "mp3" else (
            "flac" if ext == "flac" else "wav" if ext == "wav" else "mp3_transcoded"
        )

        # 실제 재생시간 확인 — 다운로드가 끝난 로컬 파일을 ffprobe로 직접
        # 실측하는 게 최우선(2026-08-28 변경, LLD 참고). RSS <itunes:duration>
        # 태그나 yt-dlp의 info.duration은 피드/플랫폼이 "주장"하는 메타데이터일
        # 뿐이라 실측 결과 라디오 소스의 38.3%가 NULL이었고 일부(SBS 등)는
        # 실제 파일과 수 초 어긋나 있었다 — ffprobe 실측이 실패(파일 손상 등)할
        # 때만 RSS hint → yt-dlp 메타데이터 순으로 폴백한다.
        sample_rate = info.get("asr") or 44100
        measured_duration = _probe_actual_duration_sec(local_path)
        duration_sec = (
            measured_duration if measured_duration is not None
            else duration_hint_sec or float(info.get("duration") or 0.0)
        )

        # 샘플레이트가 낮아도 Normalizer 단계에서 어차피 16kHz mono로
        # 강제 리샘플링하므로 액션 불가능한 정보 — 로그에 남기지 않는다.

        return RawAudioRecord(
            local_path=local_path,
            sample_rate=sample_rate,
            format=fmt,
            source_url=episode_url,
            duration_sec=duration_sec,
        )
