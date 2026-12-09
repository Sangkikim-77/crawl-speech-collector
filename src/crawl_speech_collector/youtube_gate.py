"""유튜브 세션 단위 rate-limit 쿨다운 게이트 (2026-08-22).

cli.py(다운로드)와 crawler/channel_discovery.py(에피소드 목록/라이선스감지/키워드
검색)가 각자 독립적으로 유튜브에 요청을 보내는데, 세션 rate-limit은 계정 단위로
걸리므로 어느 쪽이 걸었든 둘 다 즉시 멈춰야 한다 — 순환 import(cli.py가
channel_discovery.py를 import)를 피하기 위해 게이트를 이 공용 모듈로 분리했다.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
import time


class YoutubeCooldownGate:
    """유튜브가 세션 단위로 rate-limit을 걸면(실측 2026-08-22: 8워커 병렬로
    15~20분 돌리자 "세션 최대 1시간 제한" 발생) 워커 하나만 멈추는 게
    아니라 전체 유튜브 트래픽(다운로드 + 디스커버리 검색/목록조회)을
    일시 정지시켜야 한다."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0

    def trigger(self, seconds: float) -> None:
        with self._lock:
            self._until = max(self._until, time.monotonic() + seconds)

    def active(self) -> bool:
        with self._lock:
            return time.monotonic() < self._until

    def remaining_sec(self) -> float:
        with self._lock:
            return max(0.0, self._until - time.monotonic())


youtube_cooldown = YoutubeCooldownGate()


def is_youtube_url(url: str) -> bool:
    return "youtube.com" in url or "youtu.be" in url


# 실측(2026-08-22): max_parallel=8 전체 워커가 팟캐스트/라디오까지 섞여서
# 돌아가는데, 그중 유튜브만 몰릴 때 세션 rate-limit(위 게이트 참고)을
# 유발한 것으로 추정 — 유튜브 동시 다운로드만 별도로 낮춰 예방한다
# (팟캐스트/라디오는 이 세마포어와 무관, max_parallel 그대로 8 유지).
# 2026-08-23: 3에서 4로 상향 실험 — 정확한 안전 상한을 실측한 적은 없어
# 33%만 늘려 리스크를 제한. 로그에 "세션 rate-limit 발동"이 다시 나오면
# 즉시 3으로 되돌릴 것.
YOUTUBE_MAX_CONCURRENT = 4

# 자리가 없을 때 워커를 무한정 묶어두지 않기 위한 대기 한도(초) — 이만큼
# 기다려도 자리가 안 나면 이번 건은 포기하고 워커를 바로 풀어준다.
YOUTUBE_SEMAPHORE_WAIT_SEC = 15

youtube_semaphore = threading.Semaphore(YOUTUBE_MAX_CONCURRENT)


def youtube_slot_available() -> bool:
    """유튜브 동시 다운로드 자리가 지금 순간 하나라도 비어있는지 즉시 확인
    (non-blocking peek — 확보 후 바로 반환).

    실측(2026-08-23): 슬롯 3개를 긴 채널(에피소드 20개 연속) 워커들이
    거의 사이클 내내 붙잡고 있어서, 나머지 워커들이 매번 fetch_episodes()로
    에피소드 후보를 검색한 뒤에야 슬롯이 없다는 걸 알고 15초씩 기다렸다
    포기하는 낭비가 컸다(한 사이클 유튜브 "시도" 9559건 중 완료 260건).
    호출부가 이 결과로 fetch_episodes() 자체를 생략하면 그 낭비를 없앨 수
    있다. peek 이후 실제 acquire 시점에 다른 워커가 먼저 채갈 수 있는
    TOCTOU 레이스는 있지만, 최종 게이트는 여전히 crawler.py의 실제
    acquire(timeout=...)가 맡으므로 정확성에는 영향 없다 — 이건 순수
    최적화 힌트.
    """
    acquired = youtube_semaphore.acquire(blocking=False)
    if acquired:
        youtube_semaphore.release()
    return acquired


class _BotDetectedFlag:
    """"봇 감지 전엔 쿠키 안 쓰고, 한 번 감지되면 그때부터 쓴다"(2026-08-23
    결정) — 쿠키 계정을 처음부터 항상 붙이면 그 계정 자체가 먼저 세션
    rate-limit(위 YoutubeCooldownGate 참고, 실측 2026-08-22)에 걸릴 위험이
    있어, 실제 봇 감지 에러가 뜨기 전까지는 쿠키 없이 진행한다. 다운로드/
    디스커버리 어느 쪽에서 감지되든 전역으로 공유 — 프로세스 재시작 전까지
    유지(자동 만료 없음)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detected = False

    def trigger(self) -> None:
        with self._lock:
            self._detected = True

    def is_set(self) -> bool:
        with self._lock:
            return self._detected


bot_detected_flag = _BotDetectedFlag()


def is_bot_detection_error(err: str) -> bool:
    """yt-dlp가 "Sign in to confirm you're not a bot..." 류 에러를 낼 때 감지."""
    e = err.lower()
    return "sign in to confirm" in e or "not a bot" in e


@contextlib.contextmanager
def apply_cookies_if_bot_detected(ydl_opts: dict, url: str | None = None):
    """bot_detected_flag가 한 번이라도 켜졌을 때만 쿠키를 붙인다.

    url을 넘기면 유튜브 URL일 때만 붙인다 — 실측(2026-08-24): crawler.py의
    _download()는 유튜브/팟캐스트/라디오를 전부 같은 경로(yt-dlp)로
    다운로드하는데, url 체크 없이 무조건 호출하고 있어서 봇감지가 한 번
    뜨면 그 이후로는 라디오/팟캐스트 다운로드에도(전혀 무관한 도메인인데도)
    계속 유튜브 쿠키가 붙고 있었다 — 쓸모없는 임시파일 복사만 늘어나고
    라디오/팟캐스트 워커 로그에 유튜브 전용 쿠키 에러가 섞여 헷갈리게
    만들었다. channel_discovery.py의 나머지 3개 호출부는 애초에 유튜브
    전용 함수 안에서만 호출되므로 url을 안 넘겨도(None) 항상 붙는 게 맞다.

    실측(2026-08-24): 워커(최대 8개)가 전부 같은 마스터 쿠키 파일을
    ydl_opts["cookiefile"]로 직접 공유했는데, yt-dlp가 세션 쿠키 갱신 시
    이 파일을 다시 쓴다 — 여러 워커가 동시에 읽기/쓰기를 하면서 간헐적으로
    "does not look like a Netscape format cookies file" 파싱 에러가 발생했다
    (읽는 도중 다른 워커가 파일을 덮어써 일부만 읽히는 레이스로 추정).

    호출당 마스터 파일을 임시 디렉터리에 새 사본으로 떠서 그 경로만 넘긴다
    — 워커/호출마다 완전히 격리된 파일이라 동시성 문제가 구조적으로 없다.
    세션 쿠키 갱신은 이 임시 사본에만 반영되고 다음 호출은 다시 마스터에서
    새로 복사하므로, 마스터 쿠키(실제 로그인 쿠키)는 절대 훼손되지 않는다.
    컨텍스트 종료 시 임시 사본은 항상 삭제(finally)한다.
    """
    if not bot_detected_flag.is_set():
        yield
        return
    if url is not None and not is_youtube_url(url):
        yield
        return
    master = os.environ.get("YT_COOKIES_FILE", "/app/cookies.txt")
    if not os.path.isfile(master):
        yield
        return
    fd, tmp_path = tempfile.mkstemp(suffix=".txt", prefix="ytcookies_")
    os.close(fd)
    try:
        shutil.copyfile(master, tmp_path)
        ydl_opts["cookiefile"] = tmp_path
        yield
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
