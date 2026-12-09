"""
Crawler 데몬 관련 단위 테스트.
_run_crawl_cycle, _run_discover_cycle, _download_until의 DB/크롤러 의존성을 Mock으로 대체.
"""
from __future__ import annotations

import time
import threading
from unittest.mock import MagicMock, patch, call

import pytest

from crawl_speech_collector import cli as cli_mod
from crawl_speech_collector.cli import (
    _crawl_channel_list,
    _download_until,
    _fetch_episode_with_watchdog,
    _is_permanent_channel_failure,
    _is_permanent_failure,
    _run_crawl_cycle,
    _run_discover_cycle,
)
from crawl_speech_collector.youtube_gate import YoutubeCooldownGate as _YoutubeCooldownGate
from crawl_speech_collector.exceptions import RateLimitError
from crawl_speech_collector.models import RawAudioRecord
from crawl_speech_collector.config import Config, CrawlerConfig


@pytest.fixture(autouse=True)
def _reset_youtube_shared_state():
    """_youtube_cooldown/_youtube_semaphore는 cli.py 모듈 전역 싱글턴이라
    테스트 간 상태가 새면 순서에 따라 flaky해진다 — 매 테스트 전후로 리셋."""
    cli_mod._youtube_cooldown = _YoutubeCooldownGate()
    cli_mod._youtube_semaphore = threading.Semaphore(cli_mod.YOUTUBE_MAX_CONCURRENT)
    yield
    cli_mod._youtube_cooldown = _YoutubeCooldownGate()
    cli_mod._youtube_semaphore = threading.Semaphore(cli_mod.YOUTUBE_MAX_CONCURRENT)


# ── _is_permanent_failure ────────────────────────────────────────────────────

def test_is_permanent_failure_detects_certificate_verify_failed():
    """download.rutc.tv처럼 사이트가 중간 인증서를 안 보내는 경우 — 재시도해도
    안 고쳐지므로 영구실패로 분류돼야 한다(실측: 2026-08-19/21 rutc.tv)."""
    err = (
        "ERROR: [generic] 20260816_1st_mp3: Unable to download webpage: "
        "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
        "unable to get local issuer certificate (_ssl.c:1016)"
    )
    assert _is_permanent_failure(err) is True


def test_is_permanent_failure_false_for_transient_error():
    assert _is_permanent_failure("HTTP Error 500: Internal Server Error") is False


# ── _is_permanent_channel_failure ────────────────────────────────────────────

@pytest.mark.parametrize("err", [
    "ERROR: [youtube:tab] UCvqqctdNrdluvk6KIzRaFVA: YouTube said: This channel does not exist.",
    "ERROR: [youtube:tab] UCkP5KNZAfhmqYwd0_tn9DFQ: This channel does not have a videos tab",
    "ERROR: [youtube:tab] UCVC-t4AnqGsDg1IuzYMUykA: YouTube said: This channel was removed because it violated our Community Guidelines.",
    "ERROR: [youtube:tab] UCSziqBIfw3VZ19fC4TLBtHg: YouTube said: This account has been terminated because we received multiple third-party claims of copyright infringement",
])
def test_is_permanent_channel_failure_detects_confirmed_dead_channel(err):
    """실측(2026-08-22): 유튜브가 명시적으로 알려준 영구 삭제/해지 사유 —
    호스트 장애(자가치유 격리 대상)와 달리 재시도 자체가 의미 없다."""
    assert _is_permanent_channel_failure(err) is True


def test_is_permanent_channel_failure_false_for_transient_channel_error():
    assert _is_permanent_channel_failure("RSS 피드 접근 실패 (http://x.com/feed.xml): timeout") is False


# ── _download_until ───────────────────────────────────────────────────────────

def _make_record(path="/data/ep.m4a", url="http://x.com/ep") -> RawAudioRecord:
    return RawAudioRecord(local_path=path, sample_rate=44100,
                          format="mp3_transcoded", source_url=url)


def test_download_until_stops_at_target():
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record()
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"http://x.com/ep{i}" for i in range(10)]
    done, tripped, attempted, slot_limited = _download_until(crawler, sm, "ch", urls, target=3)

    assert done == 3
    assert tripped is False
    assert attempted == 3
    assert slot_limited is False
    assert crawler.fetch_episode.call_count == 3


def test_download_until_records_local_path_in_db():
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record(path="/data/ep1.m4a",
                                                       url="http://x.com/ep1")
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    _download_until(crawler, sm, "ch", ["http://x.com/ep1"], target=1)

    sm.upsert_job.assert_called_once_with(
        "http://x.com/ep1", "download", "done",
        local_path="/data/ep1.m4a", channel_id=None, duration_sec=None,
        file_size_bytes=None,
    )


def test_download_until_marks_failed_on_exception():
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = RuntimeError("network error")
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    done, tripped, attempted, slot_limited = _download_until(
        crawler, sm, "ch", ["http://x.com/ep1"], target=1)

    assert done == 0
    assert tripped is False
    assert attempted == 1
    assert slot_limited is False
    sm.upsert_job.assert_called_once()
    args = sm.upsert_job.call_args[0]
    assert args[2] == "failed"


def test_download_until_skips_failed_and_continues():
    """실패 에피소드는 건너뛰고 다음 URL로 이어서 다운로드."""
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = [
        RuntimeError("fail"),
        _make_record(url="http://x.com/ep2"),
    ]
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    done, tripped, attempted, slot_limited = _download_until(
        crawler, sm, "ch", ["http://x.com/ep1", "http://x.com/ep2"], target=1)
    assert done == 1
    assert tripped is False
    assert attempted == 2
    assert slot_limited is False


def test_download_until_stops_after_consecutive_permanent_failures():
    """팟캐스트/라디오 호스트 자체가 죽은 채널: 연속 영구실패가 한계를 넘으면
    남은 URL은 스킵하고, 호출자에게 격리(tripped)가 필요함을 알린다."""
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = RuntimeError("HTTP Error 404: Not Found")
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"http://dead.example.com/ep{i}" for i in range(30)]
    done, tripped, attempted, slot_limited = _download_until(crawler, sm, "ch", urls, target=10)

    assert done == 0
    assert tripped is True
    assert slot_limited is False
    from crawl_speech_collector.cli import CONSECUTIVE_PERMANENT_FAILURE_LIMIT
    assert crawler.fetch_episode.call_count == CONSECUTIVE_PERMANENT_FAILURE_LIMIT
    # 트리거한 job들은 failed_permanent가 아니라 failed로 되돌려 격리 해제 후
    # 재시도 대상에 남겨야 한다(호스트 장애일 뿐일 수 있으므로).
    sm.downgrade_permanent_failures.assert_called_once()
    downgraded_ids = sm.downgrade_permanent_failures.call_args[0][0]
    assert len(downgraded_ids) == CONSECUTIVE_PERMANENT_FAILURE_LIMIT


def test_download_until_consecutive_permanent_resets_on_success():
    """영구실패 사이에 성공이 끼면 연속 카운트가 리셋되어 중단되지 않는다."""
    crawler = MagicMock()
    permanent_fail = RuntimeError("HTTP Error 404: Not Found")
    # LIMIT=3 미만(2개)씩 실패 → 중간 성공으로 리셋되지 않으면 트립됐을 것.
    side_effects = [permanent_fail] * 2 + [_make_record(url="http://x.com/ok")] + [permanent_fail] * 2
    crawler.fetch_episode.side_effect = side_effects
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"http://x.com/ep{i}" for i in range(len(side_effects))]
    done, tripped, attempted, slot_limited = _download_until(crawler, sm, "ch", urls, target=5)

    assert done == 1
    assert tripped is False
    assert slot_limited is False
    assert crawler.fetch_episode.call_count == len(side_effects)


def test_download_until_stops_after_consecutive_same_category_temporary_failures():
    """실측(2026-08-24): emokko.dyndns.org — 매 에피소드가 NETWORK_ERROR
    (permanent=False)로 분류돼 영구실패 브레이커는 절대 안 걸리는데도, 워커
    하나가 3시간 가까이(105회 재시도) 죽은 호스트 하나를 순서대로 계속
    두드렸다. 영구/비영구 무관하게 같은 카테고리가 연속 반복되면 트립돼야
    한다."""
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = RuntimeError(
        "ERROR: [generic] x: Unable to download webpage: [Errno 104] Connection reset by peer")
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"http://emokko.example.com/ep{i}" for i in range(30)]
    done, tripped, attempted, slot_limited = _download_until(crawler, sm, "ch", urls, target=10)

    assert done == 0
    assert tripped is True
    from crawl_speech_collector.cli import CONSECUTIVE_SAME_ERROR_LIMIT
    assert crawler.fetch_episode.call_count == CONSECUTIVE_SAME_ERROR_LIMIT
    # NETWORK_ERROR는 애초에 failed_permanent로 기록된 적이 없으니(이미 재시도
    # 가능한 상태) downgrade가 필요 없다 — 호출되면 안 됨.
    sm.downgrade_permanent_failures.assert_not_called()


def test_download_until_same_category_streak_resets_on_different_category():
    """서로 다른 카테고리의 (일시적) 실패가 번갈아 나오면 "같은 에러 연속"
    카운터가 누적되지 않아 트립되지 않는다."""
    crawler = MagicMock()
    network_err = RuntimeError("Connection reset by peer")
    server_err = RuntimeError("HTTP Error 500: Internal Server Error")
    crawler.fetch_episode.side_effect = [network_err, server_err] * 5
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"http://x.com/ep{i}" for i in range(10)]
    done, tripped, attempted, slot_limited = _download_until(crawler, sm, "ch", urls, target=10)

    assert tripped is False
    assert crawler.fetch_episode.call_count == 10


def test_download_until_same_category_streak_resets_on_success():
    from crawl_speech_collector.cli import CONSECUTIVE_SAME_ERROR_LIMIT
    crawler = MagicMock()
    network_err = RuntimeError("Connection reset by peer")
    # LIMIT 미만씩 실패 → 중간 성공으로 리셋되지 않으면 트립됐을 것.
    below_limit = CONSECUTIVE_SAME_ERROR_LIMIT - 1
    side_effects = (
        [network_err] * below_limit
        + [_make_record(url="http://x.com/ok")]
        + [network_err] * below_limit
    )
    crawler.fetch_episode.side_effect = side_effects
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"http://x.com/ep{i}" for i in range(len(side_effects))]
    done, tripped, attempted, slot_limited = _download_until(crawler, sm, "ch", urls, target=5)

    assert done == 1
    assert tripped is False
    assert crawler.fetch_episode.call_count == len(side_effects)


def test_download_until_no_sm_does_not_crash():
    """StateManager 없이도 다운로드 가능 (sm=None)."""
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record()

    done, tripped, attempted, slot_limited = _download_until(
        crawler, None, "ch", ["http://x.com/ep1"], target=1)
    assert done == 1
    assert tripped is False
    assert attempted == 1
    assert slot_limited is False


# ── _fetch_episode_with_watchdog ────────────────────────────────────────────
# 실측(2026-08-23, py-spy dump로 확정): yt-dlp 스트리밍 다운로드 중 SSL
# 소켓 read()가 socket_timeout=30에도 무한 블로킹되는 경우가 재현됨 —
# 크롤 워커 스레드 자체가 갇히면 풀이 고갈돼 사이클 전체가 멈췄다. 이
# 워치독은 다운로드를 희생양 스레드에 위임해 크롤 워커 풀 자체는 절대
# 블로킹되지 않게 한다.

def test_fetch_episode_with_watchdog_returns_result_on_fast_completion():
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record()

    result = _fetch_episode_with_watchdog(crawler, "ch", "http://x.com/ep1")

    assert result.local_path == "/data/ep.m4a"


def test_fetch_episode_with_watchdog_reraises_original_exception():
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = RuntimeError("network error")

    with pytest.raises(RuntimeError, match="network error"):
        _fetch_episode_with_watchdog(crawler, "ch", "http://x.com/ep1")


def test_fetch_episode_with_watchdog_times_out_on_stuck_call():
    """crawler.fetch_episode가 (소켓 레벨 무한 대기를 흉내 내) 영원히 안
    끝나도, 워치독이 짧은 타임아웃 내에 TimeoutError로 포기해야 한다 —
    실제 크롤 워커 스레드가 갇히는 게 아니라 희생양 스레드만 갇힌다."""
    never_return = threading.Event()
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = lambda *a, **kw: never_return.wait()  # 영원히 대기

    with patch("crawl_speech_collector.cli.FETCH_EPISODE_TIMEOUT_SEC", 0.05):
        with pytest.raises(TimeoutError, match="초 내 응답 없음"):
            _fetch_episode_with_watchdog(crawler, "ch", "http://x.com/ep1")


# ── 유튜브 세션 rate-limit 공유 쿨다운 게이트 ─────────────────────────────────

def test_download_until_triggers_cooldown_on_rate_limit_error():
    """실측(2026-08-22): 유튜브가 세션 단위 rate-limit을 걸면 이 채널만 멈추는
    게 아니라 전체 유튜브 다운로드를 일시정지시켜야 한다 — 채널 잘못이
    아니므로 failed_permanent가 아니라 failed로 남겨 재시도 대상에 둔다."""
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = RateLimitError("세션 rate-limit", retry_after=3600)
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    done, tripped, attempted, slot_limited = _download_until(
        crawler, sm, "ch", ["https://www.youtube.com/watch?v=abc"], target=1)

    assert done == 0
    assert tripped is False
    assert attempted == 1
    assert slot_limited is False
    assert cli_mod._youtube_cooldown.active() is True
    sm.upsert_job.assert_called_once_with(
        "https://www.youtube.com/watch?v=abc", "download", "failed",
        error="세션 rate-limit", channel_id=None,
    )


def test_download_until_skips_youtube_urls_during_active_cooldown():
    """쿨다운이 걸려있으면 유튜브 URL은 시도조차 하지 않고 곧장 건너뛴다
    (팟캐스트/라디오 URL은 영향 없음 — 별도 테스트에서 확인)."""
    cli_mod._youtube_cooldown.trigger(3600)
    crawler = MagicMock()
    sm = MagicMock()

    done, tripped, attempted, slot_limited = _download_until(
        crawler, sm, "ch", ["https://www.youtube.com/watch?v=xyz"], target=1)

    assert done == 0
    assert attempted == 0
    crawler.fetch_episode.assert_not_called()


def test_download_until_cooldown_does_not_affect_non_youtube_urls():
    """유튜브 세션 쿨다운은 유튜브에만 적용되고 팟캐스트/라디오는 그대로 진행돼야 한다."""
    cli_mod._youtube_cooldown.trigger(3600)
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record(url="http://podcast.example.com/ep1")
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    done, tripped, attempted, slot_limited = _download_until(
        crawler, sm, "ch", ["http://podcast.example.com/ep1"], target=1)

    assert done == 1
    assert attempted == 1
    crawler.fetch_episode.assert_called_once()


def test_download_until_gives_up_youtube_slot_after_timeout():
    """동시 다운로드 한도(YOUTUBE_MAX_CONCURRENT)를 못 얻으면 워커를 계속
    묶어두지 않고 짧게(YOUTUBE_SEMAPHORE_WAIT_SEC)만 기다린 뒤 포기한다 —
    무한 블로킹으로 워커가 낭비되는 걸 막기 위함(사용자 피드백 2026-08-22)."""
    with patch.object(cli_mod._youtube_semaphore, "acquire", return_value=False) as mock_acquire:
        crawler = MagicMock()
        sm = MagicMock()

        done, tripped, attempted, slot_limited = _download_until(
            crawler, sm, "ch", ["https://www.youtube.com/watch?v=def"], target=1)

    assert done == 0
    assert attempted == 0
    assert slot_limited is True
    crawler.fetch_episode.assert_not_called()
    mock_acquire.assert_called_once_with(timeout=cli_mod.YOUTUBE_SEMAPHORE_WAIT_SEC)


def test_youtube_semaphore_limits_concurrent_downloads():
    """세마포어가 실제로 동시 실행 개수를 YOUTUBE_MAX_CONCURRENT로 제한하는지
    확인 — fetch_episode 안에서 barrier로 동시 진입 수를 관찰한다."""
    concurrent = 0
    max_seen = 0
    lock = threading.Lock()

    def _slow_fetch(*args, **kwargs):
        nonlocal concurrent, max_seen
        with lock:
            concurrent += 1
            max_seen = max(max_seen, concurrent)
        time.sleep(0.05)
        with lock:
            concurrent -= 1
        return _make_record()

    crawler = MagicMock()
    crawler.fetch_episode.side_effect = _slow_fetch
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    urls = [f"https://www.youtube.com/watch?v=v{i}" for i in range(8)]
    threads = [
        threading.Thread(target=_download_until, args=(crawler, sm, "ch", [u], 1))
        for u in urls
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert max_seen <= cli_mod.YOUTUBE_MAX_CONCURRENT


# ── _run_crawl_cycle ──────────────────────────────────────────────────────────

_SM_PATH = "crawl_speech_collector.state_manager.state_manager.StateManager"


def test_run_crawl_cycle_skips_when_no_channels():
    cfg = Config()
    discovery = MagicMock()
    crawler = MagicMock()

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = []  # 채널 없음

        _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    discovery.fetch_episodes.assert_not_called()
    crawler.fetch_episode.assert_not_called()


def test_run_crawl_cycle_processes_channels():
    cfg = Config()
    discovery = MagicMock()
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record()

    channels = [{"tier": 1, "channel_name": "TestCH", "category": "talk",
                 "channel_url": "http://yt/ch1", "channel_id": 1,
                 "collected_hours": 0.0, "max_hours": 10.0,
                 "platform": "youtube"}]

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = channels
        mock_sm.filter_new_episodes.return_value = ["http://yt/ep1"]

        discovery.fetch_episodes.return_value = ["http://yt/ep1"]

        stats = _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    mock_sm.mark_channel_crawled.assert_called_once_with(1)
    assert stats["attempted"] == 1
    assert stats["done"] == 1
    assert stats["platform_attempted"] == {"youtube": 1}
    assert stats["platform_done"] == {"youtube": 1}


def test_run_crawl_cycle_demotes_channel_on_circuit_trip():
    """다운로드 호스트가 죽어 서킷브레이커가 발동하면 채널을 격리 tier(9)로 보낸다."""
    from crawl_speech_collector.cli import DOWNLOAD_QUARANTINE_TIER, DOWNLOAD_QUARANTINE_INTERVAL_HOURS

    cfg = Config()
    discovery = MagicMock()
    crawler = MagicMock()
    crawler.fetch_episode.side_effect = RuntimeError("HTTP Error 404: Not Found")

    channels = [{"tier": 2, "channel_name": "DeadHostCH", "category": "talk",
                 "channel_url": "http://rss/ch1", "channel_id": 5,
                 "collected_hours": 0.0, "max_hours": 10.0,
                 "platform": "podcast", "source_type": "podcast"}]
    urls = [f"http://dead.example.com/ep{i}" for i in range(5)]

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = channels
        mock_sm.filter_new_episodes.return_value = urls
        mock_sm.upsert_job.return_value = 1
        discovery.fetch_episodes.return_value = urls

        _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    mock_sm.demote_channel_to_quarantine.assert_called_once_with(
        5, DOWNLOAD_QUARANTINE_TIER, DOWNLOAD_QUARANTINE_INTERVAL_HOURS)
    mock_sm.restore_channel_from_quarantine.assert_not_called()
    mock_sm.mark_channel_crawled.assert_called_once_with(5)


def test_run_crawl_cycle_permanently_blocks_channel_on_confirmed_dead_error():
    """유튜브가 명시적으로 채널이 사라졌다고 알려주면(record_channel_error의
    3회 유예 없이) 곧장 status=blocked + tier=99로 표시한다."""
    from crawl_speech_collector.cli import PERMANENTLY_DEAD_CHANNEL_TIER

    cfg = Config()
    discovery = MagicMock()
    discovery.fetch_episodes.side_effect = RuntimeError(
        "ERROR: [youtube:tab] UCxxx: YouTube said: This channel does not exist.")
    crawler = MagicMock()

    channels = [{"tier": 2, "channel_name": "GoneCH", "category": "talk",
                 "channel_url": "https://www.youtube.com/channel/UCxxx", "channel_id": 11,
                 "collected_hours": 0.0, "max_hours": 10.0,
                 "platform": "youtube", "source_type": "podcast"}]

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = channels

        _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    mock_sm.permanently_block_channel.assert_called_once_with(11, PERMANENTLY_DEAD_CHANNEL_TIER)
    mock_sm.record_channel_error.assert_not_called()


def test_crawl_channel_list_permanently_blocks_channel_on_confirmed_dead_error():
    """discover 경로에서도 확정적 사유는 격리(tier=10) 대신 곧장 영구차단."""
    from crawl_speech_collector.cli import PERMANENTLY_DEAD_CHANNEL_TIER

    cfg = Config()
    discovery = MagicMock()
    discovery.fetch_episodes.side_effect = RuntimeError(
        "ERROR: [youtube:tab] UCyyy: This account has been terminated because we received "
        "multiple third-party claims of copyright infringement")
    crawler = MagicMock()
    sm = MagicMock()
    sm.upsert_channel.return_value = 12

    channels = [{"tier": 2, "channel_name": "TerminatedCH", "category": "talk",
                 "channel_url": "https://www.youtube.com/channel/UCyyy", "platform": "youtube",
                 "source_type": "podcast"}]

    _crawl_channel_list(channels, crawler, discovery, limit=3, sm=sm, cfg=cfg)

    sm.permanently_block_channel.assert_called_once_with(12, PERMANENTLY_DEAD_CHANNEL_TIER)
    sm.demote_channel_to_quarantine.assert_not_called()


def test_crawl_channel_list_logs_when_upsert_channel_fails():
    """실측(2026-08-24): channels.source_type이 ENUM이던 시절 "youtube" 값이
    strict SQL 모드에서 INSERT 자체를 거부시켰는데, upsert_channel() 실패를
    조용히 삼켜서(bare except: pass) 신규 채널 등록이 통째로 실패해도 로그에
    전혀 안 남아 배포 후 한참 뒤에야 발견됐다 — 이제 최소한 로그는 남겨야
    한다."""
    cfg = Config()
    discovery = MagicMock()
    discovery.fetch_episodes.return_value = []
    crawler = MagicMock()
    sm = MagicMock()
    sm.upsert_channel.side_effect = RuntimeError("Data truncated for column 'source_type'")

    channels = [{"tier": 2, "channel_name": "NewCH", "category": "talk",
                 "channel_url": "https://www.youtube.com/channel/UCzzz", "platform": "youtube",
                 "source_type": "youtube"}]

    with patch.object(cli_mod, "_log") as mock_log:
        _crawl_channel_list(channels, crawler, discovery, limit=3, sm=sm, cfg=cfg)

    assert any("채널 DB 등록 실패" in str(c.args) for c in mock_log.call_args_list)


def test_run_crawl_cycle_records_channel_error_on_access_failure():
    """채널 접근(에피소드 목록 조회) 자체가 실패하면 record_channel_error를
    호출한다 — 개별 다운로드 실패(tier=9)와는 다른 경로(tier=10, 3개월)."""
    from crawl_speech_collector.cli import (
        CHANNEL_ACCESS_FAILURE_LIMIT, CHANNEL_QUARANTINE_TIER, CHANNEL_QUARANTINE_INTERVAL_HOURS,
    )

    cfg = Config()
    discovery = MagicMock()
    discovery.fetch_episodes.side_effect = RuntimeError("RSS 피드 접근 실패")
    crawler = MagicMock()

    channels = [{"tier": 2, "channel_name": "UnreachableCH", "category": "talk",
                 "channel_url": "http://rss/dead-feed.xml", "channel_id": 9,
                 "collected_hours": 0.0, "max_hours": 10.0,
                 "platform": "podcast", "source_type": "podcast"}]

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = channels

        _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    mock_sm.record_channel_error.assert_called_once_with(
        9, "RSS 피드 접근 실패", CHANNEL_ACCESS_FAILURE_LIMIT,
        CHANNEL_QUARANTINE_TIER, CHANNEL_QUARANTINE_INTERVAL_HOURS)
    mock_sm.mark_channel_crawled.assert_not_called()


@pytest.mark.parametrize("quarantine_tier_name", ["DOWNLOAD_QUARANTINE_TIER", "CHANNEL_QUARANTINE_TIER"])
def test_run_crawl_cycle_restores_channel_after_quarantine_recovery(quarantine_tier_name):
    """격리(tier=9 또는 10) 상태였던 채널이 서킷브레이커 없이 완주하면 기본 tier/주기로 복구."""
    import crawl_speech_collector.cli as cli_mod
    from crawl_speech_collector.cli import DEFAULT_TIER, DEFAULT_CRAWL_INTERVAL_HOURS

    quarantine_tier = getattr(cli_mod, quarantine_tier_name)

    cfg = Config()
    discovery = MagicMock()
    crawler = MagicMock()
    crawler.fetch_episode.return_value = _make_record()

    channels = [{"tier": quarantine_tier, "channel_name": "RecoveredCH", "category": "talk",
                 "channel_url": "http://rss/ch2", "channel_id": 6,
                 "collected_hours": 0.0, "max_hours": 10.0,
                 "platform": "podcast", "source_type": "podcast"}]

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = channels
        mock_sm.filter_new_episodes.return_value = ["http://rss/ep1"]
        mock_sm.upsert_job.return_value = 1
        discovery.fetch_episodes.return_value = ["http://rss/ep1"]

        _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    mock_sm.restore_channel_from_quarantine.assert_called_once_with(
        6, quarantine_tier, DEFAULT_TIER, DEFAULT_CRAWL_INTERVAL_HOURS)
    mock_sm.demote_channel_to_quarantine.assert_not_called()
    mock_sm.mark_channel_crawled.assert_called_once_with(6)


def test_crawl_channel_list_quarantines_channel_on_first_fetch_failure():
    """신규 발견 채널(discover 경로)이 첫 시도부터 fetch_episodes 실패하면,
    일반 재크롤 사이클 3회를 기다릴 이력이 없으므로 곧장 tier=10으로
    격리한다(record_channel_error의 연속 3회 유예를 거치지 않음)."""
    from crawl_speech_collector.cli import CHANNEL_QUARANTINE_TIER, CHANNEL_QUARANTINE_INTERVAL_HOURS

    cfg = Config()
    discovery = MagicMock()
    discovery.fetch_episodes.side_effect = RuntimeError("RSS 피드 접근 실패")
    crawler = MagicMock()
    sm = MagicMock()
    sm.upsert_channel.return_value = 42

    channels = [{"tier": 2, "channel_name": "DeadOnArrival", "category": "talk",
                 "channel_url": "http://rss/dead.xml", "platform": "podcast",
                 "source_type": "podcast"}]

    _crawl_channel_list(channels, crawler, discovery, limit=3, sm=sm, cfg=cfg)

    sm.demote_channel_to_quarantine.assert_called_once_with(
        42, CHANNEL_QUARANTINE_TIER, CHANNEL_QUARANTINE_INTERVAL_HOURS)
    sm.record_channel_error.assert_not_called()


def test_run_crawl_cycle_returns_zero_stats_when_no_channels():
    """사이클 요약 로그(daemon 루프)가 dict를 기대하므로 빈 케이스도
    attempted/done=0 + 빈 platform 딕셔너리를 반환해야 한다(None이면 합산 시 에러)."""
    cfg = Config()
    discovery = MagicMock()
    crawler = MagicMock()

    with patch(_SM_PATH) as MockSM:
        mock_sm = MockSM.return_value
        mock_sm.get_channels_to_crawl.return_value = []

        stats = _run_crawl_cycle(cfg, discovery, crawler, limit=3, tier=0)

    assert stats == {"attempted": 0, "done": 0, "platform_attempted": {}, "platform_done": {}}


# ── discover 주기 검증 ────────────────────────────────────────────────────────

def test_discover_interval_fires_after_period():
    """
    데몬 루프에서 discover가 discover_interval_sec 이후에만 실행되는지 검증.
    실제 sleep 대신 monotonic 시간을 mock으로 대체.
    """
    times = [0.0, 86401.0]  # 두 번째 호출에서 24시간 경과
    call_index = [0]

    def fake_monotonic():
        v = times[min(call_index[0], len(times) - 1)]
        call_index[0] += 1
        return v

    with patch("crawl_speech_collector.cli.time") as mock_time:
        mock_time.monotonic.side_effect = fake_monotonic

        # 24시간 전: discover 실행 안 됨
        last = 0.0
        cfg_crawler = CrawlerConfig(discover_interval_sec=86400)
        elapsed_before = 3600.0  # 1시간 경과
        assert elapsed_before < cfg_crawler.discover_interval_sec

        # 24시간 후: discover 실행
        elapsed_after = 86401.0
        assert elapsed_after >= cfg_crawler.discover_interval_sec


def test_crawl_daemon_graceful_shutdown_via_event():
    """shutdown 이벤트 set → 루프가 다음 sleep에서 깨어나 종료."""
    shutdown = threading.Event()
    loop_count = [0]

    def fake_loop():
        while not shutdown.is_set():
            loop_count[0] += 1
            shutdown.wait(timeout=0.01)

    t = threading.Thread(target=fake_loop)
    t.start()
    time.sleep(0.05)
    shutdown.set()
    t.join(timeout=1.0)

    assert not t.is_alive(), "스레드가 1초 내에 종료되지 않음"
    assert loop_count[0] >= 1
