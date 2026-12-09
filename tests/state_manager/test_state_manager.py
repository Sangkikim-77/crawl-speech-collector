"""
StateManager 단위 테스트.
DB 커넥션 풀은 MagicMock으로 대체 — MySQL 없이 로직만 검증.
"""
from __future__ import annotations

import pymysql
import pytest
from unittest.mock import MagicMock, patch, call

from crawl_speech_collector.state_manager.state_manager import StateManager, VALID_STAGES


# ── 픽스처 ────────────────────────────────────────────────────────────────────

def _make_sm() -> StateManager:
    """DB 없이 StateManager 인스턴스 생성."""
    sm = StateManager.__new__(StateManager)
    sm.server_id = "test"
    sm._heartbeat_timer = None

    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_cur.__enter__ = lambda s: mock_cur
    mock_cur.__exit__ = MagicMock(return_value=False)
    # claim_unprocessed_downloads()의 tier=1 MIN(claimed_count) 조회 기본값
    # — "tier=1 채널 없음"으로 취급해 1단계(tier=1 라운드)를 기본적으로
    # 건너뛰게 함. 이 단계를 테스트하려면 개별 테스트에서 fetchone을
    # 재설정할 것.
    mock_cur.fetchone.return_value = {"m": None}
    mock_conn.cursor.return_value = mock_cur
    mock_conn.close = MagicMock()
    mock_conn.commit = MagicMock()

    sm.pool = MagicMock()
    sm.pool.connection.return_value = mock_conn
    sm._mock_conn = mock_conn
    sm._mock_cur = mock_cur
    return sm


# ── VALID_STAGES 검증 ─────────────────────────────────────────────────────────

def test_valid_stages_contains_process():
    assert "process" in VALID_STAGES


def test_valid_stages_contains_all_pipeline_steps():
    expected = {"download", "diarization", "vad", "snr",
                "normalize", "transcribe", "emotion", "manifest", "process"}
    assert expected.issubset(set(VALID_STAGES))


# ── upsert_job ────────────────────────────────────────────────────────────────

def test_upsert_job_invalid_stage_raises():
    sm = _make_sm()
    with pytest.raises(ValueError, match="유효하지 않은 stage"):
        sm.upsert_job("http://x.com/ep1", "unknown_stage", "done")


def test_upsert_job_invalid_status_raises():
    sm = _make_sm()
    with pytest.raises(ValueError, match="유효하지 않은 status"):
        sm.upsert_job("http://x.com/ep1", "download", "invalid_status")


def test_upsert_job_passes_local_path_to_sql():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = {"job_id": 42}

    sm.upsert_job("http://x.com/ep1", "download", "done",
                  local_path="/data/ep1.m4a")

    # execute 호출 인자에 local_path가 포함됐는지 확인
    args = sm._mock_cur.execute.call_args_list[0]
    params = args[0][1]  # (sql, params) 에서 params
    assert "/data/ep1.m4a" in params


def test_upsert_job_none_local_path_sends_none():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = {"job_id": 1}

    sm.upsert_job("http://x.com/ep1", "download", "done")

    args = sm._mock_cur.execute.call_args_list[0]
    params = args[0][1]
    assert None in params  # local_path=None 이 SQL 파라미터로 전달됨


def test_upsert_job_returns_job_id():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = {"job_id": 99}

    result = sm.upsert_job("http://x.com/ep1", "process", "running")

    assert result == 99


def test_upsert_job_returns_zero_when_row_missing():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = None

    result = sm.upsert_job("http://x.com/ep1", "download", "done")

    assert result == 0


# ── get_unprocessed_downloads ─────────────────────────────────────────────────

def test_get_unprocessed_downloads_returns_list():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = [
        {"job_id": 1, "episode_url": "http://x.com/ep1",
         "local_path": "/data/ep1.m4a", "completed_at": None},
    ]

    result = sm.get_unprocessed_downloads(limit=10)

    assert len(result) == 1
    assert result[0]["episode_url"] == "http://x.com/ep1"
    assert result[0]["local_path"] == "/data/ep1.m4a"


def test_get_unprocessed_downloads_passes_limit_to_sql():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.get_unprocessed_downloads(limit=5)

    args = sm._mock_cur.execute.call_args_list[0]
    params = args[0][1]
    assert params == (5,)


def test_get_unprocessed_downloads_returns_empty_when_none():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    result = sm.get_unprocessed_downloads()

    assert result == []


def test_get_unprocessed_downloads_sql_filters_process_stage():
    """SQL에 stage='process' 존재 여부를 배제하는 조건이 있는지 확인."""
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.get_unprocessed_downloads(limit=10)

    sql_text = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "process" in sql_text.lower()
    assert "not exists" in sql_text.lower()


# ── rss_feed_cache (discover 사이클 RSS language/license DB 영속 캐시) ────────

def test_get_cached_rss_info_returns_tuple_when_found():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = {"license_status": "cc_by", "language": "ko"}

    result = sm.get_cached_rss_info("http://example.com/feed.xml")

    assert result == ("cc_by", "ko")


def test_get_cached_rss_info_returns_none_when_missing():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = None

    result = sm.get_cached_rss_info("http://example.com/feed.xml")

    assert result is None


def test_get_cached_rss_info_looks_up_by_url_hash():
    import hashlib

    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = None
    url = "http://example.com/feed.xml"

    sm.get_cached_rss_info(url)

    params = sm._mock_cur.execute.call_args_list[0][0][1]
    assert params[0] == hashlib.md5(url.encode()).hexdigest()


def test_cache_rss_info_commits_on_duplicate_key_upsert():
    sm = _make_sm()

    sm.cache_rss_info("http://example.com/feed.xml", "proprietary", "ko")

    sql_text = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "on duplicate key update" in sql_text.lower()
    assert sm._mock_conn.commit.called


def test_cache_rss_info_truncates_long_url_for_storage():
    sm = _make_sm()
    long_url = "http://example.com/" + "a" * 2000

    sm.cache_rss_info(long_url, "unknown", "")

    params = sm._mock_cur.execute.call_args_list[0][0][1]
    assert len(params[1]) <= 1000


# ── demote_channel_to_quarantine ───────────────────────────────────────────

def test_demote_channel_to_quarantine_also_resets_last_crawled_at():
    """실측(2026-08-22): last_crawled_at을 안 건드리면, fetch_episodes()에서만
    실패해 mark_channel_crawled()가 한 번도 안 불린 채널은 last_crawled_at이
    계속 NULL로 남아 get_channels_to_crawl()의 'IS NULL → 무조건 due' 분기에
    걸려 tier/crawl_interval_hours를 완전히 무시하고 매 사이클 재시도됐다
    (ssenhosting tier=10 채널 다수가 이 버그로 격리 후에도 계속 재시도됨)."""
    sm = _make_sm()

    sm.demote_channel_to_quarantine(123, quarantine_tier=10, quarantine_interval_hours=2160)

    sql_text = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "last_crawled_at" in sql_text.lower()
    assert "now()" in sql_text.lower()


# ── update_youtube_pagination (YouTube Data API 백카탈로그 커서, 2026-08-24) ──

def test_update_youtube_pagination_passes_token_and_channel_id():
    sm = _make_sm()

    sm.update_youtube_pagination(123, "PAGE_TOKEN_ABC", False)

    args = sm._mock_cur.execute.call_args_list[0][0]
    sql_text, params = args[0], args[1]
    assert "youtube_page_token" in sql_text.lower()
    assert "youtube_backlog_synced" in sql_text.lower()
    assert params == ("PAGE_TOKEN_ABC", 0, 123)
    sm._mock_conn.commit.assert_called_once()


def test_update_youtube_pagination_synced_true_stores_one():
    sm = _make_sm()

    sm.update_youtube_pagination(123, None, True)

    params = sm._mock_cur.execute.call_args_list[0][0][1]
    assert params == (None, 1, 123)


# ── record_cycle_stats (사이클 통계 DB 재집계, 2026-08-24) ───────────────────

def test_record_cycle_stats_returns_full_aggregate_dict():
    """cli.py의 '■ 사이클 종료' 요약 로그가 이 반환값을 그대로 쓰게 바꿨다
    (2026-08-24) — 로그 숫자와 DB 저장 숫자가 항상 같아야 하므로, 반환
    딕셔너리가 3개 플랫폼 전부를 정확히 채우는지 검증한다."""
    sm = _make_sm()
    sm._mock_cur.lastrowid = 99
    sm._mock_cur.fetchall.side_effect = [
        [{"platform": "youtube", "n": 3}],  # new_reg 쿼리 결과
        [
            {"platform": "youtube", "status": "done", "n": 5},
            {"platform": "youtube", "status": "failed", "n": 2},
            {"platform": "podcast", "status": "done", "n": 10},
        ],  # dl_attempted/done 쿼리 결과
        [{"platform": "youtube", "error": "HTTP Error 404"}],  # dl_note용 실패 job 에러
    ]

    result = sm.record_cycle_stats(
        "2026-01-01 00:00:00", "2026-01-01 01:00:00", 3600.0,
        raw_by_platform={"youtube": 20, "podcast": 5, "interview": 3},
    )

    assert result["cycle_id"] == 99
    assert result["raw"] == {"radio": 0, "podcast": 8, "youtube": 20}  # interview가 podcast로 접힘
    assert result["new_reg"] == {"radio": 0, "podcast": 0, "youtube": 3}
    # dl_attempted는 status 무관 전부 합산(done 5 + failed 2 = 7), dl_done은 done만(5)
    assert result["dl_attempted"] == {"radio": 0, "podcast": 10, "youtube": 7}
    assert result["dl_done"] == {"radio": 0, "podcast": 10, "youtube": 5}
    assert "찾을 수 없음" in result["dl_note"]


def test_record_cycle_stats_reg_note_youtube_explains_no_language_filter():
    """실측(2026-08-24): raw 5200/new_reg 24처럼 격차가 커도 원인(유튜브는
    언어필터가 없고 중복/카테고리당 상한만 적용됨)을 명시해야 한다."""
    sm = _make_sm()
    sm._mock_cur.lastrowid = 1
    sm._mock_cur.fetchall.side_effect = [
        [{"platform": "youtube", "n": 24}], [], [],
    ]

    result = sm.record_cycle_stats(
        "2026-01-01 00:00:00", "2026-01-01 01:00:00", 3600.0,
        raw_by_platform={"youtube": 5200})

    assert "언어필터 없음" in result["reg_note"]
    assert "신규 24건 등록" in result["reg_note"]


def test_record_cycle_stats_reg_note_podcast_mentions_language_filter():
    sm = _make_sm()
    sm._mock_cur.lastrowid = 1
    sm._mock_cur.fetchall.side_effect = [[], [], []]

    result = sm.record_cycle_stats(
        "2026-01-01 00:00:00", "2026-01-01 01:00:00", 3600.0,
        raw_by_platform={"podcast": 4000})

    assert "비한국어 필터" in result["reg_note"]


def test_record_cycle_stats_reg_note_includes_keyword_breakdown():
    """실측(2026-08-24): reg_note가 "신규 24건 등록"이라고만 하면 어느
    키워드가 기여했는지, 어느 키워드가 고갈됐는지 안 보인다 — 호출자가
    넘긴 keyword_stats(discover_new()의 인메모리 결과)를 그대로 묶어서
    기여 키워드+신규0 키워드 개수를 reg_note에 같이 보여줘야 한다."""
    sm = _make_sm()
    sm._mock_cur.lastrowid = 1
    sm._mock_cur.fetchall.side_effect = [
        [{"platform": "youtube", "n": 12}],  # new_reg
        [],  # dl_attempted/done
        [],  # dl_note 에러
    ]
    keyword_stats = [
        {"source": "youtube", "category": "경제", "keyword": "경제 팟캐스트 토크",
         "raw_hits": 200, "new_reg": 12},
        {"source": "youtube", "category": "예능", "keyword": "예능 유튜브 토크",
         "raw_hits": 200, "new_reg": 0},
    ]

    result = sm.record_cycle_stats(
        "2026-01-01 00:00:00", "2026-01-01 01:00:00", 3600.0,
        raw_by_platform={"youtube": 400}, keyword_stats=keyword_stats)

    assert "경제 팟캐스트 토크 12" in result["reg_note"]
    assert "신규0 키워드 1개" in result["reg_note"]

    # keyword_stats도 cycle_id와 함께 같은 트랜잭션에서 저장돼야 한다.
    sm._mock_cur.executemany.assert_called_once()
    insert_sql, params = sm._mock_cur.executemany.call_args[0]
    assert "INSERT INTO keyword_stats" in insert_sql
    assert params[0] == ("youtube", "경제", "경제 팟캐스트 토크", 200, 12,
                          "2026-01-01 00:00:00", "2026-01-01 00:00:00", 1)


def test_record_cycle_stats_podcast_breakdown_includes_apple_chart():
    """실측(2026-08-24): 팟캐스트 채널은 apple_podcast(키워드검색)뿐 아니라
    apple_chart(장르차트)로도 등록되는데, reg_note가 apple_podcast만 보면
    "신규 14건 등록"인데 기여 키워드가 0개로 나와 앞뒤가 안 맞아 보였다 —
    apple_chart 기여도 합쳐서 보여줘야 한다."""
    sm = _make_sm()
    sm._mock_cur.lastrowid = 1
    sm._mock_cur.fetchall.side_effect = [
        [{"platform": "podcast", "n": 14}], [], [],
    ]
    keyword_stats = [
        {"source": "apple_podcast", "category": "경제", "keyword": "경제", "raw_hits": 100, "new_reg": 0},
        {"source": "apple_chart", "category": "경제", "keyword": "1301", "raw_hits": 50, "new_reg": 14},
    ]

    result = sm.record_cycle_stats(
        "2026-01-01 00:00:00", "2026-01-01 01:00:00", 3600.0,
        raw_by_platform={"podcast": 4054}, keyword_stats=keyword_stats)

    # apple_chart는 keyword가 사람이 못 읽는 genre_id 숫자라 category를
    # 같이 붙여서 "카테고리(장르ID)"로 보여야 한다(2026-08-24).
    assert "경제(1301) 14" in result["reg_note"]


def test_record_cycle_stats_no_jobs_reports_no_attempts():
    sm = _make_sm()
    sm._mock_cur.lastrowid = 1
    sm._mock_cur.fetchall.side_effect = [[], [], []]

    result = sm.record_cycle_stats(
        "2026-01-01 00:00:00", "2026-01-01 01:00:00", 3600.0, raw_by_platform={})

    assert result["dl_attempted"] == {"radio": 0, "podcast": 0, "youtube": 0}
    assert "해당없음(시도 없음)" in result["dl_note"]


# ── 탐색 키워드 DB화 (2026-08-24) ─────────────────────────────────────────────

def test_get_active_discovery_keywords_groups_by_category():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = [
        {"category": "경제", "keyword": "경제 팟캐스트 토크"},
        {"category": "경제", "keyword": "재테크 유튜브 대화"},
        {"category": "예능", "keyword": "예능 유튜브 토크"},
    ]

    result = sm.get_active_discovery_keywords()

    assert result == {
        "경제": ["경제 팟캐스트 토크", "재테크 유튜브 대화"],
        "예능": ["예능 유튜브 토크"],
    }
    sql_text = sm._mock_cur.execute.call_args[0][0]
    assert "active=1" in sql_text


def test_get_active_discovery_keywords_empty_returns_empty_dict():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []
    assert sm.get_active_discovery_keywords() == {}


def test_add_discovery_keyword_upserts_and_reactivates_on_conflict():
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = {"keyword_id": 7}

    kid = sm.add_discovery_keyword("경제", "새 키워드")

    assert kid == 7
    insert_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "ON DUPLICATE KEY UPDATE active=1" in insert_sql


def test_update_discovery_keyword_text_updates_by_id():
    sm = _make_sm()
    sm.update_discovery_keyword_text(7, "새로운 문구")
    args = sm._mock_cur.execute.call_args[0]
    assert args[1] == ("새로운 문구", 7)
    sm._mock_conn.commit.assert_called_once()


def test_set_discovery_keyword_active_true_and_false():
    sm = _make_sm()
    sm.set_discovery_keyword_active(7, False)
    assert sm._mock_cur.execute.call_args[0][1] == (0, 7)

    sm.set_discovery_keyword_active(7, True)
    assert sm._mock_cur.execute.call_args[0][1] == (1, 7)


def test_list_discovery_keywords_with_recent_stats_passes_days_window():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = [
        {"keyword_id": 1, "category": "경제", "keyword": "kw1", "active": 1,
         "raw_hits_sum": 100, "new_reg_sum": 0, "last_checked_at": None},
    ]

    result = sm.list_discovery_keywords_with_recent_stats(days=5)

    assert result[0]["new_reg_sum"] == 0
    params = sm._mock_cur.execute.call_args[0][1]
    assert params == (5,)


# ── update_rss_watermark (RSS 백카탈로그 워터마크, 2026-08-24) ────────────────

def test_update_rss_watermark_uses_greatest_to_prevent_regression():
    """레이스/재시도로 옛날 값이 나중에 들어와도 워터마크가 뒤로 안 가도록
    SQL 자체에 GREATEST 방어를 건다(호출부 체크와 별개의 방어선)."""
    from datetime import datetime
    sm = _make_sm()

    sm.update_rss_watermark(7, datetime(2026, 1, 1))

    args = sm._mock_cur.execute.call_args_list[0][0]
    sql_text, params = args[0], args[1]
    assert "greatest" in sql_text.lower()
    assert params == (datetime(2026, 1, 1), datetime(2026, 1, 1), 7)
    sm._mock_conn.commit.assert_called_once()


# ── claim_unprocessed_downloads (8-GPU 동시 데몬 레이스 컨디션 방지) ────────

def test_claim_unprocessed_downloads_uses_for_update_skip_locked():
    """8개 GPU 슬롯에서 동시에 폴링해도 같은 job을 중복 claim하지 않으려면
    SELECT ... FOR UPDATE SKIP LOCKED가 필수(2026-08-22)."""
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.claim_unprocessed_downloads(limit=5)

    select_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "for update skip locked" in select_sql.lower()


def test_claim_unprocessed_downloads_inserts_running_row_per_claimed_job():
    """0단계(보편 최저선) 쿼리가 limit(5)보다 적은 2개만 반환하면 1/2단계
    (tier 라운드)와 안전망까지 순서대로 실행되며 나머지를 채우려 시도한다
    (2026-08-27) — 여기서는 전부 빈 결과라 최종 2개만 claim됨."""
    sm = _make_sm()
    sm._mock_cur.fetchall.side_effect = [
        [
            {"job_id": 1, "episode_url": "http://x.com/ep1", "local_path": "/data/ep1.mp3",
             "channel_id": 10, "source_type": "radio", "license_status": "unknown"},
            {"job_id": 2, "episode_url": "http://x.com/ep2", "local_path": "/data/ep2.mp3",
             "channel_id": 20, "source_type": "podcast", "license_status": "unknown"},
        ],
        [],  # 2단계(tier<>1) 결과
        [],  # 안전망 결과
    ]

    result = sm.claim_unprocessed_downloads(limit=5, server_id="h100-sommelier-gpu1")

    assert len(result) == 2
    insert_calls = [c for c in sm._mock_cur.execute.call_args_list
                    if "insert into jobs" in c[0][0].lower()]
    assert len(insert_calls) == 2
    for call in insert_calls:
        assert "running" in call[0][0].lower()
    assert sm._mock_conn.commit.called


def test_claim_unprocessed_downloads_increments_claimed_count_per_job():
    """claim되는 job마다 channels.claimed_count가 즉시 +1돼야 한다
    (2026-08-27) — GPU 처리 완료를 기다리는 processed_count와 달리,
    claim 우선순위 판단은 이 값을 실시간으로 봐야 연속 claim이 같은
    채널만 계속 뽑는 걸 막을 수 있다."""
    sm = _make_sm()
    sm._mock_cur.fetchall.side_effect = [
        [
            {"job_id": 1, "episode_url": "http://x.com/ep1", "local_path": "/d/1.mp3",
             "channel_id": 10, "source_type": "radio", "license_status": "unknown"},
            {"job_id": 2, "episode_url": "http://x.com/ep2", "local_path": "/d/2.mp3",
             "channel_id": 20, "source_type": "podcast", "license_status": "unknown"},
        ],
        [],
        [],
    ]

    sm.claim_unprocessed_downloads(limit=5)

    update_calls = [c for c in sm._mock_cur.execute.call_args_list
                     if "claimed_count = claimed_count + 1" in c[0][0]]
    assert len(update_calls) == 2
    updated_channel_ids = {c[0][1][0] for c in update_calls}
    assert updated_channel_ids == {10, 20}


def test_claim_unprocessed_downloads_returns_empty_without_insert_when_no_jobs():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    result = sm.claim_unprocessed_downloads(limit=5)

    assert result == []
    insert_calls = [c for c in sm._mock_cur.execute.call_args_list
                    if "insert into jobs" in c[0][0].lower()]
    assert len(insert_calls) == 0


def test_claim_unprocessed_downloads_filters_by_platform():
    """source_type이 아니라 platform으로 필터해야 함(2026-08-23) —
    source_type='radio' 채널도 전용 라디오 크롤러가 없어 실제로는 대부분
    youtube.com URL로 받아오므로, source_type 필터로는 "진짜 방송사 RSS
    radio"와 "라디오 성격의 유튜브 콘텐츠"를 구분할 수 없다."""
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.claim_unprocessed_downloads(limit=5, platform="radio")

    select_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "c.platform = %s" in select_sql


def test_claim_unprocessed_downloads_orders_by_channel_claimed_count():
    """채널 수율 기반 tier 조절 목적(2026-08-27) — 아직 초기 샘플
    (claimed_count < initial_sample_size)을 못 채운 채널의 job을
    우선 뽑아야 모든 채널이 다운로드 낭비 전에 빨리 수율 신호를 얻는다.
    processed_count(GPU 처리 *완료* 시점에만 증가)가 아니라 claimed_count
    (claim *즉시* 증가)를 써야 하는 이유: 실사용 batch_size=1이라, 처리가
    끝나기 전까지 연속 claim들이 계속 같은 채널만 보는 걸 막으려면 claim
    시점에 바로 반영되는 카운터가 필요함(운영 DB 실측으로 확인).
    윈도우 함수/상관 서브쿼리 버전은 운영 DB에서 58초(기존 0.3초 대비
    180배)가 나와 캐시 컬럼 방식으로 교체함 — 그 방식으로 되돌아가지
    않도록 회귀 테스트로 고정."""
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.claim_unprocessed_downloads(limit=5, initial_sample_size=3)

    select_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "c.claimed_count" in select_sql
    assert "ROW_NUMBER" not in select_sql.upper()
    params = sm._mock_cur.execute.call_args_list[0][0][1]
    # SQL은 limit이 아니라 채널당 라운드로빈 분배용 오버페치 개수를 받는다
    # (그 다음 아래 회귀 테스트가 검증하는 Python 라운드로빈 단계로 넘어감).
    assert params[0] == 3
    assert params[1] > 5


def test_claim_unprocessed_downloads_round_robins_across_channels():
    """회귀 테스트(2026-08-27) — 캐시 컬럼(claimed_count)으로 바꾸면서
    "채널 내 순번"을 SQL이 더 이상 못 매기게 됐고, 그 결과 오래된
    job을 잔뜩 가진 채널 하나가 completed_at 전역 정렬에서 batch 전체를
    독점하는 회귀가 운영 DB 실측(limit=5인데 5개 전부 channel_id=16)으로
    확인됨. SQL 오버페치 결과를 Python에서 채널별로 라운드로빈 분배해서
    막아야 한다 — channel_id=1이 10개를 갖고 있어도 batch는 여러 채널에
    분산돼야 함."""
    sm = _make_sm()
    candidates = [
        {"job_id": i, "episode_url": f"http://x.com/ch1-{i}", "local_path": f"/d/{i}.mp3",
         "channel_id": 1, "source_type": "podcast", "license_status": "unknown"}
        for i in range(10)
    ] + [
        {"job_id": 100, "episode_url": "http://x.com/ch2-1", "local_path": "/d/100.mp3",
         "channel_id": 2, "source_type": "podcast", "license_status": "unknown"},
        {"job_id": 200, "episode_url": "http://x.com/ch3-1", "local_path": "/d/200.mp3",
         "channel_id": 3, "source_type": "podcast", "license_status": "unknown"},
    ]
    sm._mock_cur.fetchall.return_value = candidates

    result = sm.claim_unprocessed_downloads(limit=3)

    assert len(result) == 3
    assert {job["channel_id"] for job in result} == {1, 2, 3}


def test_claim_unprocessed_downloads_phase2_fills_when_floor_underfills_and_no_tier1():
    """0단계(보편 최저선, WHERE claimed_count < N)가 limit을 못 채우고
    tier=1 채널 중 이미 최저선을 넘은 게 없으면(1단계 MIN이 None) 1단계는
    건너뛰고, tier<>1 채널 중엔 최저선을 넘은 게 있으면(2단계 MIN=5) 2단계
    (WHERE claimed_count >= N AND tier<>1)로 나머지를 채운다(2026-08-27).
    MIN(claimed_count) 집계 쿼리는 "from jobs j"가 없어 job_select_calls
    필터에서 자연히 빠짐.

    MIN을 claimed_count >= initial_sample_size로 제한하지 않으면(운영 DB
    실측으로 확인된 버그, 2026-08-27) 아직 0단계도 못 넘긴 채널 대다수의
    claimed_count=0이 MIN에 섞여 threshold가 initial_sample_size보다
    낮아지고, "claimed_count >= 5 AND claimed_count < 3" 같은 공집합
    조건이 돼버린다 — 이 테스트는 그 회귀를 막기 위해 fetchone을
    phase1=None(스킵), phase2=5(진행)로 구분해서 검증한다."""
    sm = _make_sm()
    sm._mock_cur.fetchone.side_effect = [{"m": None}, {"m": 5}]
    sm._mock_cur.fetchall.side_effect = [
        [{"job_id": 1, "episode_url": "http://x.com/ep1", "local_path": "/d/1.mp3",
          "channel_id": 1, "source_type": "podcast", "license_status": "unknown"}],
        [{"job_id": 2, "episode_url": "http://x.com/ep2", "local_path": "/d/2.mp3",
          "channel_id": 2, "source_type": "podcast", "license_status": "unknown"},
         {"job_id": 3, "episode_url": "http://x.com/ep3", "local_path": "/d/3.mp3",
          "channel_id": 3, "source_type": "podcast", "license_status": "unknown"}],
    ]

    result = sm.claim_unprocessed_downloads(limit=3)

    assert [j["job_id"] for j in result] == [1, 2, 3]
    execute_calls = sm._mock_cur.execute.call_args_list
    job_select_calls = [c for c in execute_calls if "from jobs j" in c[0][0].lower()]
    assert len(job_select_calls) == 2
    assert "claimed_count < %s" in job_select_calls[0][0][0]
    assert "claimed_count >= %s" in job_select_calls[1][0][0]
    assert "c.tier <> 1" in job_select_calls[1][0][0]


def test_claim_unprocessed_downloads_skips_job_on_duplicate_key_race():
    """실측(2026-09-08, gpu1-4/gpu3-3 데몬 크래시 원인) — SELECT ... FOR
    UPDATE SKIP LOCKED로도 막지 못하는 레이스가 실제로 발생해 두 데몬이
    같은 episode_url을 동시에 claim, INSERT가 jobs.uq_episode_stage
    유니크 제약에 걸려 IntegrityError(1062)가 났다. 이 예외를 잡지 않으면
    claim_unprocessed_downloads() 밖(main())까지 그대로 전파돼 데몬
    프로세스 전체가 죽는다(`docker run --rm`이라 컨테이너까지 흔적 없이
    사라짐 — 실측: docker ps -a에도 안 남음). 이미 다른 데몬이 가져간
    것으로 보고 그 job만 건너뛰고 나머지는 정상 claim해야 한다."""
    sm = _make_sm()
    sm._mock_cur.fetchall.side_effect = [
        [
            {"job_id": 1, "episode_url": "http://x.com/ep1", "local_path": "/d/1.mp3",
             "channel_id": 10, "source_type": "radio", "license_status": "unknown"},
            {"job_id": 2, "episode_url": "http://x.com/ep2", "local_path": "/d/2.mp3",
             "channel_id": 20, "source_type": "podcast", "license_status": "unknown"},
        ],
        [],  # 2단계(tier<>1) 결과
        [],  # 안전망 결과
    ]

    def _execute(sql, params=None):
        if "insert into jobs" in sql.lower() and params and params[0] == "http://x.com/ep1":
            raise pymysql.err.IntegrityError(
                1062, "Duplicate entry 'http://x.com/ep1' for key 'jobs.uq_episode_stage'"
            )
        return None

    sm._mock_cur.execute.side_effect = _execute

    result = sm.claim_unprocessed_downloads(limit=5, server_id="h100-sommelier-gpu1-4")

    assert [j["job_id"] for j in result] == [2]
    assert sm._mock_conn.commit.called


def test_claim_unprocessed_downloads_prefers_tier1_after_floor():
    """0단계를 넘긴 뒤에는 tier=1(시드 채널)이 tier<>1보다 우선한다
    (2026-08-27, "고tier 채널을 빨리 이용하고 싶다"는 요청). 임계값은
    tier=1 채널들의 현재 claimed_count 최솟값 + round_window로 매 호출마다
    새로 계산돼, tier=1 안에서도 한 채널이 영구 독점하지 못한다."""
    sm = _make_sm()
    sm._mock_cur.fetchone.return_value = {"m": 5}  # tier=1 채널들의 claimed_count 최솟값
    sm._mock_cur.fetchall.side_effect = [
        [],  # 0단계: 후보 없음(모든 채널이 이미 최저선을 넘김)
        [{"job_id": 10, "episode_url": "http://x.com/ep10", "local_path": "/d/10.mp3",
          "channel_id": 99, "source_type": "podcast", "license_status": "unknown"}],
    ]

    result = sm.claim_unprocessed_downloads(limit=1, round_window=3)

    assert [j["job_id"] for j in result] == [10]
    execute_calls = sm._mock_cur.execute.call_args_list
    job_select_calls = [c for c in execute_calls if "from jobs j" in c[0][0].lower()]
    assert len(job_select_calls) == 2  # 0단계 + 1단계(tier=1) — 2단계는 안 감
    assert "c.tier = 1" in job_select_calls[1][0][0]
    # 임계값 = MIN(5) + round_window(3) = 8
    assert job_select_calls[1][0][1][1] == 8


# ── increment_channel_processed_count (채널 수율 샘플링 카운터, 2026-08-27) ──

def test_increment_channel_processed_count_updates_by_channel_id():
    sm = _make_sm()

    sm.increment_channel_processed_count(channel_id=42)

    sql_text, params = sm._mock_cur.execute.call_args_list[0][0]
    assert "processed_count = processed_count + 1" in sql_text
    assert params == (42,)
    assert sm._mock_conn.commit.called


# ── insert_segment (segments 테이블 병행 기록, 2026-08-23) ────────────────

def test_insert_segment_uses_on_duplicate_key_upsert():
    """audio_path UNIQUE라 같은 job 재처리 시 덮어쓰기(idempotent)여야 함."""
    sm = _make_sm()

    sm.insert_segment(
        job_id=1, channel_id=2, seg_index=0, speaker_id="ch2_SPEAKER_00",
        source_type="radio", audio_path="/x/1_0_ch2_SPEAKER_00.flac",
        transcript="안녕", start_time=0.0, end_time=1.5,
        source_url="http://x.com/ep1",
    )

    sql_text = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "insert into segments" in sql_text.lower()
    assert "on duplicate key update" in sql_text.lower()
    assert sm._mock_conn.commit.called


def test_insert_segment_passes_all_fields_as_params():
    sm = _make_sm()

    sm.insert_segment(
        job_id=1, channel_id=2, seg_index=3, speaker_id="ch2_SPEAKER_01",
        source_type="podcast", audio_path="/x/1_3_ch2_SPEAKER_01.flac",
        transcript="테스트", start_time=1.0, end_time=4.25,
        source_url="http://x.com/ep2", file_size_bytes=12345,
        snr_before=36.0, snr_after=38.5, license_status="cc_by",
        verbatim_flag=False,
    )

    params = sm._mock_cur.execute.call_args_list[0][0][1]
    assert params == (
        1, 2, 3, "ch2_SPEAKER_01", "podcast",
        "/x/1_3_ch2_SPEAKER_01.flac", "테스트", 1.0, 4.25,
        12345, 36.0, 38.5, "cc_by", "http://x.com/ep2", False,
        False, False, None,  # demucs_removed, sepreformer_applied, language (기본값)
    )


def test_insert_segment_passes_demucs_and_sepreformer_flags():
    """demucs_removed/sepreformer_applied(2026-08-27) — 모니터링에서
    음악제거/overlap분리된 세그먼트만 골라 듣거나, 이 둘을 제외하고
    수율을 계산하는 데 씀. 소믈리에 세그먼트의 "demucs"/"sepreformer"
    필드를 그대로 옮겨온다."""
    sm = _make_sm()

    sm.insert_segment(
        job_id=1, channel_id=2, seg_index=0, speaker_id="ch2_SPEAKER_00",
        source_type="radio", audio_path="/x/1_0_ch2_SPEAKER_00.flac",
        transcript="안녕", start_time=0.0, end_time=1.5,
        source_url="http://x.com/ep1",
        demucs_removed=True, sepreformer_applied=True,
    )

    sql_text, params = sm._mock_cur.execute.call_args_list[0][0]
    assert "demucs_removed" in sql_text.lower()
    assert "sepreformer_applied" in sql_text.lower()
    assert params[-3:] == (True, True, None)


def test_insert_segment_passes_language():
    """language(2026-08-27) — 언어 게이트 적용 후 처리분은 항상 "ko"만
    들어옴(비한국어는 ASR 자체가 스킵돼 segments 행이 안 생김). 과거 데이터
    백필(backfill_language.py)에서만 ko 아닌 값이 들어올 수 있음."""
    sm = _make_sm()

    sm.insert_segment(
        job_id=1, channel_id=2, seg_index=0, speaker_id="ch2_SPEAKER_00",
        source_type="radio", audio_path="/x/1_0_ch2_SPEAKER_00.flac",
        transcript="안녕", start_time=0.0, end_time=1.5,
        source_url="http://x.com/ep1",
        language="ko",
    )

    sql_text, params = sm._mock_cur.execute.call_args_list[0][0]
    assert "language" in sql_text.lower()
    assert params[-1] == "ko"


# ── jobs_done_for_duration_backfill / set_job_duration (2026-08-28) ─────────
# 실측: RSS/yt-dlp 메타데이터 우선 방식이 라디오 소스에서 duration_sec의
# 38.3%를 NULL로 남기고 일부는 실제 파일과 수 초 어긋나게 했다 — 다운로드
# 완료 시점에 ffprobe로 실측하는 방식(admin --backfill-durations)으로
# 통일하기 위한 백필 대상 조회/갱신 메서드.

def test_jobs_done_for_duration_backfill_returns_rows():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = [{"job_id": 1, "local_path": "/a.mp3"}]

    result = sm.jobs_done_for_duration_backfill()

    assert result == [{"job_id": 1, "local_path": "/a.mp3"}]
    select_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "stage='download'" in select_sql
    assert "status='done'" in select_sql
    assert "local_path IS NOT NULL" in select_sql


def test_jobs_done_for_duration_backfill_only_missing_filters_null_duration():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.jobs_done_for_duration_backfill(only_missing=True)

    select_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "duration_sec IS NULL" in select_sql


def test_jobs_done_for_duration_backfill_omits_duration_filter_by_default():
    """only_missing=False(기본)면 이미 duration_sec이 있는 job도 재측정
    대상에 포함돼야 한다 — RSS 오기재로 값은 있지만 틀린 경우까지 통일."""
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.jobs_done_for_duration_backfill()

    select_sql = sm._mock_cur.execute.call_args_list[0][0][0]
    assert "duration_sec IS NULL" not in select_sql


def test_jobs_done_for_duration_backfill_filters_by_source_type():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.jobs_done_for_duration_backfill(source_type="radio")

    select_sql, params = sm._mock_cur.execute.call_args_list[0][0]
    assert "c.source_type=%s" in select_sql
    assert "radio" in params


def test_jobs_done_for_duration_backfill_applies_limit():
    sm = _make_sm()
    sm._mock_cur.fetchall.return_value = []

    sm.jobs_done_for_duration_backfill(limit=100)

    select_sql, params = sm._mock_cur.execute.call_args_list[0][0]
    assert "LIMIT %s" in select_sql
    assert 100 in params


def test_set_job_duration_updates_and_commits():
    sm = _make_sm()

    sm.set_job_duration(job_id=42, duration_sec=316.83)

    update_sql, params = sm._mock_cur.execute.call_args_list[0][0]
    assert "UPDATE jobs SET duration_sec" in update_sql
    assert params == (316.83, 42)
    sm._mock_conn.commit.assert_called_once()
