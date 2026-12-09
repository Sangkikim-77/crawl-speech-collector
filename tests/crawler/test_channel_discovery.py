"""ChannelDiscovery 단위 테스트."""
from __future__ import annotations

import io
import time
import urllib.error
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from crawl_speech_collector.crawler.channel_discovery import (
    ChannelDiscovery,
    _extract_uc_channel_id,
    _parse_entry_pubdate,
    _parse_itunes_duration,
    _playlist_items_to_urls,
)
from crawl_speech_collector.exceptions import ChannelUnreachableError, YouTubeQuotaExceededError


# ── _parse_itunes_duration ───────────────────────────────────────────────────

def test_parse_itunes_duration_hms():
    assert _parse_itunes_duration("01:30:00") == 5400.0


def test_parse_itunes_duration_ms():
    assert _parse_itunes_duration("05:30") == 330.0


def test_parse_itunes_duration_bare_seconds():
    assert _parse_itunes_duration("120") == 120.0


def test_parse_itunes_duration_rejects_implausibly_large_value():
    """실측(2026-08-22): KudoCast RSS 피드가 <itunes:duration>에 재생시간
    대신 파일 바이트 크기(51266300, 약 48.9MB)를 잘못 넣어둬서 콜론 없는
    순수 숫자 분기가 그대로 14240시간을 반환 — 채널 collected_hours 집계를
    통째로 왜곡시켰다. 하루(86400초)를 넘으면 버려야 한다."""
    assert _parse_itunes_duration("51266300") is None


def test_parse_itunes_duration_rejects_non_positive():
    assert _parse_itunes_duration("0") is None
    assert _parse_itunes_duration("-5") is None


def _make_entry(enclosures=None, link=None, itunes_duration="", published_parsed=None):
    return SimpleNamespace(
        get=lambda key, default=None: {
            "enclosures": enclosures,
            "link": link,
            "itunes_duration": itunes_duration,
            "published_parsed": published_parsed,
        }.get(key, default),
        enclosures=enclosures or [],
        link=link,
    )


def test_fetch_rss_episodes_uses_enclosure_url():
    entry = _make_entry(enclosures=[{"href": "https://example.com/ep1.mp3"}])
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [entry]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        urls = discovery._fetch_rss_episodes("https://example.com/feed.xml")

    assert urls == ["https://example.com/ep1.mp3"]


def test_fetch_rss_episodes_rejects_non_url_link_fallback():
    """망가진 피드가 <link>에 순수 텍스트(제목 등)를 넣어둔 경우 —
    실측(2026-08-21): "'태양 에너지'"가 그대로 episode_url로 들어가 매
    사이클 헛재시도(HTTP 404류)를 유발했다. URL 형식이 아니면 버려야 한다."""
    bad_entry = _make_entry(enclosures=[], link="'태양 에너지'")
    good_entry = _make_entry(enclosures=[], link="https://example.com/real.mp3")
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [bad_entry, good_entry]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        urls = discovery._fetch_rss_episodes("https://example.com/feed.xml")

    assert urls == ["https://example.com/real.mp3"]


def test_fetch_rss_episodes_returns_full_feed_not_truncated():
    """실측(2026-08-24): 856개 채널이 예전 limit 절단(65/105개 등) 때문에
    오래된 백카탈로그를 영원히 못 보는 상태로 멈춰있었다 — feedparser가
    피드 전체를 이미 한 번의 요청으로 받아오므로, 로컬 절단은 순수 낭비였다.
    limit 없이 피드에 있는 엔트리 전부를 반환해야 한다(절단은 호출부의
    filter_new_episodes 이후로 옮김)."""
    entries = [_make_entry(enclosures=[{"href": f"https://example.com/ep{i}.mp3"}])
               for i in range(200)]
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = entries

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        urls = discovery._fetch_rss_episodes("https://example.com/feed.xml")

    assert len(urls) == 200


# ── RSS 워터마크(2026-08-24) ──────────────────────────────────────────────────

def _struct_time(dt: datetime) -> time.struct_time:
    # dt.timetuple()은 타임존 변환 없이 y/m/d/h/m/s 필드를 그대로 struct_time으로
    # 만든다 — _parse_entry_pubdate가 calendar.timegm(UTC로 간주)으로 되돌리므로
    # 이렇게 해야 로컬 타임존과 무관하게 dt와 정확히 왕복된다.
    return dt.timetuple()


def test_parse_entry_pubdate_extracts_published_parsed():
    dt = datetime(2026, 1, 15, 3, 0, 0)
    entry = _make_entry(link="https://x.com/e.mp3", published_parsed=_struct_time(dt))
    assert _parse_entry_pubdate(entry) == dt


def test_parse_entry_pubdate_returns_none_when_missing():
    entry = _make_entry(link="https://x.com/e.mp3")
    assert _parse_entry_pubdate(entry) is None


def _dated_entry(url: str, dt: datetime | None):
    return _make_entry(
        enclosures=[{"href": url}],
        published_parsed=_struct_time(dt) if dt else None,
    )


def test_fetch_rss_episodes_first_crawl_no_watermark_checks_everything():
    """synced_before=None(첫 크롤)이면 워터마크 없이 전체를 jobs와 대조한다 —
    기존 동작 그대로 유지."""
    old = _dated_entry("https://x.com/old.mp3", datetime(2020, 1, 1))
    new = _dated_entry("https://x.com/new.mp3", datetime(2026, 1, 1))
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [old, new]
    sm = MagicMock()
    sm.get_pending_episodes.return_value = ["https://x.com/new.mp3"]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        urls = discovery._fetch_rss_episodes(
            "https://x.com/feed.xml", sm=sm, channel_id=1, synced_before=None)

    checked = sm.get_pending_episodes.call_args[0][1]
    assert set(checked) == {"https://x.com/old.mp3", "https://x.com/new.mp3"}
    assert urls == ["https://x.com/new.mp3"]


def test_fetch_rss_episodes_skips_jobs_lookup_for_urls_below_watermark():
    old = _dated_entry("https://x.com/old.mp3", datetime(2020, 1, 1))
    new = _dated_entry("https://x.com/new.mp3", datetime(2026, 1, 1))
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [old, new]
    sm = MagicMock()
    sm.get_pending_episodes.return_value = []

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        discovery._fetch_rss_episodes(
            "https://x.com/feed.xml", sm=sm, channel_id=1,
            synced_before=datetime(2025, 1, 1))

    checked = sm.get_pending_episodes.call_args[0][1]
    assert checked == ["https://x.com/new.mp3"]  # old.mp3는 대조 쿼리에서 아예 빠짐


def test_fetch_rss_episodes_entries_without_date_always_checked():
    """발행일을 못 뽑는 엔트리는 워터마크와 무관하게 항상 대조 대상에 포함
    (안전한 기본값 — 잘못 건너뛰는 것보다 낫다)."""
    no_date = _dated_entry("https://x.com/nodate.mp3", None)
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [no_date]
    sm = MagicMock()
    sm.get_pending_episodes.return_value = ["https://x.com/nodate.mp3"]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        discovery._fetch_rss_episodes(
            "https://x.com/feed.xml", sm=sm, channel_id=1,
            synced_before=datetime(2099, 1, 1))  # 미래로 설정해도

    checked = sm.get_pending_episodes.call_args[0][1]
    assert checked == ["https://x.com/nodate.mp3"]


def test_fetch_rss_episodes_advances_watermark_to_oldest_pending():
    done = _dated_entry("https://x.com/done.mp3", datetime(2025, 6, 1))
    pending = _dated_entry("https://x.com/pending.mp3", datetime(2025, 8, 1))
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [done, pending]
    sm = MagicMock()
    sm.get_pending_episodes.return_value = ["https://x.com/pending.mp3"]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        discovery._fetch_rss_episodes(
            "https://x.com/feed.xml", sm=sm, channel_id=7, synced_before=None)

    sm.update_rss_watermark.assert_called_once_with(7, datetime(2025, 8, 1))


def test_fetch_rss_episodes_all_done_advances_watermark_to_full_range():
    """이번에 확인한 게 전부 done/failed_permanent면(pending 없음), 확인한
    것 중 가장 오래된 발행일까지 워터마크를 전진 — "여기까지는 다 확인했다"."""
    a = _dated_entry("https://x.com/a.mp3", datetime(2025, 1, 1))
    b = _dated_entry("https://x.com/b.mp3", datetime(2025, 3, 1))
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [a, b]
    sm = MagicMock()
    sm.get_pending_episodes.return_value = []  # 전부 이미 처리됨

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        discovery._fetch_rss_episodes(
            "https://x.com/feed.xml", sm=sm, channel_id=7, synced_before=None)

    sm.update_rss_watermark.assert_called_once_with(7, datetime(2025, 1, 1))


def test_fetch_rss_episodes_does_not_regress_watermark():
    """새로 계산된 워터마크가 기존 값보다 안 앞서면 갱신 호출 자체를 생략."""
    pending = _dated_entry("https://x.com/pending.mp3", datetime(2024, 1, 1))
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [pending]
    sm = MagicMock()
    sm.get_pending_episodes.return_value = ["https://x.com/pending.mp3"]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        discovery._fetch_rss_episodes(
            "https://x.com/feed.xml", sm=sm, channel_id=7,
            synced_before=datetime(2025, 1, 1))  # 이미 이 값이 더 최신

    sm.update_rss_watermark.assert_not_called()


def test_fetch_rss_episodes_without_sm_keeps_legacy_behavior():
    """sm=None이면 워터마크/대조 없이 전체를 그대로 반환 — 기존 테스트/호출부 호환."""
    old = _dated_entry("https://x.com/old.mp3", datetime(2020, 1, 1))
    fake_feed = MagicMock()
    fake_feed.get.side_effect = lambda k, default=None: False if k == "bozo" else default
    fake_feed.entries = [old]

    with patch("feedparser.parse", return_value=fake_feed):
        discovery = ChannelDiscovery()
        urls = discovery._fetch_rss_episodes("https://x.com/feed.xml")

    assert urls == ["https://x.com/old.mp3"]


# ── discover_new() keyword_stats 수집 (2026-08-24) ────────────────────────────

def test_discover_new_returns_per_keyword_youtube_stats():
    """탐색 키워드 고갈 감지용 — discover_new()가 로그에만 찍던 키워드별
    (검색결과/신규채널) 성과를 stats["keyword_stats"]로도 반환해야
    keyword_stats 테이블에 저장할 수 있다."""
    discovery = ChannelDiscovery()

    fake_entries = [
        {"channel_url": "https://www.youtube.com/channel/UCaaa", "channel": "채널A"},
        {"channel_url": "https://www.youtube.com/channel/UCbbb", "channel": "채널B"},
    ]
    fake_ydl = MagicMock()
    fake_ydl.__enter__.return_value = fake_ydl
    fake_ydl.extract_info.return_value = {"entries": fake_entries}

    with patch.object(discovery, "_discover_broadcaster_shows", return_value=[]), \
         patch.object(discovery, "_discover_apple_podcasts", return_value=([], {})), \
         patch.object(discovery, "_discover_apple_charts", return_value=([], {})), \
         patch("crawl_speech_collector.crawler.channel_discovery.youtube_cooldown") as mock_cooldown, \
         patch("yt_dlp.YoutubeDL", return_value=fake_ydl), \
         patch.object(discovery, "detect_youtube_license", return_value="unknown"):
        mock_cooldown.active.return_value = False
        _, stats = discovery.discover_new(
            {"경제": ["경제 팟캐스트 토크"]}, known_urls=set(), limit_per_category=5)

    yt_stats = [s for s in stats["keyword_stats"] if s["source"] == "youtube"]
    assert yt_stats == [{
        "source": "youtube", "category": "경제", "keyword": "경제 팟캐스트 토크",
        "raw_hits": 2, "new_reg": 2,
    }]


def test_discover_new_keyword_stats_reflects_per_keyword_cap():
    """카테고리당 상한(limit_per_category)에 걸려 일부만 신규로 잡혀도,
    raw_hits는 검색결과 전체, new_reg는 실제 채택된 개수만 반영해야 한다."""
    discovery = ChannelDiscovery()
    fake_entries = [
        {"channel_url": f"https://www.youtube.com/channel/UC{i}", "channel": f"채널{i}"}
        for i in range(5)
    ]
    fake_ydl = MagicMock()
    fake_ydl.__enter__.return_value = fake_ydl
    fake_ydl.extract_info.return_value = {"entries": fake_entries}

    with patch.object(discovery, "_discover_broadcaster_shows", return_value=[]), \
         patch.object(discovery, "_discover_apple_podcasts", return_value=([], {})), \
         patch.object(discovery, "_discover_apple_charts", return_value=([], {})), \
         patch("crawl_speech_collector.crawler.channel_discovery.youtube_cooldown") as mock_cooldown, \
         patch("yt_dlp.YoutubeDL", return_value=fake_ydl), \
         patch.object(discovery, "detect_youtube_license", return_value="unknown"):
        mock_cooldown.active.return_value = False
        _, stats = discovery.discover_new(
            {"경제": ["경제 키워드"]}, known_urls=set(), limit_per_category=2)

    yt_stats = [s for s in stats["keyword_stats"] if s["source"] == "youtube"]
    assert yt_stats == [{
        "source": "youtube", "category": "경제", "keyword": "경제 키워드",
        "raw_hits": 5, "new_reg": 2,
    }]


# ── _rss_license_and_language: DB 영속 캐시(sm) 연동 ──────────────────────────

def test_rss_license_and_language_uses_db_cache_before_network():
    """sm.get_cached_rss_info가 값을 주면 feedparser.parse는 호출되지 않아야 함
    (2026-08-22: 컨테이너 재시작마다 in-memory 캐시가 날아가 매번 재조회하던
    문제를 DB 캐시로 해결)."""
    discovery = ChannelDiscovery()
    sm = MagicMock()
    sm.get_cached_rss_info.return_value = ("cc_by", "ko")

    with patch("feedparser.parse") as mock_parse:
        result = discovery._rss_license_and_language("https://example.com/feed.xml", sm=sm)

    assert result == ("cc_by", "ko")
    mock_parse.assert_not_called()


def test_rss_license_and_language_writes_through_to_db_cache_on_fresh_fetch():
    discovery = ChannelDiscovery()
    sm = MagicMock()
    sm.get_cached_rss_info.return_value = None
    fake_feed = MagicMock()
    fake_feed.get.return_value = {"language": "ko", "rights": "", "copyright": ""}

    with patch("feedparser.parse", return_value=fake_feed):
        result = discovery._rss_license_and_language("https://example.com/feed.xml", sm=sm)

    assert result[1] == "ko"
    sm.cache_rss_info.assert_called_once()
    assert sm.cache_rss_info.call_args[0][0] == "https://example.com/feed.xml"


def test_rss_license_and_language_db_cache_failure_falls_back_to_network():
    """sm 쪽 DB 조회가 예외를 던져도(연결 끊김 등) 전체 discover 사이클이
    죽지 않고 평소처럼 네트워크로 폴백해야 함."""
    discovery = ChannelDiscovery()
    sm = MagicMock()
    sm.get_cached_rss_info.side_effect = Exception("DB down")
    fake_feed = MagicMock()
    fake_feed.get.return_value = {"language": "en", "rights": "", "copyright": ""}

    with patch("feedparser.parse", return_value=fake_feed):
        result = discovery._rss_license_and_language("https://example.com/feed.xml", sm=sm)

    assert result[1] == "en"


def test_rss_license_and_language_works_without_sm():
    discovery = ChannelDiscovery()
    fake_feed = MagicMock()
    fake_feed.get.return_value = {"language": "ko", "rights": "", "copyright": ""}

    with patch("feedparser.parse", return_value=fake_feed):
        result = discovery._rss_license_and_language("https://example.com/feed.xml")

    assert result[1] == "ko"


# ── _fetch_rss_info_parallel ──────────────────────────────────────────────────

def test_fetch_rss_info_parallel_dedups_urls():
    discovery = ChannelDiscovery()
    urls = ["https://a.com/f.xml", "https://b.com/f.xml", "https://a.com/f.xml"]

    with patch.object(discovery, "_rss_license_and_language",
                       side_effect=lambda u, sm=None: (u, "ko")) as mock_fetch:
        result = discovery._fetch_rss_info_parallel(urls, sm=None)

    assert mock_fetch.call_count == 2  # 중복 제거 후 unique URL 2개만 조회
    assert result["https://a.com/f.xml"] == ("https://a.com/f.xml", "ko")
    assert result["https://b.com/f.xml"] == ("https://b.com/f.xml", "ko")


def test_fetch_rss_info_parallel_returns_empty_for_empty_input():
    discovery = ChannelDiscovery()
    assert discovery._fetch_rss_info_parallel([], sm=None) == {}


# ── YouTube Data API v3 백카탈로그 (2026-08-24) ───────────────────────────────

def test_extract_uc_channel_id_matches_channel_form():
    assert _extract_uc_channel_id("https://www.youtube.com/channel/UCabc123XYZ") == "UCabc123XYZ"


def test_extract_uc_channel_id_returns_none_for_handle_url():
    assert _extract_uc_channel_id("https://www.youtube.com/@some_handle") is None


def test_playlist_items_to_urls_extracts_video_ids():
    resp = {"items": [
        {"contentDetails": {"videoId": "aaa"}},
        {"contentDetails": {"videoId": "bbb"}},
        {"contentDetails": {}},  # videoId 없는 항목은 스킵
    ]}
    assert _playlist_items_to_urls(resp) == [
        "https://www.youtube.com/watch?v=aaa",
        "https://www.youtube.com/watch?v=bbb",
    ]


def _yt_url(uc_id="UCabc123XYZ"):
    return f"https://www.youtube.com/channel/{uc_id}"


def test_fetch_youtube_episodes_routes_to_legacy_without_uc_id():
    discovery = ChannelDiscovery()
    with patch.object(discovery, "_fetch_youtube_episodes_legacy", return_value=["legacy"]) as mock_legacy, \
         patch.object(discovery, "_call_youtube_playlist_items") as mock_api, \
         patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake-key"}):
        result = discovery._fetch_youtube_episodes("https://www.youtube.com/@handle", 10)

    assert result == ["legacy"]
    mock_legacy.assert_called_once()
    mock_api.assert_not_called()


def test_fetch_youtube_episodes_routes_to_legacy_without_api_key():
    discovery = ChannelDiscovery()
    with patch.object(discovery, "_fetch_youtube_episodes_legacy", return_value=["legacy"]) as mock_legacy, \
         patch.object(discovery, "_call_youtube_playlist_items") as mock_api, \
         patch.dict("os.environ", {}, clear=True):
        result = discovery._fetch_youtube_episodes(_yt_url(), 10)

    assert result == ["legacy"]
    mock_legacy.assert_called_once()
    mock_api.assert_not_called()


def test_fetch_youtube_episodes_first_crawl_makes_single_call_and_stores_front_token():
    """page_token=None(첫 크롤)이면 백카탈로그는 아직 못 걸었으니 최신 페이지
    1회 호출만 하고, 다음 사이클을 위해 그 nextPageToken만 커서로 저장한다."""
    discovery = ChannelDiscovery()
    sm = MagicMock()
    front_resp = {"items": [{"contentDetails": {"videoId": "v1"}}], "nextPageToken": "PAGE2"}

    with patch.object(discovery, "_call_youtube_playlist_items", return_value=front_resp) as mock_api, \
         patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake-key"}):
        urls = discovery._fetch_youtube_episodes(
            _yt_url(), 25, sm=sm, channel_id=42, page_token=None, backlog_synced=False)

    assert urls == ["https://www.youtube.com/watch?v=v1"]
    assert mock_api.call_count == 1
    sm.update_youtube_pagination.assert_called_once_with(42, "PAGE2", False)


def test_fetch_youtube_episodes_subsequent_crawl_combines_front_and_backlog():
    discovery = ChannelDiscovery()
    sm = MagicMock()
    front_resp = {"items": [{"contentDetails": {"videoId": "new1"}}], "nextPageToken": "PAGE2"}
    backlog_resp = {"items": [{"contentDetails": {"videoId": "old1"}}], "nextPageToken": "PAGE3"}

    with patch.object(discovery, "_call_youtube_playlist_items",
                       side_effect=[front_resp, backlog_resp]) as mock_api, \
         patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake-key"}):
        urls = discovery._fetch_youtube_episodes(
            _yt_url(), 25, sm=sm, channel_id=42, page_token="PAGE2", backlog_synced=False)

    assert urls == [
        "https://www.youtube.com/watch?v=new1",
        "https://www.youtube.com/watch?v=old1",
    ]
    assert mock_api.call_count == 2
    # 백카탈로그 호출은 저장된 커서(PAGE2)로, 최신 확인 호출은 pageToken 없이
    assert mock_api.call_args_list[0].args[1] is None
    assert mock_api.call_args_list[1].args[1] == "PAGE2"
    sm.update_youtube_pagination.assert_called_once_with(42, "PAGE3", False)


def test_fetch_youtube_episodes_backlog_exhausted_marks_synced():
    """실측 근거(2026-08-24 설계): 백카탈로그 커서의 nextPageToken이 없어지면
    과거 전체를 한 바퀴 다 돈 것 — backlog_synced=True로 전환, 커서는 비운다."""
    discovery = ChannelDiscovery()
    sm = MagicMock()
    front_resp = {"items": [], "nextPageToken": "PAGE50"}
    backlog_resp = {"items": [{"contentDetails": {"videoId": "oldest"}}]}  # nextPageToken 없음

    with patch.object(discovery, "_call_youtube_playlist_items",
                       side_effect=[front_resp, backlog_resp]), \
         patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake-key"}):
        discovery._fetch_youtube_episodes(
            _yt_url(), 25, sm=sm, channel_id=42, page_token="PAGE49", backlog_synced=False)

    sm.update_youtube_pagination.assert_called_once_with(42, None, True)


def test_fetch_youtube_episodes_already_synced_makes_single_call_only():
    """backlog_synced=True인 채널은 매 사이클 최신 페이지 1회만 확인 —
    2026-08-24 설계의 핵심(큰 채널이 매 사이클 전체를 다시 보지 않도록)."""
    discovery = ChannelDiscovery()
    sm = MagicMock()
    front_resp = {"items": [{"contentDetails": {"videoId": "newest"}}], "nextPageToken": "IGNORED"}

    with patch.object(discovery, "_call_youtube_playlist_items", return_value=front_resp) as mock_api, \
         patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake-key"}):
        urls = discovery._fetch_youtube_episodes(
            _yt_url(), 25, sm=sm, channel_id=42, page_token=None, backlog_synced=True)

    assert urls == ["https://www.youtube.com/watch?v=newest"]
    assert mock_api.call_count == 1
    sm.update_youtube_pagination.assert_not_called()


def test_fetch_youtube_episodes_quota_exceeded_falls_back_to_legacy():
    discovery = ChannelDiscovery()
    sm = MagicMock()

    with patch.object(discovery, "_call_youtube_playlist_items",
                       side_effect=YouTubeQuotaExceededError("quota")), \
         patch.object(discovery, "_fetch_youtube_episodes_legacy", return_value=["legacy"]) as mock_legacy, \
         patch.dict("os.environ", {"YOUTUBE_API_KEY": "fake-key"}):
        urls = discovery._fetch_youtube_episodes(_yt_url(), 25, sm=sm, channel_id=42)

    assert urls == ["legacy"]
    mock_legacy.assert_called_once()
    sm.update_youtube_pagination.assert_not_called()


def _http_error(code: int, body: dict) -> urllib.error.HTTPError:
    import json
    fp = io.BytesIO(json.dumps(body).encode("utf-8"))
    return urllib.error.HTTPError(url="https://x", code=code, msg="err", hdrs=None, fp=fp)


def test_call_youtube_playlist_items_quota_exceeded_raises_dedicated_error():
    discovery = ChannelDiscovery()
    err = _http_error(403, {"error": {"errors": [{"reason": "quotaExceeded"}]}})

    with patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(YouTubeQuotaExceededError):
            discovery._call_youtube_playlist_items("UUabc", None, 25, "fake-key")


def test_call_youtube_playlist_items_playlist_not_found_raises_channel_unreachable():
    """채널 삭제 시그널 — error_map.CHANNEL_GONE이 "playlistNotFound"를
    인식해야 tier=99(영구차단)로 가지, tier=10(3개월 재조사)로 잘못 빠지지 않는다."""
    discovery = ChannelDiscovery()
    err = _http_error(404, {"error": {"errors": [{"reason": "playlistNotFound"}]}})

    with patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(ChannelUnreachableError, match="playlistNotFound"):
            discovery._call_youtube_playlist_items("UUabc", None, 25, "fake-key")


def test_fetch_rss_info_parallel_isolates_per_url_failure():
    """URL 하나가 예외를 던져도 나머지 URL 결과는 정상 반환돼야 함."""
    discovery = ChannelDiscovery()
    urls = ["https://ok.com/f.xml", "https://bad.com/f.xml"]

    def fake_fetch(u, sm=None):
        if "bad" in u:
            raise Exception("timeout")
        return ("proprietary", "ko")

    with patch.object(discovery, "_rss_license_and_language", side_effect=fake_fetch):
        result = discovery._fetch_rss_info_parallel(urls, sm=None)

    assert result["https://ok.com/f.xml"] == ("proprietary", "ko")
    assert result["https://bad.com/f.xml"] == ("unknown", "")
