"""error_map.py 단위 테스트."""
from __future__ import annotations

from crawl_speech_collector.error_map import classify_channel_error, classify_download_error


def test_classify_channel_error_playlist_not_found_is_channel_gone_permanent():
    """2026-08-24: YouTube Data API가 삭제된 채널에 주는 에러
    (playlistNotFound)도 yt-dlp의 "This channel does not exist"와 동일하게
    CHANNEL_GONE(영구, tier=99)으로 분류돼야 한다 — 안 그러면 tier=10(3개월
    재조사)으로 잘못 빠져 영원히 재시도 대상으로 남는다."""
    cat = classify_channel_error("YouTube 채널 접근 실패 (playlistNotFound, playlist=UUxxx): {...}")
    assert cat.code == "CHANNEL_GONE"
    assert cat.permanent is True


def test_classify_channel_error_legacy_message_still_matches():
    cat = classify_channel_error("YouTube 채널 접근 실패: This channel does not exist")
    assert cat.code == "CHANNEL_GONE"


def test_classify_download_error_unknown_for_none():
    assert classify_download_error(None).code == "UNKNOWN"
