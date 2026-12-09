"""youtube_gate.py 단위 테스트."""
from __future__ import annotations

import os
from unittest.mock import patch

from crawl_speech_collector.youtube_gate import apply_cookies_if_bot_detected


def test_apply_cookies_noop_when_bot_not_detected(tmp_path):
    """봇 감지 전엔 쿠키를 아예 안 건드린다 — cookiefile 키 자체가 안 생김."""
    ydl_opts = {}
    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag:
        mock_flag.is_set.return_value = False
        with apply_cookies_if_bot_detected(ydl_opts):
            assert "cookiefile" not in ydl_opts


def test_apply_cookies_noop_when_master_file_missing(tmp_path):
    ydl_opts = {}
    missing = str(tmp_path / "does_not_exist.txt")
    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag, \
         patch.dict(os.environ, {"YT_COOKIES_FILE": missing}):
        mock_flag.is_set.return_value = True
        with apply_cookies_if_bot_detected(ydl_opts):
            assert "cookiefile" not in ydl_opts


def test_apply_cookies_copies_master_to_isolated_temp_file(tmp_path):
    """실측(2026-08-24): 여러 워커가 마스터 쿠키 파일을 직접 공유하면 동시
    읽기/쓰기 레이스로 파싱 에러가 났다 — 매 호출마다 격리된 사본을 써야
    한다. 사본 경로는 마스터와 달라야 하고, 내용은 마스터와 동일해야 한다."""
    master = tmp_path / "cookies.txt"
    master.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tfoo\tbar\n")

    ydl_opts = {}
    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag, \
         patch.dict(os.environ, {"YT_COOKIES_FILE": str(master)}):
        mock_flag.is_set.return_value = True
        with apply_cookies_if_bot_detected(ydl_opts):
            tmp_cookie_path = ydl_opts["cookiefile"]
            assert tmp_cookie_path != str(master)
            assert os.path.isfile(tmp_cookie_path)
            assert open(tmp_cookie_path, encoding="utf-8").read() == master.read_text()
        # with 블록을 나오면 임시 사본은 삭제돼야 한다.
        assert not os.path.isfile(tmp_cookie_path)
        # 마스터 원본은 절대 안 건드림.
        assert master.read_text() == "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tfoo\tbar\n"


def test_apply_cookies_skips_non_youtube_url(tmp_path):
    """실측(2026-08-24): crawler.py의 _download()가 유튜브/팟캐스트/라디오를
    전부 같은 경로로 다운로드하는데, url 체크 없이 무조건 쿠키를 붙이고
    있었다 — 봇감지가 한 번 뜨면 라디오/팟캐스트 다운로드에도 전혀 무관한
    유튜브 쿠키가 계속 붙어 라디오 워커 로그에도 쿠키 에러가 섞였다."""
    master = tmp_path / "cookies.txt"
    master.write_text("dummy")
    ydl_opts = {}
    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag, \
         patch.dict(os.environ, {"YT_COOKIES_FILE": str(master)}):
        mock_flag.is_set.return_value = True
        with apply_cookies_if_bot_detected(ydl_opts, url="http://kbs.co.kr/radio/ep1.mp3"):
            assert "cookiefile" not in ydl_opts


def test_apply_cookies_applies_for_youtube_url(tmp_path):
    master = tmp_path / "cookies.txt"
    master.write_text("dummy")
    ydl_opts = {}
    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag, \
         patch.dict(os.environ, {"YT_COOKIES_FILE": str(master)}):
        mock_flag.is_set.return_value = True
        with apply_cookies_if_bot_detected(ydl_opts, url="https://www.youtube.com/watch?v=abc"):
            assert "cookiefile" in ydl_opts


def test_apply_cookies_applies_when_url_not_given():
    """channel_discovery.py의 3개 호출부는 애초에 유튜브 전용 함수 안에서만
    쓰이므로 url 인자를 안 넘겨도(기본값 None) 항상 붙어야 한다(하위 호환)."""
    ydl_opts = {}
    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag:
        mock_flag.is_set.return_value = False  # 봇감지 전이라 어차피 안 붙음 — 인자 없이도 에러 안 나는지만 확인
        with apply_cookies_if_bot_detected(ydl_opts):
            assert "cookiefile" not in ydl_opts


def test_apply_cookies_cleans_up_temp_file_even_on_exception(tmp_path):
    """with 블록 안에서 예외가 나도(예: yt-dlp 다운로드 실패) 임시 사본은
    반드시 정리돼야 한다 — 안 그러면 워커가 계속 도는 동안 임시파일이 쌓임."""
    master = tmp_path / "cookies.txt"
    master.write_text("dummy")
    ydl_opts = {}

    with patch("crawl_speech_collector.youtube_gate.bot_detected_flag") as mock_flag, \
         patch.dict(os.environ, {"YT_COOKIES_FILE": str(master)}):
        mock_flag.is_set.return_value = True
        tmp_cookie_path = None
        try:
            with apply_cookies_if_bot_detected(ydl_opts):
                tmp_cookie_path = ydl_opts["cookiefile"]
                raise RuntimeError("simulated yt-dlp failure")
        except RuntimeError:
            pass
        assert tmp_cookie_path is not None
        assert not os.path.isfile(tmp_cookie_path)
