"""
Crawler._download()의 duration_sec 측정 로직 단위 테스트.

실측(2026-08-28): 라디오 소스 jobs.duration_sec의 38.3%가 NULL, 일부는 RSS
<itunes:duration> 태그 오기재로 실제 파일과 수 초 어긋나 있었다 — 다운로드가
끝난 실제 로컬 파일을 ffprobe로 직접 재는 것만이 신뢰 가능한 값이므로, 이를
최우선 순위로 사용하고 RSS hint/yt-dlp 메타데이터는 ffprobe 실측 실패 시에만
폴백으로 쓴다.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from crawl_speech_collector.crawler.crawler import Crawler, _probe_actual_duration_sec


# ── _probe_actual_duration_sec ───────────────────────────────────────────────

def test_probe_actual_duration_sec_measures_real_audio_file(mono_wav_16k):
    """conftest의 mono_wav_16k는 정확히 1초 — ffprobe 실측값도 1초에 근접해야 한다."""
    result = _probe_actual_duration_sec(mono_wav_16k)
    assert result == pytest.approx(1.0, abs=0.05)


def test_probe_actual_duration_sec_returns_none_for_missing_file():
    result = _probe_actual_duration_sec("/nonexistent/path/does-not-exist.wav")
    assert result is None


def test_probe_actual_duration_sec_returns_none_for_corrupt_file(tmp_path):
    bogus = tmp_path / "not_audio.mp3"
    bogus.write_bytes(b"this is not an audio file")
    result = _probe_actual_duration_sec(str(bogus))
    assert result is None


# ── Crawler._download() 통합 (yt-dlp Mock) ───────────────────────────────────

def _install_fake_yt_dlp(monkeypatch, local_path: str, info: dict):
    """yt_dlp.YoutubeDL을 로컬 파일을 즉시 '다운로드 완료'로 보고하는 스텁으로 교체."""
    fake_module = MagicMock()

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            for hook in self.opts["progress_hooks"]:
                hook({"status": "finished", "filename": local_path})
            return info

    fake_module.YoutubeDL = FakeYDL
    fake_module.utils = MagicMock()
    fake_module.utils.DownloadError = type("DownloadError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_module)


def test_download_prefers_ffprobe_measurement_over_wrong_rss_hint(monkeypatch, mono_wav_16k, tmp_path):
    """RSS hint(999초, 명백히 틀린 값)가 주어져도 실제 다운로드 파일을 ffprobe로
    실측할 수 있으면 그 값을 우선 사용해야 한다."""
    _install_fake_yt_dlp(
        monkeypatch, mono_wav_16k,
        info={"id": "abc", "ext": "wav", "asr": 16000, "duration": 999.0},
    )
    crawler = Crawler(raw_root=tmp_path)

    record = crawler.fetch_episode(
        channel_id="ch1", episode_url="http://example.com/ep.mp3",
        source_type="podcast", duration_hint_sec=999.0,
    )

    assert record.duration_sec == pytest.approx(1.0, abs=0.05)


def test_download_falls_back_to_hint_when_ffprobe_measurement_fails(monkeypatch, tmp_path):
    """ffprobe 실측이 실패(손상 파일 등)하면 RSS hint로 폴백해야 한다."""
    bogus_path = tmp_path / "corrupt.mp3"
    bogus_path.write_bytes(b"not an audio file")
    _install_fake_yt_dlp(
        monkeypatch, str(bogus_path),
        info={"id": "abc", "ext": "mp3", "duration": None},
    )
    crawler = Crawler(raw_root=tmp_path)

    record = crawler.fetch_episode(
        channel_id="ch1", episode_url="http://example.com/ep.mp3",
        source_type="podcast", duration_hint_sec=123.0,
    )

    assert record.duration_sec == 123.0
