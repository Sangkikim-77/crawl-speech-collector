"""
cli.py의 admin --backfill-durations 로직(_do_backfill_durations) 단위 테스트.

실측(2026-08-28): RSS/yt-dlp 메타데이터 우선 방식이 라디오 소스 duration_sec의
38.3%를 NULL로 남기고 일부는 실제 파일과 수 초 어긋나게 했다 — 크롤러를 ffprobe
실측 우선으로 바꾼 뒤, 이미 완료된 다운로드도 같은 기준으로 통일하는 백필 로직.
StateManager/ffprobe 실측은 모두 Mock 처리(MySQL/실제 파일 불필요).
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from crawl_speech_collector.cli import _do_backfill_durations


def _patch_state_manager(jobs):
    sm = MagicMock()
    sm.jobs_done_for_duration_backfill.return_value = jobs
    return patch(
        "crawl_speech_collector.state_manager.state_manager.StateManager",
        return_value=sm,
    ), sm


def test_backfill_durations_updates_jobs_with_successful_probe():
    jobs = [{"job_id": 1, "local_path": "/a.mp3"}, {"job_id": 2, "local_path": "/b.mp3"}]
    sm_patch, sm = _patch_state_manager(jobs)

    with sm_patch, patch(
        "crawl_speech_collector.crawler.crawler._probe_actual_duration_sec",
        side_effect=lambda path: 100.0 if path == "/a.mp3" else 200.0,
    ):
        _do_backfill_durations(cfg=MagicMock(), only_missing=False,
                               source_type=None, limit=None, workers=2)

    sm.set_job_duration.assert_any_call(1, 100.0)
    sm.set_job_duration.assert_any_call(2, 200.0)
    assert sm.set_job_duration.call_count == 2


def test_backfill_durations_skips_jobs_where_probe_fails():
    jobs = [{"job_id": 1, "local_path": "/corrupt.mp3"}]
    sm_patch, sm = _patch_state_manager(jobs)

    with sm_patch, patch(
        "crawl_speech_collector.crawler.crawler._probe_actual_duration_sec",
        return_value=None,
    ):
        _do_backfill_durations(cfg=MagicMock(), only_missing=False,
                               source_type=None, limit=None, workers=2)

    sm.set_job_duration.assert_not_called()


def test_backfill_durations_passes_scope_options_to_query():
    sm_patch, sm = _patch_state_manager([])

    with sm_patch:
        _do_backfill_durations(cfg=MagicMock(), only_missing=True,
                               source_type="radio", limit=50, workers=4)

    sm.jobs_done_for_duration_backfill.assert_called_once_with(
        source_type="radio", only_missing=True, limit=50,
    )
