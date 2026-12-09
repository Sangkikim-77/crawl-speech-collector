"""
_process_one_job 헬퍼 및 _build_raw_record 단위 테스트.
Pipeline, StateManager, ManifestWriter는 MagicMock으로 대체.
"""
from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from crawl_speech_collector.cli import _process_one_job, _build_raw_record
from crawl_speech_collector.models import ProcessedUtterance


# ── _build_raw_record ─────────────────────────────────────────────────────────

def test_build_raw_record_wav_reads_samplerate(mono_wav_16k):
    record = _build_raw_record(mono_wav_16k, "http://example.com/ep")
    assert record.sample_rate == 16000
    assert record.format == "wav"
    assert record.source_url == "http://example.com/ep"
    assert record.local_path == mono_wav_16k


def test_build_raw_record_mp3_fallback_samplerate(tmp_path):
    mp3_path = str(tmp_path / "ep.mp3")
    Path(mp3_path).write_bytes(b"\xff\xfb" + b"\x00" * 100)  # 가짜 mp3

    record = _build_raw_record(mp3_path, "http://example.com/ep")
    assert record.format == "mp3_transcoded"
    assert record.sample_rate == 44100  # 읽기 실패 → 기본값


def test_build_raw_record_unknown_ext_fallback(tmp_path):
    p = str(tmp_path / "ep.webm")
    Path(p).write_bytes(b"\x00" * 10)

    record = _build_raw_record(p, "http://example.com/ep")
    assert record.format == "mp3_transcoded"
    assert record.sample_rate == 44100


# ── _process_one_job ──────────────────────────────────────────────────────────

def _make_deps(tmp_path, utterances=None):
    """테스트용 의존성 Mock 세트 생성."""
    sm = MagicMock()
    sm.upsert_job.return_value = 1

    pipeline = MagicMock()
    pipeline.run.return_value = utterances or []

    manifest_writer = MagicMock()
    dedup_engine = MagicMock()
    dedup_engine.is_duplicate.return_value = False

    return sm, pipeline, manifest_writer, dedup_engine


def test_process_one_job_success(tmp_path, mono_wav_16k):
    sm, pipeline, mw, dedup = _make_deps(tmp_path, utterances=["utt1", "utt2"])
    job = {"episode_url": "http://x.com/ep1", "local_path": mono_wav_16k}

    result = _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    assert result is True
    # process=running, process=done 순서로 upsert 호출
    calls = [c[0] for c in sm.upsert_job.call_args_list]
    statuses = [c[2] for c in calls]
    assert "running" in statuses
    assert "done" in statuses


def test_process_one_job_marks_failed_when_no_local_path(tmp_path):
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    job = {"episode_url": "http://x.com/ep1", "local_path": None}

    result = _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    assert result is False
    sm.upsert_job.assert_called_once()
    args = sm.upsert_job.call_args[0]
    assert args[2] == "failed"
    pipeline.run.assert_not_called()


def test_process_one_job_marks_failed_when_local_path_missing(tmp_path):
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    job = {"episode_url": "http://x.com/ep1",
           "local_path": str(tmp_path / "nonexistent.wav")}

    result = _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    assert result is False
    args = sm.upsert_job.call_args[0]
    assert args[2] == "failed"
    pipeline.run.assert_not_called()


def test_process_one_job_marks_failed_on_pipeline_exception(tmp_path, mono_wav_16k):
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    pipeline.run.side_effect = RuntimeError("GPU OOM")
    job = {"episode_url": "http://x.com/ep1", "local_path": mono_wav_16k}

    result = _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    assert result is False
    final_call = sm.upsert_job.call_args_list[-1][0]
    assert final_call[2] == "failed"
    assert "GPU OOM" in sm.upsert_job.call_args_list[-1][1].get("error", "")


def test_process_one_job_calls_stop_heartbeat_on_success(tmp_path, mono_wav_16k):
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    job = {"episode_url": "http://x.com/ep1", "local_path": mono_wav_16k}

    _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    sm.stop_heartbeat.assert_called_once()


def test_process_one_job_calls_stop_heartbeat_on_failure(tmp_path, mono_wav_16k):
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    pipeline.run.side_effect = RuntimeError("fail")
    job = {"episode_url": "http://x.com/ep1", "local_path": mono_wav_16k}

    _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    # 예외 발생 시에도 stop_heartbeat 반드시 호출
    sm.stop_heartbeat.assert_called_once()


def test_process_one_job_passes_output_dir_to_pipeline(tmp_path, mono_wav_16k):
    """manifest.jsonl 저장 위치(output_dir)가 pipeline.run까지 정확히 전달돼야 한다."""
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    job = {"episode_url": "http://x.com/ep1", "local_path": mono_wav_16k}

    _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    args = pipeline.run.call_args[0]
    assert args[1] is mw
    assert args[2] is dedup
    assert args[3] == str(tmp_path)


def test_process_one_job_missing_local_path_key(tmp_path):
    sm, pipeline, mw, dedup = _make_deps(tmp_path)
    job = {"episode_url": "http://x.com/ep1"}  # local_path 키 자체 없음

    result = _process_one_job(sm, pipeline, mw, dedup, job, str(tmp_path))

    assert result is False
    pipeline.run.assert_not_called()
