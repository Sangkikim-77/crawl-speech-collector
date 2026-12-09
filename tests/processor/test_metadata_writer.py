import pytest
from unittest.mock import patch
from crawl_speech_collector.processor.manifest_writer import ManifestWriter, REQUIRED_FIELDS
from crawl_speech_collector.models import ProcessedUtterance


def _utt(**kwargs) -> ProcessedUtterance:
    defaults = dict(
        audio_path="dataset/podcast/SPK_POD_001/utt_000001.wav",
        snr_before=40.0,
        snr_after=40.0,
        start_time=10.0,
        end_time=14.25,
        speaker_id="SPK_POD_001",
        source_type="podcast",
        source_url="https://example.com/episode.mp3",
        transcript="[breath] 그니까 진짜",
        emotion_label="joy",
        verbatim_flag=True,
        license_status="unknown",
    )
    defaults.update(kwargs)
    return ProcessedUtterance(**defaults)


class TestManifestWriter:
    """KPI: duration == end_time - start_time 위반 0건, 필수 필드 누락 0건."""

    def _writer_no_manifest(self):
        writer = ManifestWriter()
        writer._append_to_manifest = lambda record, output_dir: None
        return writer

    def test_duration_matches_timestamps(self, tmp_path):
        writer = self._writer_no_manifest()
        record = writer.write(_utt(), str(tmp_path))
        assert abs(record["duration"] - (record["end_time"] - record["start_time"])) < 1e-4

    def test_required_fields_all_present(self, tmp_path):
        writer = self._writer_no_manifest()
        record = writer.write(_utt(), str(tmp_path))
        assert REQUIRED_FIELDS.issubset(record.keys())

    def test_empty_string_rejected(self, tmp_path):
        writer = self._writer_no_manifest()
        with pytest.raises(ValueError, match="Empty string"):
            writer.write(_utt(speaker_id=""), str(tmp_path))

    def test_null_allowed_for_optional_fields(self, tmp_path):
        writer = self._writer_no_manifest()
        # instruction_text=None is fine
        record = writer.write(_utt(instruction_text=None), str(tmp_path))
        assert record["instruction_text"] is None

    def test_append_to_manifest_writes_jsonl(self, tmp_path):
        """실제 _append_to_manifest가 manifest.jsonl에 한 줄 기록한다."""
        writer = ManifestWriter()
        writer.write(_utt(), str(tmp_path))
        manifest = tmp_path / "manifest.jsonl"
        assert manifest.exists()
        import json
        record = json.loads(manifest.read_text(encoding="utf-8").strip())
        assert record["speaker_id"] == "SPK_POD_001"
