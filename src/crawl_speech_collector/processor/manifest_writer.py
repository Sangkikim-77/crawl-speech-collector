import json
from pathlib import Path
from crawl_speech_collector.models import ProcessedUtterance

REQUIRED_FIELDS = frozenset({
    "audio_path", "transcript", "speaker_id", "source_type",
    "duration", "start_time", "end_time", "snr_before",
    "emotion_label", "verbatim_flag", "license_status", "source_url",
})


class ManifestWriter:
    def _build_record(self, utterance: ProcessedUtterance) -> dict:
        return {
            "audio_path": utterance.audio_path,
            "transcript": utterance.transcript,
            "speaker_id": utterance.speaker_id,
            "source_type": utterance.source_type,
            "duration": utterance.duration,
            "start_time": utterance.start_time,
            "end_time": utterance.end_time,
            "snr_before": utterance.snr_before,
            "snr_after": utterance.snr_after,       # None이면 롤백(측정 실패)
            "emotion_label": utterance.emotion_label,
            "text_emotion_label": utterance.text_emotion_label,  # 텍스트 교차검증 결과
            "instruction_text": utterance.instruction_text,
            "verbatim_flag": utterance.verbatim_flag,
            "license_status": utterance.license_status,
            "source_url": utterance.source_url,
            "source_sample_rate": utterance.source_sample_rate,
        }

    def _append_to_manifest(self, record: dict, output_dir: str) -> None:
        """manifest.jsonl에 한 줄 append. 멀티프로세스 안전 (fcntl exclusive lock)."""
        import fcntl
        manifest_path = Path(output_dir) / "manifest.jsonl"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def write(self, utterance: ProcessedUtterance, output_dir: str) -> dict:
        """
        메타데이터 유효성 검증 후 _append_to_manifest 호출.

        Raises:
            ValueError: duration 불일치, 필수 필드 누락, 빈 문자열
            NotImplementedError: _append_to_manifest 미구현 시
        """
        import dataclasses
        for field in dataclasses.fields(utterance):
            if getattr(utterance, field.name) == "":
                raise ValueError(
                    f"Empty string not allowed for '{field.name}', use null"
                )

        record = self._build_record(utterance)

        expected = round(record["end_time"] - record["start_time"], 6)
        if abs(record["duration"] - expected) > 1e-4:
            raise ValueError(
                f"duration {record['duration']} != end_time - start_time {expected}"
            )

        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            raise ValueError(f"필수 필드 누락: {missing}")

        self._append_to_manifest(record, output_dir)
        return record
