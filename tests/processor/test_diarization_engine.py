import numpy as np
import pytest
import yaml
from unittest.mock import patch
from crawl_speech_collector.processor.diarization_engine import DiarizationEngine, CONFIDENCE_THRESHOLD
from crawl_speech_collector.models import SpeakerSegment


def _seg(confidence: float, overlap: bool, spk: str = "SPK_0") -> SpeakerSegment:
    return SpeakerSegment(0.0, 3.0, spk, confidence, overlap)


class TestDiarizationEngineFiltering:
    """KPI: confidence < 0.85 세그먼트 100% 폐기, overlap=True 세그먼트 100% 폐기."""

    def _engine_with_model(self, segments):
        engine = DiarizationEngine()
        engine._run_model = lambda path: segments
        return engine

    def test_low_confidence_discarded(self, mono_wav_16k):
        engine = self._engine_with_model([
            _seg(confidence=0.70, overlap=False),
            _seg(confidence=0.84, overlap=False),
            _seg(confidence=0.85, overlap=False),  # boundary — keep
        ])
        result = engine.diarize(mono_wav_16k)
        assert len(result) == 1
        assert result[0].confidence >= CONFIDENCE_THRESHOLD

    def test_overlap_discarded(self, mono_wav_16k):
        engine = self._engine_with_model([
            _seg(confidence=0.90, overlap=True),
            _seg(confidence=0.95, overlap=False),
        ])
        result = engine.diarize(mono_wav_16k)
        assert len(result) == 1
        assert not result[0].overlap

    def test_both_filters_applied(self, mono_wav_16k):
        engine = self._engine_with_model([
            _seg(confidence=0.50, overlap=True),   # both bad
            _seg(confidence=0.50, overlap=False),  # low confidence
            _seg(confidence=0.90, overlap=True),   # overlap
            _seg(confidence=0.90, overlap=False),  # good
        ])
        result = engine.diarize(mono_wav_16k)
        assert len(result) == 1

    def test_single_speaker_passes(self, mono_wav_16k):
        engine = self._engine_with_model([
            _seg(confidence=0.92, overlap=False, spk="SPK_0"),
        ])
        result = engine.diarize(mono_wav_16k)
        assert len(result) == 1

    def test_diarize_returns_list(self, mono_wav_16k):
        """_run_model이 세그먼트를 반환하면 diarize도 리스트를 반환한다."""
        engine = self._engine_with_model([
            _seg(confidence=0.90, overlap=False),
        ])
        result = engine.diarize(mono_wav_16k)
        assert isinstance(result, list)


class TestConfidenceFromEmbeddings:
    """LLD §3.3 confidence proxy: 동일 화자 세그먼트 간 임베딩 cosine similarity 평균."""

    def test_identical_embeddings_same_speaker_confidence_one(self):
        emb = np.array([1.0, 0.0, 0.0])
        result = DiarizationEngine._confidence_from_embeddings(
            [emb, emb], ["SPK_0", "SPK_0"]
        )
        assert result == pytest.approx([1.0, 1.0])

    def test_orthogonal_embeddings_same_speaker_confidence_zero(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        result = DiarizationEngine._confidence_from_embeddings([a, b], ["SPK_0", "SPK_0"])
        assert result == pytest.approx([0.0, 0.0])

    def test_single_segment_per_speaker_defaults_to_one(self):
        """비교 대상이 없는 화자(세그먼트 1개)는 기존 동작(1.0)을 유지."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        result = DiarizationEngine._confidence_from_embeddings([a, b], ["SPK_0", "SPK_1"])
        assert result == pytest.approx([1.0, 1.0])

    def test_different_speakers_do_not_affect_each_other(self):
        """다른 화자로 분류된 세그먼트의 임베딩은 confidence 계산에 섞이지 않는다."""
        spk0_a = np.array([1.0, 0.0])
        spk0_b = np.array([1.0, 0.0])
        spk1 = np.array([0.0, 1.0])
        result = DiarizationEngine._confidence_from_embeddings(
            [spk0_a, spk0_b, spk1], ["SPK_0", "SPK_0", "SPK_1"]
        )
        assert result[0] == pytest.approx(1.0)
        assert result[1] == pytest.approx(1.0)
        assert result[2] == pytest.approx(1.0)  # SPK_1 세그먼트 1개뿐 — 비교 불가


class TestOfflinePipelineConfig:
    def test_resolve_local_snapshot_dir_prefers_refs_main(self, tmp_path, monkeypatch):
        hf_home = tmp_path / "hf_cache"
        repo_dir = hf_home / "hub" / "models--pyannote--speaker-diarization-3.1"
        snapshots_dir = repo_dir / "snapshots"
        (repo_dir / "refs").mkdir(parents=True)
        (snapshots_dir / "older").mkdir(parents=True)
        (snapshots_dir / "chosen").mkdir(parents=True)
        (repo_dir / "refs" / "main").write_text("chosen\n", encoding="utf-8")
        monkeypatch.setenv("HF_HOME", str(hf_home))

        resolved = DiarizationEngine._resolve_local_snapshot_dir(
            "pyannote/speaker-diarization-3.1"
        )

        assert resolved == snapshots_dir / "chosen"

    def test_offline_pipeline_config_rewrites_submodel_repo_ids(self, tmp_path, monkeypatch):
        hf_home = tmp_path / "hf_cache"
        monkeypatch.setenv("HF_HOME", str(hf_home))

        diarization_snapshot = (
            hf_home / "hub" / "models--pyannote--speaker-diarization-3.1" / "snapshots" / "abc123"
        )
        segmentation_snapshot = (
            hf_home / "hub" / "models--pyannote--segmentation-3.0" / "snapshots" / "def456"
        )
        diarization_snapshot.mkdir(parents=True)
        segmentation_snapshot.mkdir(parents=True)
        segmentation_checkpoint = segmentation_snapshot / "pytorch_model.bin"
        segmentation_checkpoint.write_text("stub", encoding="utf-8")

        config_path = diarization_snapshot / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "pipeline": {"name": "pyannote.audio.pipelines.SpeakerDiarization"},
                    "params": {
                        "segmentation": "pyannote/segmentation-3.0",
                        "nested": ["pyannote/segmentation-3.0", "keep-me"],
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        rewritten = DiarizationEngine._offline_pipeline_config(str(config_path))

        assert rewritten["params"]["segmentation"] == str(segmentation_checkpoint)
        assert rewritten["params"]["nested"][0] == str(segmentation_checkpoint)
        assert rewritten["params"]["nested"][1] == "keep-me"
