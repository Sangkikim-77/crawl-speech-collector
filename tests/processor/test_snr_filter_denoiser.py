import pytest
from crawl_speech_collector.processor.snr_filter_denoiser import (
    SNRFilterDenoiser, SNR_THRESHOLD_DB, ARTIFACT_THRESHOLD, DENOISER_SNR_GUARD_DB,
)
from crawl_speech_collector.models import Utterance, ProcessedUtterance


def _utt(path: str = "seg.wav") -> Utterance:
    return Utterance(0.0, 3.0, path)


class TestSNRFilterDenoiser:
    """KPI: SNR 35dB 미만 납품 0건."""

    def _denoiser(self, snr: float, artifact: float = 0.0, denoised: str = "den.wav"):
        """동일 SNR 값을 반환하는 helper (before/after 동일)."""
        proc = SNRFilterDenoiser()
        proc._measure_snr = lambda path: snr
        proc._apply_denoiser = lambda path: denoised
        proc._detect_artifact = lambda path: artifact
        return proc

    def _denoiser_two_snr(
        self,
        snr_before: float,
        snr_after: float,
        artifact: float = 0.0,
        denoised: str = "den.wav",
    ):
        """SNR 가드 테스트용: 첫 번째 호출은 snr_before, 두 번째는 snr_after 반환."""
        proc = SNRFilterDenoiser()
        snr_iter = iter([snr_before, snr_after])
        proc._measure_snr = lambda path: next(snr_iter)
        proc._apply_denoiser = lambda path: denoised
        proc._detect_artifact = lambda path: artifact
        return proc

    def test_low_snr_returns_none(self, mono_wav_16k):
        proc = self._denoiser(snr=34.9)
        assert proc.process(_utt(mono_wav_16k)) is None

    def test_snr_at_threshold_passes(self, mono_wav_16k):
        proc = self._denoiser(snr=SNR_THRESHOLD_DB)
        result = proc.process(_utt(mono_wav_16k))
        assert result is not None
        assert result.snr_before == SNR_THRESHOLD_DB

    def test_high_artifact_returns_none(self, mono_wav_16k):
        proc = self._denoiser(snr=40.0, artifact=ARTIFACT_THRESHOLD + 0.01)
        assert proc.process(_utt(mono_wav_16k)) is None

    def test_clean_audio_passes(self, mono_wav_16k):
        proc = self._denoiser(snr=42.0, artifact=0.1, denoised=mono_wav_16k)
        result = proc.process(_utt(mono_wav_16k))
        assert result is not None
        assert result.snr_before == 42.0
        assert result.snr_after == 42.0

    def test_nan_snr_returns_none(self, mono_wav_16k):
        proc = SNRFilterDenoiser()
        proc._measure_snr = lambda path: float("nan")
        assert proc.process(_utt(mono_wav_16k)) is None

    def test_inf_snr_returns_none(self, mono_wav_16k):
        proc = SNRFilterDenoiser()
        proc._measure_snr = lambda path: float("inf")
        assert proc.process(_utt(mono_wav_16k)) is None

    # ── SNR 가드 (LLD §5.2) ───────────────────────────────────────────

    def test_snr_guard_constant(self):
        assert DENOISER_SNR_GUARD_DB == 2.0

    def test_snr_guard_rollback_on_quality_drop(self, mono_wav_16k):
        """디노이저 후 SNR이 2dB 초과 하락 → 원본 경로 유지, 두 필드 모두 기록."""
        proc = self._denoiser_two_snr(40.0, 37.9, denoised="den.wav")
        result = proc.process(_utt(mono_wav_16k))
        assert result is not None
        assert result.audio_path == mono_wav_16k  # 원본
        assert result.snr_before == 40.0
        assert result.snr_after == 37.9           # 실제 측정값 보존 (가드 발동 증거)

    def test_snr_guard_allows_exactly_two_db_drop(self, mono_wav_16k):
        """SNR 정확히 2.0dB 하락은 허용 (< 2.0만 롤백 조건)."""
        proc = self._denoiser_two_snr(40.0, 38.0, denoised=mono_wav_16k)
        result = proc.process(_utt(mono_wav_16k))
        assert result is not None
        assert result.snr_before == 40.0
        assert result.snr_after == 38.0

    def test_snr_guard_rollback_on_nan_after(self, mono_wav_16k):
        """디노이저 후 SNR이 NaN → 원본 유지, snr_after=None."""
        proc = self._denoiser_two_snr(40.0, float("nan"), denoised="den.wav")
        result = proc.process(_utt(mono_wav_16k))
        assert result is not None
        assert result.audio_path == mono_wav_16k
        assert result.snr_before == 40.0
        assert result.snr_after is None
