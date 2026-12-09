import pytest
from crawl_speech_collector.processor.vad_slicer import VADSlicer, MIN_DURATION_SEC, MAX_DURATION_SEC
from crawl_speech_collector.models import SpeakerSegment, Utterance


def _seg() -> SpeakerSegment:
    return SpeakerSegment(0.0, 60.0, "SPK_0", 0.95, False)


def _utt(start: float, end: float, path: str = "seg.wav") -> Utterance:
    return Utterance(start, end, path)


class TestVADSlicerDurationBounds:
    """KPI: 출력 발화 100% 1~20초 범위."""

    def _slicer_with_vad(self, utterances):
        slicer = VADSlicer()
        slicer._run_vad = lambda seg, path, silence_ms: utterances
        return slicer

    def test_short_utterances_discarded(self, mono_wav_16k):
        slicer = self._slicer_with_vad([
            _utt(0.0, 0.5),   # 0.5s — discard
            _utt(1.0, 0.99),  # negative / zero — discard
            _utt(2.0, 3.0),   # 1.0s — keep (boundary)
        ])
        result = slicer.slice(_seg(), mono_wav_16k)
        assert all((u.end_time - u.start_time) >= MIN_DURATION_SEC for u in result)

    def test_long_utterances_discarded(self, mono_wav_16k):
        slicer = self._slicer_with_vad([
            _utt(0.0, 25.0),   # 25s — discard
            _utt(30.0, 50.5),  # 20.5s — discard
            _utt(60.0, 80.0),  # 20.0s — keep (boundary)
        ])
        result = slicer.slice(_seg(), mono_wav_16k)
        assert all((u.end_time - u.start_time) <= MAX_DURATION_SEC for u in result)

    def test_valid_utterances_kept(self, mono_wav_16k):
        slicer = self._slicer_with_vad([
            _utt(0.0, 1.0),   # 1.0s
            _utt(2.0, 12.0),  # 10s
            _utt(15.0, 35.0), # 20.0s
        ])
        result = slicer.slice(_seg(), mono_wav_16k)
        assert len(result) == 3

    def test_empty_vad_result_returns_empty(self, mono_wav_16k):
        slicer = self._slicer_with_vad([])
        result = slicer.slice(_seg(), mono_wav_16k)
        assert result == []
