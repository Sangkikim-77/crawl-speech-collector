import pytest
import soundfile as sf
import numpy as np
from unittest.mock import patch
from crawl_speech_collector.processor.normalizer import (
    normalize,
    prepare_input_audio,
    _validate_format,
    TARGET_SAMPLE_RATE,
)


class TestNormalizerValidation:
    """KPI: 출력 100% Mono/16kHz/16bit/WAV."""

    def test_validate_passes_for_correct_format(self, mono_wav_24k):
        _validate_format(mono_wav_24k)  # should not raise

    def test_validate_rejects_stereo(self, stereo_wav_44k):
        with pytest.raises(ValueError, match="Mono"):
            _validate_format(stereo_wav_44k)

    def test_validate_rejects_wrong_sample_rate(self, tmp_path):
        sr = 44100
        audio = np.zeros(sr, dtype=np.float32)
        path = str(tmp_path / "wrong_sr.wav")
        sf.write(path, audio, sr, subtype="PCM_16")
        with pytest.raises(ValueError, match="24000"):
            _validate_format(path)

    def test_normalize_calls_convert_then_validates(self, mono_wav_24k):
        with patch("crawl_speech_collector.processor.normalizer._convert", return_value=mono_wav_24k):
            result = normalize(mono_wav_24k)
        assert result == mono_wav_24k

    def test_convert_called_once(self, mono_wav_24k):
        """normalize()는 _convert()를 정확히 1회 호출한다."""
        with patch("crawl_speech_collector.processor.normalizer._convert", return_value=mono_wav_24k) as m:
            normalize(mono_wav_24k)
        m.assert_called_once_with(mono_wav_24k)


class TestPrepareInputAudio:
    def test_prepare_input_audio_keeps_wav(self, mono_wav_24k):
        assert prepare_input_audio(mono_wav_24k) == mono_wav_24k

    def test_prepare_input_audio_decodes_non_wav(self, tmp_path):
        src = str(tmp_path / "sample.mp4")
        out = str(tmp_path / "sample.decoded.wav")
        with open(src, "wb") as f:
            f.write(b"not-a-real-mp4")

        with patch(
            "crawl_speech_collector.processor.normalizer._decode_for_processing",
            return_value=out,
        ) as decoder:
            result = prepare_input_audio(src)

        assert result == out
        decoder.assert_called_once_with(src)
