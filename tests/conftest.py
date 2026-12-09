import numpy as np
import soundfile as sf
import pytest


@pytest.fixture
def mono_wav_16k(tmp_path) -> str:
    """1s 16kHz Mono WAV (440Hz sine, -6dBFS). 비-Normalizer 테스트용."""
    sr = 16000
    audio = (np.sin(2 * np.pi * 440 * np.arange(sr) / sr) * 0.5).astype(np.float32)
    path = str(tmp_path / "mono_16k.wav")
    sf.write(path, audio, sr, subtype="PCM_16")
    return path


@pytest.fixture
def mono_wav_24k(tmp_path) -> str:
    """1s 24kHz Mono WAV (440Hz sine, -6dBFS). Normalizer 출력 포맷 검증용."""
    sr = 24000
    audio = (np.sin(2 * np.pi * 440 * np.arange(sr) / sr) * 0.5).astype(np.float32)
    path = str(tmp_path / "mono_24k.wav")
    sf.write(path, audio, sr, subtype="PCM_16")
    return path


@pytest.fixture
def stereo_wav_44k(tmp_path) -> str:
    """1s 44.1kHz Stereo WAV."""
    sr = 44100
    audio = (np.random.default_rng(0).random((sr, 2)) * 0.5).astype(np.float32)
    path = str(tmp_path / "stereo_44k.wav")
    sf.write(path, audio, sr)
    return path


@pytest.fixture
def noisy_wav(tmp_path) -> str:
    """1s 16kHz Mono WAV filled with white noise (very low SNR)."""
    sr = 16000
    audio = (np.random.default_rng(1).random(sr) * 2 - 1).astype(np.float32)
    path = str(tmp_path / "noisy.wav")
    sf.write(path, audio, sr, subtype="PCM_16")
    return path
