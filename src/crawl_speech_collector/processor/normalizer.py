TARGET_SAMPLE_RATE = 24000
TARGET_BIT_DEPTH = 16
TARGET_LOUDNESS_LUFS = -23.0
LOUDNESS_TOLERANCE_LU = 1.0

READABLE_INPUT_EXTENSIONS = {".wav", ".flac"}


def _decode_for_processing(audio_path: str) -> str:  # pragma: no cover
    """Diarization/VAD가 읽을 수 있도록 입력을 PCM WAV로 디코드."""
    import subprocess
    from pathlib import Path

    src = Path(audio_path)
    out_path = str(src.parent / (src.stem + ".decoded.wav"))
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-vn",
        "-c:a", "pcm_s16le",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 입력 디코드 실패: {result.stderr[-400:]}")
    return out_path


def _convert(audio_path: str) -> str:  # pragma: no cover
    """Stereo→Mono, 리샘플, 비트뎁스, Loudness 정규화. 출력 경로 반환."""
    import subprocess
    from pathlib import Path

    src = Path(audio_path)
    out_path = str(src.parent / (src.stem + ".norm.wav"))

    # loudnorm → aresample (안티에일리어싱 + 삼각 디더링) 통합 필터 체인
    # -ar 대신 aresample 필터에서 리샘플링: 디더링 옵션 명시 가능
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-ac", "1",
        "-sample_fmt", "s16",
        "-af", (
            f"loudnorm=I={TARGET_LOUDNESS_LUFS}:TP=-2.0:LRA=11:print_format=none,"
            f"aresample={TARGET_SAMPLE_RATE}:resampler=swr:"
            f"precision=28:dither_method=triangular"
        ),
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 변환 실패: {result.stderr[-400:]}")
    return out_path


def normalize(audio_path: str) -> str:
    """
    Mono/16kHz/16-bit/-23LUFS WAV 변환.
    출력 포맷은 반드시 WAV(PCM) — 손실 압축 포맷 출력 금지.

    Raises:
        ValueError: 포맷 검증 실패 시 (파이프라인 reject)
    """
    out_path = _convert(audio_path)
    _validate_format(out_path)
    return out_path


def prepare_input_audio(audio_path: str) -> str:
    """
    처리 파이프라인 초입에서 입력 호환성만 보장.
    WAV/FLAC은 그대로 사용하고, 그 외 컨테이너/코덱은 PCM WAV로 디코드한다.
    """
    from pathlib import Path

    src = Path(audio_path)
    if src.suffix.lower() in READABLE_INPUT_EXTENSIONS:
        return audio_path
    return _decode_for_processing(audio_path)


def _validate_format(audio_path: str) -> None:
    import soundfile as sf
    info = sf.info(audio_path)
    if info.channels != 1:
        raise ValueError(f"출력이 Mono여야 함, {info.channels}채널 감지: {audio_path}")
    if info.samplerate != TARGET_SAMPLE_RATE:
        raise ValueError(f"출력이 {TARGET_SAMPLE_RATE}Hz여야 함, {info.samplerate}Hz 감지: {audio_path}")
    if info.format != "WAV":
        raise ValueError(f"출력이 WAV여야 함, {info.format} 감지: {audio_path}")
    if info.subtype not in ("PCM_16", "PCM_S8"):
        raise ValueError(f"출력이 16-bit PCM이어야 함, {info.subtype} 감지: {audio_path}")
