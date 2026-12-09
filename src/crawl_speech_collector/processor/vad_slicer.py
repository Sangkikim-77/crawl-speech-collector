from crawl_speech_collector.models import SpeakerSegment, Utterance

# LLD §4.2 고정 파라미터
SILENCE_THRESHOLD_MS = 300
MIN_DURATION_SEC = 1.0
MAX_DURATION_SEC = 20.0


def _select_mono_channel(waveform) -> "torch.Tensor":  # pragma: no cover
    """
    스테레오 채널 다운믹스 시 위상 상쇄 방지.
    - 단채널: 그대로 반환
    - 채널 상관계수 > 0.99: 동일 신호로 판단 → 평균
    - 상관계수 ≤ 0.99: 스펙트럴 플랫니스가 낮은(음성적인) 채널 선택
    """
    import numpy as np

    if waveform.shape[0] == 1:
        return waveform[0]
    if waveform.shape[0] > 2:
        return waveform.mean(dim=0)

    ch0 = waveform[0].numpy().astype(np.float32)
    ch1 = waveform[1].numpy().astype(np.float32)

    # 피어슨 상관계수
    mu0, mu1 = ch0.mean(), ch1.mean()
    n0, n1 = ch0 - mu0, ch1 - mu1
    denom = float(np.sqrt((n0 ** 2).mean()) * np.sqrt((n1 ** 2).mean())) + 1e-10
    corr = float((n0 * n1).mean()) / denom

    if corr > 0.99:
        return waveform.mean(dim=0)

    def _spectral_flatness(x: np.ndarray) -> float:
        n = min(512, len(x))
        spec = np.abs(np.fft.rfft(x[:n])) + 1e-10
        return float(np.exp(np.mean(np.log(spec))) / np.mean(spec))

    sf0 = _spectral_flatness(ch0)
    sf1 = _spectral_flatness(ch1)
    # 스펙트럴 플랫니스 낮음 = 음성적 = 더 클린한 채널
    return waveform[0] if sf0 <= sf1 else waveform[1]


class VADSlicer:
    def __init__(self, config=None):
        # torch 모델은 워커 프로세스 진입 시점에 지연 로딩 — 메인 프로세스에서 생성 금지
        self._model = None

    def _load_model(self):  # pragma: no cover
        """Silero VAD 지연 로딩 (싱글톤). Pipeline 워커 내부에서만 호출."""
        if self._model is None:
            import torch
            self._model, self._utils = torch.hub.load(
                "snakers4/silero-vad", "silero_vad", force_reload=False
            )
        return self._model, self._utils

    def _run_vad(  # pragma: no cover
        self,
        segment: SpeakerSegment,
        audio_path: str,
        silence_threshold_ms: int,
    ) -> list[Utterance]:
        """Silero VAD로 화자 세그먼트 내 발화 구간 탐지 후 개별 WAV 저장."""
        import torch
        import torchaudio
        from pathlib import Path

        model, utils = self._load_model()
        get_speech_timestamps, *_ = utils

        import numpy as np

        waveform, sr = torchaudio.load(audio_path)
        mono = _select_mono_channel(waveform)

        # 화자 세그먼트 구간 추출
        start_sample = int(segment.start_time * sr)
        end_sample = min(int(segment.end_time * sr), mono.shape[0])
        seg_wav = mono[start_sample:end_sample]

        # Silero VAD는 16kHz 필요
        vad_sr = 16000
        seg_wav_16k = (
            torchaudio.functional.resample(seg_wav, sr, vad_sr)
            if sr != vad_sr else seg_wav
        )

        speech_ts = get_speech_timestamps(
            seg_wav_16k,
            model,
            threshold=0.5,
            sampling_rate=vad_sr,
            min_silence_duration_ms=silence_threshold_ms,
            min_speech_duration_ms=int(MIN_DURATION_SEC * 1000),
            return_seconds=False,
        )

        out_dir = Path(audio_path).parent / "_utterances"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(audio_path).stem
        seg_key = f"{stem}_s{int(segment.start_time * 100):07d}"

        utterances = []
        for i, ts in enumerate(speech_ts):
            # 16kHz 기준 샘플 → 원본 오디오의 절대 시간
            ut_start_sec = segment.start_time + ts["start"] / vad_sr
            ut_end_sec = segment.start_time + ts["end"] / vad_sr

            # 원본 sr로 추출해 품질 유지
            orig_start = int(ut_start_sec * sr)
            orig_end = min(int(ut_end_sec * sr), mono.shape[0])
            ut_wav = mono[orig_start:orig_end].unsqueeze(0)

            out_path = str(out_dir / f"{seg_key}_utt{i:04d}.wav")
            torchaudio.save(out_path, ut_wav, sr)

            utterances.append(Utterance(
                start_time=round(ut_start_sec, 6),
                end_time=round(ut_end_sec, 6),
                audio_segment_path=out_path,
            ))

        return utterances

    def slice(
        self,
        segment: SpeakerSegment,
        audio_path: str,
        silence_threshold_ms: int = SILENCE_THRESHOLD_MS,
        min_duration_sec: float = MIN_DURATION_SEC,
        max_duration_sec: float = MAX_DURATION_SEC,
    ) -> list[Utterance]:
        """
        화자 세그먼트를 무음 기준으로 분할 후 길이 범위 강제:
          - > max_duration_sec: 폐기
          - < min_duration_sec: 폐기
        """
        utterances = self._run_vad(segment, audio_path, silence_threshold_ms)
        return [
            u for u in utterances
            if min_duration_sec <= (u.end_time - u.start_time) <= max_duration_sec
        ]
