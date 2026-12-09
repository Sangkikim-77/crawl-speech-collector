import math
from typing import Optional
from crawl_speech_collector.models import Utterance, ProcessedUtterance

SNR_THRESHOLD_DB = 35.0
ARTIFACT_THRESHOLD = 0.5
DENOISER_SNR_GUARD_DB = 2.0  # 디노이저 적용 후 SNR 하락 허용 한도 (LLD §5.2)


class SNRFilterDenoiser:
    def _measure_snr(self, audio_path: str) -> float:  # pragma: no cover
        """WADA-SNR 방식 SNR(dB) 측정 (numpy 인라인 구현)."""
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(np.float64)
        if data.size == 0:
            return 0.0

        frame_len = max(1, int(0.025 * sr))
        hop = max(1, frame_len // 2)
        energies = np.array([
            np.mean(data[i:i + frame_len] ** 2)
            for i in range(0, len(data) - frame_len, hop)
        ])
        energies = energies[energies > 0]
        if energies.size == 0:
            return 0.0

        noise_floor = np.percentile(energies, 5)
        if noise_floor <= 0:
            return 60.0
        return float(10.0 * np.log10(np.mean(energies) / noise_floor))

    def _apply_denoiser(self, audio_path: str) -> str:  # pragma: no cover
        """스펙트럴 서브트랙션 디노이저. 정제된 파일 경로 반환. 테스트에서 override."""
        import numpy as np
        import soundfile as sf
        from pathlib import Path

        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(np.float32)

        n_fft = 512
        hop = n_fft // 4
        window = np.hanning(n_fft)

        # 앞 0.3초를 노이즈 추정 구간으로 사용
        noise_end = min(int(0.3 * sr), len(data))
        noise_frames = []
        for i in range(0, noise_end - n_fft, hop):
            chunk = data[i:i + n_fft] * window
            noise_frames.append(np.abs(np.fft.rfft(chunk)))
        noise_mag = np.median(noise_frames, axis=0) if noise_frames else np.zeros(n_fft // 2 + 1)

        # OLA(Overlap-Add) 스펙트럴 서브트랙션
        out = np.zeros(len(data) + n_fft, dtype=np.float32)
        norm = np.zeros_like(out)
        alpha = 2.0  # 과감쇄 계수

        for i in range(0, len(data), hop):
            chunk = data[i:i + n_fft]
            pad = n_fft - len(chunk)
            if pad > 0:
                chunk = np.pad(chunk, (0, pad))
            frame = chunk * window
            spec = np.fft.rfft(frame)
            mag, phase = np.abs(spec), np.angle(spec)
            clean_mag = np.maximum(mag - alpha * noise_mag, 0.02 * mag)
            clean_frame = np.fft.irfft(clean_mag * np.exp(1j * phase)).astype(np.float32)
            out[i:i + n_fft] += clean_frame * window
            norm[i:i + n_fft] += window ** 2

        norm = np.where(norm > 1e-8, norm, 1.0)
        out = (out / norm)[:len(data)]

        out_path = str(Path(audio_path).parent / (Path(audio_path).stem + ".denoised.wav"))
        sf.write(out_path, out, sr, subtype="PCM_16")
        return out_path

    def _detect_artifact(self, audio_path: str) -> float:  # pragma: no cover
        """스펙트럴 플랫니스로 워블링/버블링 아티팩트 점수 [0,1] 반환. 테스트에서 override."""
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(np.float32)

        n_fft = 512
        hop = n_fft // 2
        scores = []

        for i in range(0, len(data) - n_fft, hop):
            frame = data[i:i + n_fft] * np.hanning(n_fft)
            mag = np.abs(np.fft.rfft(frame)) + 1e-10
            # Wiener entropy: 기하평균 / 산술평균 → 1에 가까울수록 노이즈성(아티팩트)
            geom = float(np.exp(np.mean(np.log(mag))))
            arith = float(np.mean(mag))
            scores.append(geom / arith)

        return float(np.mean(scores)) if scores else 0.0

    def process(self, utterance: Utterance) -> Optional[ProcessedUtterance]:
        """
        1. SNR 측정 — SNR_THRESHOLD_DB 미만 시 폐기
        2. 디노이저 적용
        3. SNR 가드 — 적용 후 SNR이 DENOISER_SNR_GUARD_DB 이상 하락 시 원본 유지
        4. 아티팩트 검출 — ARTIFACT_THRESHOLD 초과 시 폐기
        """
        try:
            snr_before = self._measure_snr(utterance.audio_segment_path)
            if math.isnan(snr_before) or math.isinf(snr_before):
                return None
        except (ZeroDivisionError, ValueError, OSError):
            return None

        if snr_before < SNR_THRESHOLD_DB:
            return None

        denoised_path = self._apply_denoiser(utterance.audio_segment_path)

        # SNR 가드: 디노이저 적용 후 SNR이 DENOISER_SNR_GUARD_DB 이상 하락 → 원본 사용
        raw_snr_after = self._measure_snr(denoised_path)
        if math.isnan(raw_snr_after) or math.isinf(raw_snr_after):
            denoised_path = utterance.audio_segment_path
            snr_after = None  # 측정 실패 → 원본 롤백
        elif raw_snr_after < snr_before - DENOISER_SNR_GUARD_DB:
            denoised_path = utterance.audio_segment_path
            snr_after = raw_snr_after  # 실제 측정값 보존 (가드 발동 증거)
        else:
            snr_after = raw_snr_after

        if self._detect_artifact(denoised_path) > ARTIFACT_THRESHOLD:
            return None

        return ProcessedUtterance(
            audio_path=denoised_path,
            snr_before=snr_before,
            snr_after=snr_after,
            start_time=utterance.start_time,
            end_time=utterance.end_time,
        )
