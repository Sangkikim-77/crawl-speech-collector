"""
처리 파이프라인 오케스트레이터.

ProcessPoolExecutor 워커에서 실행:
  - DiarizationEngine, VADSlicer, SNRFilterDenoiser, Normalizer, Transcriber,
    EmotionLabeler는 각 워커 내부에서 지연 로딩 (torch 모델 pickle 불가)

메인 프로세스 전용:
  - DedupEngine, ManifestWriter (경쟁 조건 방지)
  - NAS Hard Limit 감시 (threading.Event)
"""
from __future__ import annotations

import sys
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from crawl_speech_collector.config import Config, ProcessingConfig
from crawl_speech_collector.models import ProcessedUtterance, RawAudioRecord
from crawl_speech_collector.exceptions import NASFullError
from crawl_speech_collector.processor._log_context import get_job_label, set_job_label


def _log(message: str) -> None:
    label = get_job_label()
    prefix = f"[{label}] " if label else ""
    print(f"[ProcessWorker] {prefix}{message}", flush=True)


def _process_one(
    raw: RawAudioRecord, config: ProcessingConfig, label: str | None = None
) -> list[ProcessedUtterance]:
    """
    단일 에피소드 처리 함수 (워커 프로세스 실행).
    Diarization → VAD → SNR/Denoiser → Normalizer → Transcriber → EmotionLabeler
    """
    set_job_label(label)

    from crawl_speech_collector.processor.diarization_engine import DiarizationEngine
    from crawl_speech_collector.processor.vad_slicer import VADSlicer
    from crawl_speech_collector.processor.snr_filter_denoiser import SNRFilterDenoiser
    from crawl_speech_collector.processor.normalizer import normalize, prepare_input_audio
    from crawl_speech_collector.processor.transcriber import Transcriber
    from crawl_speech_collector.processor.emotion_labeler import EmotionLabeler

    diarizer = DiarizationEngine()
    vad = VADSlicer(config)
    snr = SNRFilterDenoiser()
    transcriber = Transcriber(config)
    labeler = EmotionLabeler(config)

    results: list[ProcessedUtterance] = []

    _log(f"start episode: {raw.source_url}")
    prepared_input_path = prepare_input_audio(raw.local_path)
    if prepared_input_path != raw.local_path:
        _log(f"decoded input for processing: {prepared_input_path}")
    else:
        _log(f"using input as-is: {prepared_input_path}")

    segments = diarizer.diarize(prepared_input_path)
    _log(f"diarization accepted {len(segments)} segments")
    for seg in segments:
        utterances = vad.slice(seg, prepared_input_path)
        _log(
            "segment "
            f"{seg.speaker_local_id} {seg.start_time:.2f}-{seg.end_time:.2f}s "
            f"produced {len(utterances)} utterances"
        )
        for utt in utterances:
            processed = snr.process(utt)
            if processed is None:
                _log(
                    f"utterance rejected by SNR gate: {utt.audio_segment_path} "
                    f"{utt.start_time:.2f}-{utt.end_time:.2f}s"
                )
                continue
            normalized_path = normalize(processed.audio_path)
            _log(f"normalized utterance: {normalized_path}")
            transcript_result = transcriber.transcribe(normalized_path)
            _log(
                f"transcribed utterance: {normalized_path} "
                f"({len(transcript_result.transcript)} chars)"
            )
            emotion = labeler.label(normalized_path, transcript_result.transcript)
            processed.audio_path = normalized_path
            processed.transcript = transcript_result.transcript
            processed.emotion_label = emotion
            processed.verbatim_flag = True
            processed.source_url = raw.source_url
            processed.license_status = raw.license_status
            processed.source_sample_rate = raw.sample_rate
            results.append(processed)
            _log(
                f"accepted utterance: {processed.audio_path} "
                f"emotion={processed.emotion_label}"
            )

    _log(f"episode complete: {raw.source_url} -> {len(results)} utterances")
    return results


class Pipeline:
    """
    서브 루프(에피소드 배치) 단위로 처리.
    NAS 공간 초과 시 nas_limit_event를 set — 예외가 아닌 이벤트로 관리.
    """

    def __init__(self, config: Config):
        self.config = config
        self.nas_limit_event = threading.Event()
        self._workers = (
            None if config.processing.workers == "auto"
            else int(config.processing.workers)
        )

    def run(
        self,
        batch: list[RawAudioRecord],
        manifest_writer,
        dedup_engine,
        output_dir: str,
        label: str | None = None,
    ) -> list[ProcessedUtterance]:
        """
        배치 처리 후 ManifestWriter / DedupEngine은 메인 프로세스에서 호출.
        NAS Hard Limit 초과 감지 시 nas_limit_event.set() 후 조기 종료.

        Args:
            output_dir: manifest.jsonl을 append할 디렉터리 (ManifestWriter.write에 전달)
            label: 로그에 표시할 job 식별자(예: "job-1"). 워커 프로세스 로그에 prefix로 붙는다.

        Returns:
            수용된 ProcessedUtterance 리스트
        """
        if self.nas_limit_event.is_set():
            raise NASFullError("NAS Hard Limit 초과 — 처리 중단됨")

        accepted: list[ProcessedUtterance] = []
        last_exc: Exception | None = None

        with ProcessPoolExecutor(max_workers=self._workers) as executor:
            futures = {
                executor.submit(_process_one, raw, self.config.processing, label): raw
                for raw in batch
            }
            for future in as_completed(futures):
                if self.nas_limit_event.is_set():
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                raw = futures[future]
                try:
                    results = future.result()
                except Exception as exc:
                    prefix = f"[{label}] " if label else ""
                    print(f"[Pipeline] {prefix}워커 처리 실패: {raw.source_url}", file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                    last_exc = exc
                    continue

                for pu in results:
                    if dedup_engine.is_duplicate(pu.audio_path):
                        continue
                    manifest_writer.write(pu, output_dir)
                    accepted.append(pu)

        # 배치 전체가 예외로 실패한 경우 — 조용히 빈 결과를 반환하면 호출부(cli.py)가
        # "정상인데 발화 0개"로 오인해 job을 done으로 마킹하게 되므로 다시 던진다.
        # 배치 일부만 실패한 경우는 부분 성공을 허용 (기존 sub-loop 설계 유지).
        if last_exc is not None and not accepted:
            raise last_exc

        return accepted

    def check_nas_limit(self, nas_root: Path, hard_limit_gb: float) -> None:
        """
        NAS 사용량 조회 후 Hard Limit 초과 시 이벤트 set.
        별도 스레드에서 주기적으로 호출.
        """
        import shutil
        usage = shutil.disk_usage(nas_root)
        used_gb = (usage.total - usage.free) / 1024 ** 3
        if used_gb >= hard_limit_gb:
            self.nas_limit_event.set()
