# ctranslate2(faster-whisper) 기반 Whisper.
#
# 2026-08-21: ctranslate2==4.8.1(PyPI 최신)이 H100(sm_90)을 지원하지 않아
# (cuobjdump로 확인: 컴파일된 아키텍처가 sm_86까지, PTX도 sm_86에서 끊김)
# encode() 호출 시 100% 재현되는 "cudaErrorInvalidDevice" 크래시가 나서
# 임시로 HFWhisperPipeline(순정 PyTorch, transformers 백엔드)으로 우회했었다.
#
# 2026-08-22: PyPI에 H100 지원 버전이 없어 CUDA_ARCH_LIST="8.0;9.0"으로 소스에서
# 직접 재빌드(auditwheel repair로 libctranslate2.so 번들, cudnn/cublas는 torch가
# 이미 깔아주므로 제외) — vendor/ctranslate2-4.8.1-h100-sm90.whl로 커밋하고
# Dockerfile.sommelier에서 강제 재설치. 실측(H100): large-v3로 6분짜리 실제
# 팟캐스트를 23초에 전사(RTF 0.064, 실시간 대비 15.6배) — HFWhisperPipeline
# 대비 대폭 빨라져 원래 ctranslate2/faster-whisper 경로(CT2WhisperPipeline)로
# 되돌림. HFWhisperPipeline은 이 fix가 어떤 이유로든 무효화될 경우의 폴백
# 참고용으로 클래스만 남겨둠(load_asr_model()은 더 이상 호출하지 않음).
import logging
from typing import List, Optional, Union

import numpy as np
# 순서 중요: 재빌드한 ctranslate2 wheel은 cudnn을 번들하지 않고(auditwheel repair
# 시 의도적으로 제외) torch가 로드하는 libcudnn.so.9에 얹혀간다 — torch를 먼저
# import하지 않으면 "ImportError: libcudnn.so.9: cannot open shared object file"
# 로 즉시 죽는다(실측 2026-08-22).
import torch
from faster_whisper import WhisperModel
from transformers import pipeline as hf_pipeline

# 세그먼트 단위(수 초) 오디오를 잘라서 넘기는 우리 파이프라인 구조상 diarization/VAD
# 경계가 단어 중간에서 끊기는 경우가 흔해 "did not predict an ending timestamp" 경고가
# 세그먼트마다 반복 출력된다 — HFWhisperPipeline.transcribe()가 이미 None end를 안전하게
# 폴백 처리하므로(아래) 무해한 경고, 로그 소음만 줄인다.
logging.getLogger("transformers.models.whisper.tokenization_whisper").setLevel(logging.ERROR)

# ctranslate2/faster-whisper 관례(예: "large-v3")를 HuggingFace 원본 저장소명으로 매핑.
_MODEL_NAME_MAP = {
    "tiny": "openai/whisper-tiny",
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large": "openai/whisper-large",
    "large-v1": "openai/whisper-large",
    "large-v2": "openai/whisper-large-v2",
    "large-v3": "openai/whisper-large-v3",
}


def _resolve_model_name(whisper_arch: str) -> str:
    if "/" in whisper_arch:
        return whisper_arch  # 이미 HF repo id 형태로 전달된 경우
    return _MODEL_NAME_MAP.get(whisper_arch, whisper_arch)


class HFWhisperPipeline:
    """
    transformers.pipeline("automatic-speech-recognition") 래퍼.

    호출부(main_original_ASR_MoE.py의 run_whisper_task)는 세그먼트 단위(수 초 길이)
    오디오 하나를 dummy_vad([{"start": 0.0, "end": duration}]) 하나와 함께 넘기므로,
    whisperx처럼 여러 세그먼트를 배치로 나누는 로직은 불필요 — 매 호출을 통짜 1건
    transcribe로 처리한다.
    """

    def __init__(
        self,
        model_name: str,
        device: str,
        compute_type: str = "float16",
        language: str = "en",
        threads: int = 4,
    ):
        torch_dtype = torch.float16 if compute_type == "float16" else torch.float32
        device_arg = 0 if device == "cuda" and torch.cuda.is_available() else -1
        if device_arg == -1:
            torch.set_num_threads(threads)

        self.pipe = hf_pipeline(
            "automatic-speech-recognition",
            model=model_name,
            torch_dtype=torch_dtype,
            device=device_arg,
        )
        self.default_language = language

    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        vad_segments: List[dict],
        batch_size: Optional[int] = None,
        num_workers: int = 0,
        language: Optional[str] = None,
        task: Optional[str] = None,
        chunk_size: int = 30,
        print_progress: bool = False,
        combined_progress: bool = False,
    ) -> dict:
        if isinstance(audio, str):
            raise ValueError("HFWhisperPipeline.transcribe()는 파일 경로가 아닌 np.ndarray만 받는다")

        lang = language or self.default_language
        task = task or "transcribe"
        generate_kwargs = {"task": task}
        if lang:
            generate_kwargs["language"] = lang

        result = self.pipe(
            {"array": np.asarray(audio, dtype=np.float32), "sampling_rate": 16000},
            generate_kwargs=generate_kwargs,
            return_timestamps="word",
        )

        text = (result.get("text") or "").strip()
        clip_duration = len(audio) / 16000 if hasattr(audio, "__len__") else 0.0

        words = []
        prev_end = 0.0
        for chunk in result.get("chunks") or []:
            start, end = chunk.get("timestamp", (None, None))
            # 실측: 오디오가 단어 중간에 끊기면 마지막 chunk의 end가 None으로 나옴
            # (transformers ASR 파이프라인 공식 동작) — 호출부(main_original_ASR_MoE.py)가
            # w["start"]/w["end"] += start_time로 무조건 숫자 연산하므로 None을 절대
            # 넘기면 안 된다. start도 방어적으로 처리.
            if start is None:
                start = prev_end
            if end is None:
                end = max(start, clip_duration)
            words.append({"word": chunk.get("text", ""), "start": start, "end": end})
            prev_end = end

        start_sec = round(vad_segments[0]["start"], 3) if vad_segments else 0.0
        end_sec = round(vad_segments[-1]["end"], 3) if vad_segments else 0.0
        speaker = vad_segments[0].get("speaker") if vad_segments else None

        segment = {"text": text, "start": start_sec, "end": end_sec, "speaker": speaker}
        if words:
            segment["words"] = words

        return {"segments": [segment], "language": lang or "en"}


class CT2WhisperPipeline:
    """
    faster-whisper(ctranslate2) 기반 Whisper 래퍼 — HFWhisperPipeline과 동일한
    transcribe() 인터페이스를 제공해 호출부(main_original_ASR_MoE.py)를 건드리지
    않고 백엔드만 교체한다. HFWhisperPipeline과 마찬가지로 호출부가 세그먼트
    단위(수 초) 오디오 하나를 dummy_vad([{"start":0.0,"end":duration}]) 하나와
    함께 넘기므로, faster-whisper 자체 VAD로 다시 쪼개지 않고(vad_filter=False)
    매 호출을 통짜 1건 transcribe로 처리한다.
    """

    def __init__(
        self,
        model_name: str,
        device: str,
        device_index: int = 0,
        compute_type: str = "float16",
        language: str = "en",
        threads: int = 4,
    ):
        self.model = WhisperModel(
            model_name,
            device=device,
            device_index=device_index,
            compute_type=compute_type,
            cpu_threads=threads,
        )
        self.default_language = language

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        """
        언어를 강제하지 않고 감지만 한다(2026-08-27 추가). WhisperModel의
        전용 detect_language()(인코더 + 언어분류 헤드만 태움, 디코더 경로
        전혀 안 탐)를 쓴다 — 처음엔 transcribe(language=None)으로 구현했었는데
        실측(H100, large-v3, 5초 클립)으로 비교하니 전용 API가 57.6ms인데
        transcribe() 경유는 ~300ms대로 약 5배 느렸다(2026-08-27, 백필 속도
        검토 중 발견). 결과값(언어/확률)은 둘이 동일 — 그냥 이 API가 원래
        더 가벼운 경로.

        호출부(asr())가 language="ko"를 강제로 넘기면 faster-whisper가 자체
        감지를 건너뛰고 그 값을 그대로 믿어버려서, 실제로 한국어가 아닌
        오디오(무음/노이즈/영어 등)도 억지로 "한국어인 척" 디코딩하다 헛소리를
        뱉는 문제가 있었다(운영 DB에서 실측 확인 — 0.8초짜리 비음성 구간이
        강제 ko에서는 "1, 2, 3, 4, 5..." 숫자 나열 헛소리, 자동감지에서는
        language=en(확률 0.71)로 정확히 비한국어 판정되고 빈 문자열 반환).
        """
        language, language_probability, _all = self.model.detect_language(
            audio=np.asarray(audio, dtype=np.float32)
        )
        return language, language_probability

    def detect_language_batch(self, audio_clips: list[np.ndarray]) -> list[tuple[str, float]]:
        """
        detect_language()의 배치 버전(2026-08-27, 백필 전용) — 인코더 호출을
        클립마다 따로 하지 않고 한 번에 배치로 묶어서 처리한다. 실측(H100,
        large-v3): 배치 32일 때 클립당 29ms(순차 대비 약 2배, 위 단건
        detect_language() 대비로는 약 10배). 배치 128 이상에서는 동일 클립인데
        감지 언어가 바뀌는 이상 현상이 관측돼(원인 미확인 — 배치가 커지며
        생기는 fp16 수치 오차로 추정) 32~64 이상으로 키우지 않는다 — 어차피
        그 지점에서 처리량도 정체돼 이득도 없음.

        WhisperModel.detect_language()의 내부 구현(faster_whisper 1.1.1)을
        그대로 풀어서 배치 차원만 추가한 것 — self.model.encode()가 3차원
        입력(batch, n_mels, n_frames)을 그대로 받아들이고, 그 결과를
        self.model.detect_language()(ctranslate2 네이티브)에 통째로 넘기면
        배치 크기만큼의 결과 리스트가 나온다(공개 API인 WhisperModel.detect_
        language()는 매번 배치 크기 1로만 이 경로를 태우는 얇은 래퍼일 뿐).
        """
        n_seg = self.model.feature_extractor.nb_max_frames
        feats = []
        for clip in audio_clips:
            f = self.model.feature_extractor(np.asarray(clip, dtype=np.float32))
            f = f[..., :n_seg]
            if f.shape[-1] < n_seg:
                f = np.pad(f, ((0, 0), (0, n_seg - f.shape[-1])), mode="constant")
            feats.append(f)
        batch_feats = np.stack(feats, axis=0)

        encoder_output = self.model.encode(batch_feats)
        batch_results = self.model.model.detect_language(encoder_output)

        out = []
        for results in batch_results:
            top_token, top_prob = results[0]
            out.append((top_token[2:-2], top_prob))  # "<|ko|>" -> "ko"
        return out

    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        vad_segments: List[dict],
        batch_size: Optional[int] = None,
        num_workers: int = 0,
        language: Optional[str] = None,
        task: Optional[str] = None,
        chunk_size: int = 30,
        print_progress: bool = False,
        combined_progress: bool = False,
    ) -> dict:
        if isinstance(audio, str):
            raise ValueError("CT2WhisperPipeline.transcribe()는 파일 경로가 아닌 np.ndarray만 받는다")

        lang = language or self.default_language
        task = task or "transcribe"
        clip_duration = len(audio) / 16000 if hasattr(audio, "__len__") else 0.0

        segments_iter, _info = self.model.transcribe(
            np.asarray(audio, dtype=np.float32),
            language=lang,
            task=task,
            word_timestamps=True,
            vad_filter=False,
        )

        words = []
        text_parts = []
        prev_end = 0.0
        for seg in segments_iter:
            text_parts.append(seg.text)
            # HFWhisperPipeline과 동일한 방어 로직 — 세그먼트 경계에서 단어가
            # 끊기면 start/end가 비는 경우가 있어 무조건 숫자로 폴백한다.
            for w in seg.words or []:
                start = w.start if w.start is not None else prev_end
                end = w.end if w.end is not None else max(start, clip_duration)
                words.append({"word": w.word, "start": start, "end": end})
                prev_end = end

        text = "".join(text_parts).strip()
        start_sec = round(vad_segments[0]["start"], 3) if vad_segments else 0.0
        end_sec = round(vad_segments[-1]["end"], 3) if vad_segments else 0.0
        speaker = vad_segments[0].get("speaker") if vad_segments else None

        segment = {"text": text, "start": start_sec, "end": end_sec, "speaker": speaker}
        if words:
            segment["words"] = words

        return {"segments": [segment], "language": lang or "en"}


def load_asr_model(
    whisper_arch: str,
    device: str,
    device_index: int = 0,
    compute_type: str = "float16",
    asr_options: Optional[dict] = None,
    language: str = "en",
    vad_model=None,
    vad_options=None,
    model=None,
    task: str = "transcribe",
    download_root: Optional[str] = None,
    threads: int = 4,
) -> CT2WhisperPipeline:
    """
    Whisper 모델 로드 (ctranslate2/faster-whisper 백엔드, 2026-08-22 복원).

    asr_options/vad_model/vad_options/model/download_root 인자는 기존 시그니처와
    호환되도록 받되 사용하지 않는다(단일 GPU 프로세스, VAD-free 파이프라인이라
    필요 없음 — VAD는 호출부의 별도 VAD 모듈이 이미 담당).
    """
    if whisper_arch.endswith(".en"):
        language = "en"

    # 주의: _resolve_model_name()(HFWhisperPipeline 전용, openai/whisper-*로
    # 매핑)을 여기서 쓰면 안 됨 — faster-whisper의 WhisperModel은 ctranslate2
    # 포맷 리포(예: Systran/faster-whisper-large-v3)가 필요한데, HF 매핑은
    # pytorch 원본 리포(openai/whisper-large-v3)를 가리켜 "Unable to open
    # model.bin" 에러가 남(실측 2026-08-22). faster-whisper가 "large-v3" 같은
    # 축약형/전체 리포id/로컬 경로를 스스로 올바르게 해석하므로 그대로 전달.
    return CT2WhisperPipeline(
        whisper_arch, device, device_index=device_index,
        compute_type=compute_type, language=language, threads=threads,
    )
