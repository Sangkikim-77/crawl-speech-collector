from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Literal


@dataclass
class ChannelMeta:
    source_url: str
    platform: str
    title: str
    episode_count_estimate: int


@dataclass
class RawAudioRecord:
    local_path: str
    sample_rate: int
    format: Literal["flac", "wav", "mp3_transcoded"]
    source_url: str
    job_id: int = 0
    license_status: str = "unknown"
    duration_sec: float = 0.0


@dataclass
class SpeakerSegment:
    start_time: float
    end_time: float
    speaker_local_id: str
    confidence: float
    overlap: bool


@dataclass
class Utterance:
    start_time: float
    end_time: float
    audio_segment_path: str


@dataclass
class ProcessedUtterance:
    audio_path: str
    snr_before: float   # WADA-SNR (디노이징 전, SNR 게이트 기준)
    snr_after: Optional[float]  # WADA-SNR (디노이징 후, None이면 측정 실패 → 원본 롤백)
    start_time: float
    end_time: float
    speaker_id: str = ""
    source_type: str = ""
    source_url: str = ""
    license_status: str = "unknown"
    transcript: Optional[str] = None
    emotion_label: Optional[str] = None
    text_emotion_label: Optional[str] = None  # 텍스트 교차검증 결과 (모니터링용)
    instruction_text: Optional[str] = None
    verbatim_flag: bool = False
    source_sample_rate: int = 0  # 업샘플링 여부 추적용 (필터링/가중치 조정에 활용)
    demucs_removed: bool = False       # 소믈리에가 이 세그먼트에 Demucs 음악제거를 적용했는지
    sepreformer_applied: bool = False  # 소믈리에가 이 세그먼트(의 일부)에 SepReformer
                                        # overlap 분리를 적용했는지 — 모니터링에서 "음악제거만/
                                        # overlap만 따로 듣기", "이 둘 제외하고 수율 계산"에 사용
                                        # (2026-08-27). manifest.jsonl(RFP 정본)에는 안 씀 —
                                        # ManifestWriter._build_record()가 필드를 화이트리스트로
                                        # 골라 쓰므로 여기 추가해도 manifest.jsonl엔 안 새어나감.
    language: Optional[str] = None     # Whisper 자동감지 언어(ko/en/...) — args.korean 강제로
                                        # 인한 비한국어 오디오 헛소리 전사 필터링용(2026-08-27).
                                        # 이 필드가 채워진 세그먼트는 이미 언어 게이트를 통과한
                                        # 것들이라 "ko"만 나옴(비한국어는 ASR 자체가 스킵됨,
                                        # main_original_ASR_MoE.py의 asr() 참고) — 과거(게이트
                                        # 적용 전) 데이터 백필에서는 ko 아닌 값도 나올 수 있음.
    text_whisper: Optional[str] = None    # 한국어 3모델 앙상블(2026-08-27) 개별 모델 원문 —
    text_nemotron: Optional[str] = None   # transcript는 ROVER 다수결 결과만 담으므로 모델별
    text_qwen3_asr: Optional[str] = None  # 비교/디버깅용으로 별도 보존. 앙상블 미적용이면 전부 None.
                                           # manifest.jsonl(RFP 스키마)엔 안 씀 — ManifestWriter가
                                           # 화이트리스트로 골라 쓰므로 여기 추가해도 안 새어나감.

    @property
    def duration(self) -> float:
        return round(self.end_time - self.start_time, 6)


@dataclass
class TranscriptResult:
    transcript: str
    tag_coverage: float
    cer_estimate: Optional[float] = None


@dataclass
class AnnotationTask:
    utterance_id: str
    audio_path: str
    transcript: str
    emotion_label: str
