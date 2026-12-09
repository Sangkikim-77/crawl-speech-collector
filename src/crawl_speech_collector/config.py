import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import yaml


def _resolve_env(value: str) -> str:
    def _replacer(m: re.Match) -> str:
        expr = m.group(1)
        if ":-" in expr:
            var, default = expr.split(":-", 1)
            return os.environ.get(var.strip(), default.strip())
        return os.environ.get(expr.strip(), m.group(0))
    return re.sub(r"\$\{([^}]+)\}", _replacer, value)


def _resolve_dict(data: object) -> object:
    if isinstance(data, dict):
        return {k: _resolve_dict(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_resolve_dict(v) for v in data]
    if isinstance(data, str):
        return _resolve_env(data)
    return data


def _parse_bool(value) -> bool:
    """YAML에 ${VAR:-true} 식으로 env-치환되는 bool 필드용 — 치환 후엔
    항상 문자열이 되므로 bool("false")가 True가 되는 흔한 함정을 피한다."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


@dataclass
class NasConfig:
    path: str = "/data/shared"
    data_dir: str = "crawled_speech"   # /data/shared/crawled_speech/
    soft_limit_gb: float = 900.0
    hard_limit_gb: float = 950.0
    monitor_interval_sec: int = 60

    @property
    def root(self) -> Path:
        return Path(self.path) / self.data_dir


@dataclass
class CrawlerConfig:
    max_parallel: int = 4
    retry_count: int = 3
    retry_backoff_sec: list[int] = field(default_factory=lambda: [30, 60, 120])
    crawl_interval_sec: int = 21600    # 6시간 — 에피소드 신규 다운로드 주기
    discover_interval_sec: int = 86400 # 24시간 — 새 채널 탐색 주기
    # 채널당 사이클당 다운로드 개수(--limit) 기본값에 플랫폼별 배율을 곱한다.
    # youtube는 채널 수(773개)가 podcast/radio(수십~수백 개)보다 압도적으로
    # 많아서, 같은 배율이면 전체 다운로드량이 youtube에 쏠린다 — radio/podcast
    # 채널은 한 번 볼 때 더 깊이(과거 에피소드까지) 받도록 배율을 높여 보정.
    platform_limit_multiplier: dict[str, float] = field(
        default_factory=lambda: {"youtube": 1.0, "podcast": 3.0, "radio": 5.0}
    )
    # discover_new()에서 카테고리(10개)당 신규 채널을 몇 개씩 찾을지 — 소스별
    # 독립 할당량. youtube는 이미 채널 수가 압도적으로 많아 낮게, podcast는
    # radio/youtube 대비 채널 수가 적어 비율을 맞추려고 높게 잡아둠. 라디오는
    # 할당량 없음(방송사 공식 카탈로그 전수조회, 소스 코드에 고정).
    discover_youtube_limit_per_category: int = 3
    discover_podcast_limit_per_category: int = 20


@dataclass
class DiarizationConfig:
    confidence_threshold: float = 0.85   # LLD §3.3 고정값


@dataclass
class VadConfig:
    min_duration_sec: float = 1.0        # LLD §4.2 (성우 예외 제외)
    max_duration_sec: float = 20.0
    silence_threshold_ms: int = 300
    threshold: float = 0.5


@dataclass
class SnrConfig:
    threshold_db: float = 35.0           # LLD §5.2
    artifact_threshold: float = 0.5


@dataclass
class TranscriberConfig:
    tag_sample_ratio: float = 0.05       # 인간 검수 비율 5%


@dataclass
class EmotionConfig:
    pass                                 # 모델 파라미터는 구현 시 추가


@dataclass
class InstructionConfig:
    min_ratio: float = 0.10              # LLD §8.3
    diversity_threshold: float = 0.70


@dataclass
class ProcessingConfig:
    workers: Union[str, int] = "auto"   # "auto" → os.cpu_count()
    poll_interval_sec: int = 60          # Processor 데몬 DB 폴링 간격
    batch_size: int = 4                  # 폴링당 최대 처리 잡 수
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    snr: SnrConfig = field(default_factory=SnrConfig)
    transcriber: TranscriberConfig = field(default_factory=TranscriberConfig)
    emotion: EmotionConfig = field(default_factory=EmotionConfig)
    instruction: InstructionConfig = field(default_factory=InstructionConfig)
    dedup_redis_url: str = "redis://localhost:6379"


@dataclass
class DatabaseConfig:
    host: str = "localhost"
    port: int = 3306
    user: str = "aihub"
    password: str = ""
    database: str = "crawl_speech"      # aihub MySQL에 추가하는 별도 DB
    pool_size: int = 10
    pool_timeout: int = 30


@dataclass
class MinioConfig:
    """2026-10-08 추가 — NAS 용량 문제로 raw_source/dataset을 MinIO로
    옮기는 기능의 on/off 스위치. enabled=False가 기본값(안전한 기본
    동작=로컬 보관, config.yaml에 명시적으로 켜야만 동작) — 이 설정이
    없거나 config.yaml 자체가 없는 환경(테스트 등)에서도 기존 동작을
    그대로 유지하기 위함. access_key/secret_key는 여기 안 두고
    rclone_config가 가리키는 rclone.conf 파일에 별도 보관(git에 안 남게)."""
    enabled: bool = False
    remote: str = "miniocs:crawled-speech"
    rclone_bin: str = (
        "/data/user/workspace/gitlab/crawl-speech-collector/.tmp_migration/rclone"
    )
    rclone_config: str = "/data/user/.config/rclone/rclone.conf"


@dataclass
class Config:
    nas: NasConfig = field(default_factory=NasConfig)
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    minio: MinioConfig = field(default_factory=MinioConfig)


def load_config(config_path: Union[Path, str] = "config.yaml") -> Config:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:
        pass

    config_path = Path(config_path)
    if not config_path.exists():
        return Config()

    with open(config_path, encoding="utf-8") as f:
        raw = f.read()

    data = yaml.safe_load(raw)
    data = _resolve_dict(data) if data else {}

    nas_d = data.get("nas", {})
    cr_d = data.get("crawler", {})
    pr_d = data.get("processing", {})
    db_d = data.get("database", {})
    minio_d = data.get("minio", {})

    vad_d = pr_d.get("vad", {})
    snr_d = pr_d.get("snr", {})
    dia_d = pr_d.get("diarization", {})
    tr_d  = pr_d.get("transcriber", {})
    ins_d = pr_d.get("instruction", {})

    return Config(
        nas=NasConfig(
            path=nas_d.get("path", "/data/shared"),
            data_dir=nas_d.get("data_dir", "crawled_speech"),
            soft_limit_gb=float(nas_d.get("soft_limit_gb", 900)),
            hard_limit_gb=float(nas_d.get("hard_limit_gb", 950)),
            monitor_interval_sec=int(nas_d.get("monitor_interval_sec", 60)),
        ),
        crawler=CrawlerConfig(
            max_parallel=int(cr_d.get("max_parallel", 4)),
            retry_count=int(cr_d.get("retry_count", 3)),
            retry_backoff_sec=list(cr_d.get("retry_backoff_sec", [30, 60, 120])),
            crawl_interval_sec=int(cr_d.get("crawl_interval_sec", 21600)),
            discover_interval_sec=int(cr_d.get("discover_interval_sec", 86400)),
            platform_limit_multiplier=dict(cr_d.get(
                "platform_limit_multiplier",
                {"youtube": 1.0, "podcast": 3.0, "radio": 5.0},
            )),
            discover_youtube_limit_per_category=int(
                cr_d.get("discover_youtube_limit_per_category", 3)
            ),
            discover_podcast_limit_per_category=int(
                cr_d.get("discover_podcast_limit_per_category", 20)
            ),
        ),
        processing=ProcessingConfig(
            workers=pr_d.get("workers", "auto"),
            poll_interval_sec=int(pr_d.get("poll_interval_sec", 60)),
            batch_size=int(pr_d.get("batch_size", 4)),
            diarization=DiarizationConfig(
                confidence_threshold=float(dia_d.get("confidence_threshold", 0.85)),
            ),
            vad=VadConfig(
                min_duration_sec=float(vad_d.get("min_duration_sec", 1.0)),
                max_duration_sec=float(vad_d.get("max_duration_sec", 20.0)),
                silence_threshold_ms=int(vad_d.get("silence_threshold_ms", 300)),
                threshold=float(vad_d.get("threshold", 0.5)),
            ),
            snr=SnrConfig(
                threshold_db=float(snr_d.get("threshold_db", 35.0)),
                artifact_threshold=float(snr_d.get("artifact_threshold", 0.5)),
            ),
            transcriber=TranscriberConfig(
                tag_sample_ratio=float(tr_d.get("tag_sample_ratio", 0.05)),
            ),
            instruction=InstructionConfig(
                min_ratio=float(ins_d.get("min_ratio", 0.10)),
                diversity_threshold=float(ins_d.get("diversity_threshold", 0.70)),
            ),
            dedup_redis_url=pr_d.get("dedup_redis_url",
                                     os.environ.get("REDIS_URL", "redis://localhost:6379")),
        ),
        database=DatabaseConfig(
            host=str(db_d.get("host", os.environ.get("DB_HOST", "localhost"))),
            port=int(db_d.get("port", os.environ.get("DB_PORT", 3306))),
            user=str(db_d.get("user", os.environ.get("DB_USER", "aihub"))),
            password=str(db_d.get("password", os.environ.get("DB_PASSWORD", ""))),
            database=str(db_d.get("database", "crawl_speech")),
            pool_size=int(db_d.get("pool_size", 10)),
            pool_timeout=int(db_d.get("pool_timeout", 30)),
        ),
        minio=MinioConfig(
            enabled=_parse_bool(minio_d.get("enabled", False)),
            remote=str(minio_d.get("remote", MinioConfig().remote)),
            rclone_bin=str(minio_d.get("rclone_bin", MinioConfig().rclone_bin)),
            rclone_config=str(minio_d.get("rclone_config", MinioConfig().rclone_config)),
        ),
    )
