import contextlib
import hashlib
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click

from .config import load_config
from .models import RawAudioRecord
from .error_map import classify_download_error, classify_channel_error
from .exceptions import RateLimitError
from .youtube_gate import (
    YOUTUBE_MAX_CONCURRENT,
    YOUTUBE_SEMAPHORE_WAIT_SEC,
    is_youtube_url as _is_youtube_url,
    youtube_cooldown as _youtube_cooldown,
    youtube_semaphore as _youtube_semaphore,
    youtube_slot_available as _youtube_slot_available,
)

# ── MinIO 아카이브 헬퍼(2026-10-08) ────────────────────────────────────────────
# NAS 용량 문제로 raw_source를 로컬에 상시 보관하지 않기로 함 — 다운로드
# 완료 직후 MinIO에 올리고 로컬에서 지운다(소믈리에는 처리 시점에 필요한
# 것만 다시 받아옴, sommelier_process.py의 동일 패턴 참고).
#
# on/off는 config.yaml의 minio.enabled로 명시적으로 제어한다(파일 존재
# 여부로 암묵적으로 판단하지 않음 — "진짜 꺼져있는지 설정이 안 됐을
# 뿐인지" 헷갈리는 걸 방지). _configure_minio_archive()가 crawl() 커맨드
# 시작 시 cfg.minio 값으로 아래 모듈 전역을 채운다 — 기본값(enabled=False)
# 이면 rclone 바이너리/설정이 실제로 있어도 그냥 건너뛰고 기존 동작
# (로컬에 그대로 보관)을 유지한다.
_MINIO_ENABLED = False
MINIO_RCLONE_BIN = "/data/user/workspace/gitlab/crawl-speech-collector/.tmp_migration/rclone"
MINIO_RCLONE_CONFIG = "/data/user/.config/rclone/rclone.conf"
MINIO_REMOTE = "miniocs:crawled-speech"


def _configure_minio_archive(cfg) -> None:
    """crawl() 시작 시 호출 — config.yaml의 minio.* 값을 모듈 전역에 반영."""
    global _MINIO_ENABLED, MINIO_RCLONE_BIN, MINIO_RCLONE_CONFIG, MINIO_REMOTE
    _MINIO_ENABLED = bool(cfg.minio.enabled)
    MINIO_RCLONE_BIN = cfg.minio.rclone_bin
    MINIO_RCLONE_CONFIG = cfg.minio.rclone_config
    MINIO_REMOTE = cfg.minio.remote


def _minio_archive_available() -> bool:
    return (_MINIO_ENABLED
            and os.path.isfile(MINIO_RCLONE_BIN)
            and os.path.isfile(MINIO_RCLONE_CONFIG))


def _minio_archive_upload_and_delete(local_path: str, raw_root: Path, log_fn=None) -> None:
    """다운로드 완료된 raw_source 파일을 MinIO에 올리고 성공하면 로컬에서
    지운다. 실패해도 예외를 던지지 않음 — 다운로드 자체는 이미 성공했으니
    아카이브가 당장 안 돼도 로컬에 파일이 남아있을 뿐 데이터 손실은 없다
    (용량이 그만큼 안 비워질 뿐, 다음 수동/배치 정리로 보완 가능)."""
    if not _minio_archive_available():
        return
    try:
        rel = Path(local_path).relative_to(raw_root)
    except ValueError:
        return
    key = f"{MINIO_REMOTE}/raw_source/{rel.as_posix()}"
    try:
        r = subprocess.run(
            [MINIO_RCLONE_BIN, "--config", MINIO_RCLONE_CONFIG, "copyto", local_path, key],
            capture_output=True, text=True, timeout=1800,
        )
        if r.returncode == 0:
            os.remove(local_path)
        elif log_fn:
            log_fn(f"MinIO 업로드 실패(로컬 유지): {rel} — {r.stderr.strip()[:200]}", err=True)
    except Exception as exc:
        if log_fn:
            log_fn(f"MinIO 업로드 예외(로컬 유지): {rel} — {exc}", err=True)


# ── NAS 용량 헬퍼 ──────────────────────────────────────────────────────────────

def _nas_used_gb(nas_root: Path) -> float:
    """nas_root 디렉토리 실제 점유 크기(GB). du -sb 사용."""
    import subprocess
    try:
        r = subprocess.run(
            ["du", "-sb", str(nas_root)],
            capture_output=True, text=True, timeout=60,
        )
        if r.returncode == 0:
            return int(r.stdout.split()[0]) / 1024 ** 3
    except Exception:
        pass
    return 0.0

# ── 컬러 로그 헬퍼 ─────────────────────────────────────────────────────────────

_log_lock = threading.Lock()

_PFX_D = click.style("[DISCOVER] ", fg="cyan",  bold=True)   # 채널 탐색 워커
_PFX_C = click.style("[CRAWL]    ", fg="green", bold=True)   # 크롤 워커

_KST = timezone(timedelta(hours=9))


def _log(msg: str, err: bool = False, tag: str = "") -> None:
    """멀티스레드 안전 echo. 항상 KST 시각을 앞에 붙이고, tag가 있으면
    [tag]를 그 뒤에 덧붙인다 — 여러 워커가 동시에 찍는 로그를 구분하기 위함
    (tag 예: "C-W3"=크롤 풀 3번 슬롯, "C-W3|a1b2c3d4"=그 슬롯에서 처리 중인
    특정 에피소드). 8개 워커가 병렬로 쓰다 보니 로그가 뒤섞이기 쉬워서,
    사람이 나중에 grep으로 "같은 작업" 줄만 걸러낼 수 있게 하는 목적.
    """
    prefix = datetime.now(_KST).strftime("%H:%M:%S") + " "
    if tag:
        prefix += click.style(f"[{tag}] ", fg="cyan")
    with _log_lock:
        click.echo(prefix + msg, err=err)


def _short_id(url: str) -> str:
    """URL을 8자 해시로 축약 — 로그에서 "같은 에피소드"를 잇는 짧은 식별자.
    실제 영상/에피소드 ID 포맷이 플랫폼마다 달라(youtube/rss/generic) 통일된
    ID를 뽑기 어려우므로, URL 자체의 해시를 대신 쓴다."""
    return hashlib.md5(url.encode()).hexdigest()[:8]


# 유튜브 쿨다운 게이트/세마포어(YOUTUBE_MAX_CONCURRENT 등)는 파일 상단에서
# youtube_gate.py로부터 import — crawler/channel_discovery.py와 공유한다.


class _WorkerSlots:
    """ThreadPoolExecutor 워커에게 1..n 슬롯 번호를 배정 — 로그에서 어느
    워커가 찍은 줄인지 구분하기 위함(스레드 이름만으로는 사람이 알아보기
    어려워서 짧은 순번으로 매핑). pool_label로 크롤("C")/탐색("D") 풀을
    구분한다."""

    def __init__(self, n: int, pool_label: str) -> None:
        self._q: queue.Queue[int] = queue.Queue()
        for i in range(1, max(1, n) + 1):
            self._q.put(i)
        self._label = pool_label

    @contextlib.contextmanager
    def acquire(self):
        slot = self._q.get()
        try:
            yield f"{self._label}-W{slot}"
        finally:
            self._q.put(slot)


def _ok(s: str) -> str:
    return click.style("✔ ", fg="bright_green") + s


def _err(s: str) -> str:
    return click.style("✘ ", fg="red", bold=True) + s


def _effective_limit(cfg, base_limit: int, platform: str | None) -> int:
    """채널당 --limit에 플랫폼별 배율을 곱한 실제 값.

    youtube는 채널 수가 압도적으로 많아 그대로 두고, podcast/radio는 채널
    수가 적은 대신 한 번 볼 때 더 깊이 받도록 배율을 높여 전체 다운로드량이
    한쪽으로 쏠리지 않게 보정한다 (cfg.crawler.platform_limit_multiplier).
    """
    if cfg is None:
        return base_limit
    mult = getattr(cfg.crawler, "platform_limit_multiplier", None) or {}
    factor = mult.get(platform or "youtube", 1.0)
    return max(1, round(base_limit * factor))


def _tier_label(tier: int) -> str:
    fg = "bright_green" if tier == 1 else "yellow"
    return click.style(f"[{tier}티어]", fg=fg, bold=True)


# ── 공용 헬퍼 ──────────────────────────────────────────────────────────────────

def _build_raw_record(local_path: str, source_url: str,
                      license_status: str = "unknown") -> RawAudioRecord:
    """local_path 파일에서 RawAudioRecord 재구성. Processor 데몬이 사용."""
    ext = Path(local_path).suffix.lower().lstrip(".")
    if ext == "flac":
        fmt = "flac"
    elif ext == "wav":
        fmt = "wav"
    else:
        fmt = "mp3_transcoded"

    sample_rate = 0
    if ext in ("wav", "flac"):
        try:
            import soundfile as sf
            sample_rate = sf.info(local_path).samplerate
        except Exception:
            pass
    if sample_rate == 0:
        sample_rate = 44100

    return RawAudioRecord(
        local_path=local_path,
        sample_rate=sample_rate,
        format=fmt,
        source_url=source_url,
        license_status=license_status,
    )


def _process_one_job(sm, pipeline, manifest_writer, dedup_engine, job: dict,
                     output_dir: str, label: str | None = None) -> bool:
    """
    download-done 잡 하나를 처리 파이프라인으로 실행.
    성공 시 True, 실패 시 False 반환 (예외 전파 없음).
    """
    pfx = f"[{label}] " if label else ""
    episode_url = job["episode_url"]
    local_path = job.get("local_path")

    if not local_path:
        sm.upsert_job(episode_url, "process", "failed",
                      error="local_path 없음 — Crawler가 저장하지 않았거나 구버전 잡")
        return False

    if not Path(local_path).exists():
        sm.upsert_job(episode_url, "process", "failed",
                      error=f"파일 없음: {local_path}")
        return False

    raw = _build_raw_record(local_path, episode_url,
                            license_status=job.get("license_status", "unknown"))
    job_id = sm.upsert_job(episode_url, "process", "running")
    sm.start_heartbeat(job_id, "process")

    try:
        results = pipeline.run([raw], manifest_writer, dedup_engine, output_dir, label=label)
        sm.stop_heartbeat()
        sm.upsert_job(episode_url, "process", "done")
        _log(f"  {pfx}{_ok(episode_url + ': ' + str(len(results)) + '개 발화')}")
        return True
    except Exception as exc:
        sm.stop_heartbeat()
        sm.upsert_job(episode_url, "process", "failed", error=str(exc))
        _log(f"  {pfx}{_err(episode_url + ': ' + str(exc))}", err=True)
        return False


# ── CLI 그룹 ──────────────────────────────────────────────────────────────────

@click.group()
@click.version_option()
@click.pass_context
def main(ctx):
    """crawl-speech-collector: 한국어 구어체 음성 크롤링 파이프라인."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config()


# ── process 명령 ──────────────────────────────────────────────────────────────

@main.command()
@click.option("--poll-interval", default=None, type=int, show_default=True,
              help="DB 폴링 간격 (초). 미지정 시 config.processing.poll_interval_sec 사용.")
@click.option("--batch-size", default=None, type=int, show_default=True,
              help="폴링당 최대 처리 잡 수. 미지정 시 config.processing.batch_size 사용.")
@click.pass_context
def process(ctx, poll_interval, batch_size):
    """다운로드 완료 잡 폴링 → 처리 파이프라인 실행 (H100 서버 데몬).

    \b
    동작:
      jobs(stage='download', status='done') 폴링
      → Pipeline.run() (Diarization → VAD → SNR → Normalize → Transcribe → Emotion → Manifest)
      → jobs(stage='process', status='done') 기록
    SIGTERM / Ctrl+C 수신 시 현재 배치 완료 후 graceful shutdown.
    """
    from .state_manager.state_manager import StateManager
    from .processor.pipeline import Pipeline
    from .processor.manifest_writer import ManifestWriter
    from .processor.dedup_engine import NullDedupEngine

    cfg = ctx.obj["config"]
    interval = poll_interval if poll_interval is not None else cfg.processing.poll_interval_sec
    batch = batch_size if batch_size is not None else cfg.processing.batch_size

    nas_root = Path(cfg.nas.path) / cfg.nas.data_dir

    try:
        sm = StateManager(cfg, server_id="h100")
    except Exception as exc:
        raise click.ClickException(f"DB 접속 실패: {exc}")

    pipeline = Pipeline(cfg)
    manifest_writer = ManifestWriter()
    dedup_engine = NullDedupEngine()

    shutdown = threading.Event()

    def _handle_signal(signum, frame):
        click.echo(f"\nSignal {signum} 수신 — 현재 배치 완료 후 종료합니다...")
        shutdown.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    click.echo(f"Processor 데몬 시작 (폴링 간격: {interval}초, 배치: {batch}개)")

    while not shutdown.is_set():
        try:
            jobs = sm.get_unprocessed_downloads(limit=batch)
        except Exception as exc:
            click.echo(f"폴링 오류: {exc}", err=True)
            shutdown.wait(interval)
            continue

        if not jobs:
            shutdown.wait(interval)
            continue

        click.echo(f"처리 대상 {len(jobs)}개 jobs")
        for idx, job in enumerate(jobs, start=1):
            if shutdown.is_set():
                break
            _process_one_job(sm, pipeline, manifest_writer, dedup_engine, job,
                            str(nas_root), label=f"job-{idx}")

        if not shutdown.is_set():
            shutdown.wait(interval)

    click.echo("Processor 데몬 종료.")


# ── crawl 명령 ────────────────────────────────────────────────────────────────

@main.command()
@click.option("--mode", default="run",
              type=click.Choice(["seed", "discover", "run", "url"]),
              show_default=True,
              help="seed: YAML 시드 로드+크롤(수동 1회성, 데몬 자동 등록은 폐지됨) | "
                   "discover: 새 채널 탐색+등록 | run: DB active 채널 크롤 | "
                   "url: 단건 직접 다운로드")
@click.option("--yaml", "yaml_path", default="discovery_keywords.yaml", show_default=True,
              help="discovery_keywords.yaml 경로 (seed/discover 모드).")
@click.option("--url", default="", help="에피소드 URL 직접 지정 (url 모드).")
@click.option("--channel-id", default="manual", help="url 모드: 저장 폴더명.")
@click.option("--limit", default=3, show_default=True,
              help="채널당 최신 에피소드 다운로드 수 (seed/run 모드).")
@click.option("--tier", default=0, show_default=True,
              help="run 모드: 대상 tier (0=전체, 2=discovered 기본, 9/10/99=격리·차단 — "
                   "tier=1 자동 부여는 2026-08-22부로 폐지, 향후 수율 기반 재도입 예정).")
@click.option("--daemon", is_flag=True, default=False,
              help="데몬 모드: 사이클(탐색+크롤 동시 실행)을 무한 반복. "
                   "한 사이클이 crawl_interval_sec보다 오래 걸리면 대기 없이 "
                   "바로 다음 사이클 시작 — 항상 매 사이클마다 탐색도 같이 함.")
@click.pass_context
def crawl(ctx, mode, yaml_path, url, channel_id, limit, tier, daemon):
    """채널 크롤링 및 오디오 다운로드 (CPU 서버).

    \b
    모드별 동작:
      seed     — discovery_keywords.yaml(seed_channels 섹션, 있는 경우) → DB upsert → 각 채널 최신 N개 다운로드
      discover — 카테고리 키워드 탐색 → 새 채널 DB 등록 → 최신 N개 다운로드
      run      — DB active 채널 전체 크롤 (seed+discovered 통합)
      url      — --url로 지정한 단일 에피소드 직접 다운로드

    --daemon 플래그: 탐색+크롤을 매 사이클마다 함께 실행, 끝나면 최소
    crawl_interval_sec만큼 대기 후(이미 그만큼 지났으면 바로) 반복.
    SIGTERM / Ctrl+C 수신 시 현재 사이클 완료 후 종료.
    """
    from .crawler.channel_discovery import ChannelDiscovery
    from .crawler.crawler import Crawler

    cfg = ctx.obj["config"]
    _configure_minio_archive(cfg)
    nas_root = Path(cfg.nas.path) / cfg.nas.data_dir
    raw_root = nas_root / "raw_source"
    crawler = Crawler(raw_root=raw_root)
    discovery = ChannelDiscovery()

    # ── url 모드 ──────────────────────────────────────────────
    if mode == "url":
        if not url:
            raise click.UsageError("url 모드에는 --url 필요")
        click.echo(f"다운로드: {url}")
        record = crawler.fetch_episode(channel_id, url)
        click.echo(f"저장: {record.local_path}  [{record.format}, {record.sample_rate}Hz]")
        return

    # ── seed 모드 ─────────────────────────────────────────────
    if mode == "seed":
        seeds = discovery.load_seeds(yaml_path)
        click.echo(f"시드 채널 {len(seeds)}개 로드 완료")
        _crawl_channel_list(seeds, crawler, discovery, limit, cfg=cfg)
        return

    # ── discover 모드 (수동 1회) ──────────────────────────────
    if mode == "discover":
        _run_discover_cycle(cfg, discovery, crawler, yaml_path, limit)
        return

    # ── run 모드 (단발 또는 데몬) ─────────────────────────────
    if not daemon:
        _run_crawl_cycle(cfg, discovery, crawler, limit, tier)
        return

    # ── 데몬 루프 ──────────────────────────────────────────────
    crawl_interval = cfg.crawler.crawl_interval_sec
    # discover_interval_sec는 더 이상 안 씀 — 매 사이클마다 탐색+크롤 항상 같이 실행(아래 사유 참고).

    shutdown = threading.Event()

    def _handle_signal(signum, frame):
        _log(f"\nSignal {signum} 수신 — 현재 사이클 완료 후 종료합니다...")
        shutdown.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    nas_root = Path(cfg.nas.path) / cfg.nas.data_dir
    soft_limit = cfg.nas.soft_limit_gb
    hard_limit = cfg.nas.hard_limit_gb

    # 사이클 통계 기록용 — 실패해도 크롤 자체는 계속돼야 하므로 초기화
    # 실패 시 None으로 두고 이후 기록만 건너뛴다.
    try:
        from .state_manager.state_manager import StateManager
        sm_stats = StateManager(cfg)
    except Exception as exc:
        _log(click.style(f"[경고] 사이클 통계 기록용 DB 연결 실패, 통계 기록 비활성화: {exc}",
                          fg="yellow"))
        sm_stats = None

    _log(
        f"Crawler 데몬 시작 "
        f"(크롤 주기: {crawl_interval}초, 매 사이클마다 탐색 동시 실행, "
        f"NAS soft/hard: {soft_limit}/{hard_limit}GB)"
    )

    while not shutdown.is_set():
        # ── NAS 용량 확인 ─────────────────────────────────────────
        used_gb = _nas_used_gb(nas_root)
        if used_gb >= hard_limit:
            _log(click.style(
                f"[NAS] 용량 초과 {used_gb:.1f}/{hard_limit}GB — "
                f"GPU 처리 완료 대기 중 (60초 간격 재확인)...",
                fg="red", bold=True,
            ))
            while used_gb >= hard_limit and not shutdown.is_set():
                shutdown.wait(60)
                used_gb = _nas_used_gb(nas_root)
            if shutdown.is_set():
                break
            _log(click.style(
                f"[NAS] 용량 확보 {used_gb:.1f}GB — 크롤 재개", fg="green", bold=True
            ))
        elif used_gb >= soft_limit:
            _log(click.style(
                f"[NAS] 용량 경고 {used_gb:.1f}/{soft_limit}GB (soft limit)",
                fg="yellow",
            ))

        cycle_t0 = time.monotonic()
        # cycle_stats 기록용 — DB 서버 NOW() 기준으로 잡아야 channels.created_at/
        # jobs.completed_at(둘 다 서버 NOW() 기준)과 시간대 불일치 없이 비교 가능.
        cycle_started_at = None
        if sm_stats:
            try:
                cycle_started_at = sm_stats.db_now()
            except Exception:
                pass

        # 탐색 + 크롤 항상 동시 실행. 예전엔 discover_interval(1h) 경과 여부로
        # 탐색을 건너뛰기도 했는데, 실측상 사이클 하나(탐색+크롤 완주)가
        # 8시간 넘게 걸려 그 게이트가 사실상 항상 True — 유일한 효과가 사이클
        # 끝나자마자 바로 다음 사이클이 시작될 때 탐색 한 번 건너뛰는 것뿐이라
        # 의미가 없어 제거하고 매번 같이 돌게 단순화했다.
        _log(click.style("■ 사이클 시작 (탐색+크롤)", fg="magenta", bold=True))
        discover_stats: dict = {}
        crawl_stats: dict = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_d = pool.submit(
                _run_discover_cycle, cfg, discovery, crawler, yaml_path, limit, _PFX_D
            )
            fut_c = pool.submit(
                _run_crawl_cycle, cfg, discovery, crawler, limit, tier, _PFX_C
            )
            for fut, label in ((fut_d, "discover"), (fut_c, "crawl")):
                try:
                    result = fut.result()
                    if label == "discover":
                        discover_stats = result or {}
                    else:
                        crawl_stats = result or {}
                except Exception as exc:
                    _log(click.style(f"[오류] {exc}", fg="red", bold=True), err=True)

        cycle_elapsed = time.monotonic() - cycle_t0
        raw_hits = discover_stats.get("raw_hits", 0)
        raw_by_platform = discover_stats.get("raw_by_platform", {})

        # cycle_stats 재집계(B)를 먼저 계산해서 요약 로그에도 그대로 쓴다 —
        # 예전엔 로그(크롤러 자체 인메모리 카운터, A)와 DB 저장값(B)이 서로
        # 다른 계산식이라 어긋날 여지가 있었는데, 로그가 record_cycle_stats()의
        # 반환값을 쓰면 "로그 숫자 = DB 저장 숫자"가 항상 보장된다(2026-08-24).
        cycle_agg = None
        if sm_stats and cycle_started_at:
            try:
                cycle_ended_at = sm_stats.db_now()
                cycle_agg = sm_stats.record_cycle_stats(
                    cycle_started_at, cycle_ended_at, cycle_elapsed,
                    raw_by_platform,
                    youtube_cooldown_active=_youtube_cooldown.active(),
                    keyword_stats=discover_stats.get("keyword_stats", []),
                )
            except Exception as exc:
                _log(click.style(f"[경고] cycle_stats 기록 실패(무시): {exc}", fg="yellow"))

        if cycle_agg:
            new_by_platform = cycle_agg["new_reg"]
            platform_attempted = cycle_agg["dl_attempted"]
            platform_done = cycle_agg["dl_done"]
            new_registered = sum(new_by_platform.values())
            total_attempted = sum(platform_attempted.values())
            total_done = sum(platform_done.values())
            filtered_out = max(0, raw_hits - new_registered)
        else:
            # 폴백(2026-08-24): DB 연결 실패 등으로 B를 못 쓰면 예전처럼
            # 크롤러 자체 인메모리 카운터(A)로 로그를 찍는다 — 없는 것보단 낫다.
            new_registered = discover_stats.get("new_registered", 0)
            filtered_out = discover_stats.get("filtered_out", 0)
            new_by_platform = discover_stats.get("new_by_platform", {})
            platform_attempted = {}
            platform_done = {}
            for stats in (discover_stats, crawl_stats):
                for p, n in stats.get("platform_attempted", {}).items():
                    platform_attempted[p] = platform_attempted.get(p, 0) + n
                for p, n in stats.get("platform_done", {}).items():
                    platform_done[p] = platform_done.get(p, 0) + n
            total_attempted = discover_stats.get("attempted", 0) + crawl_stats.get("attempted", 0)
            total_done = discover_stats.get("done", 0) + crawl_stats.get("done", 0)

        # 탐색 플랫폼별 검색결과/신규등록 — raw_by_platform/new_by_platform
        # 모두 podcast/radio/youtube로 정확히 분리(2026-08-23, "애플이란건
        # 안써도 된다" 지시로 "apple" 뭉뚱그림 라벨 제거 — discover_new() 참고).
        discover_breakdown = ", ".join(
            f"{p} 검색{raw_by_platform.get(p, 0)}/등록{new_by_platform.get(p, 0)}"
            for p in sorted(set(raw_by_platform) | set(new_by_platform))
        )
        platform_breakdown = ", ".join(
            f"{p} 시도{platform_attempted.get(p, 0)}/완료{platform_done.get(p, 0)}"
            for p in sorted(set(platform_attempted) | set(platform_done))
        )

        # 유튜브 세션 쿨다운 상태 — 사이클 종료 시점 기준. 쿨다운 중이면 이번
        # 사이클의 유튜브 탐색/다운로드 결과가 낮게 나온 이유가 "원래 그런
        # 것"인지 "쿨다운 때문"인지 로그만 보고 바로 구분 가능해야 한다는
        # 요청 대응(2026-08-23).
        yt_cooldown_note = (
            f"유튜브 쿨다운 중(남은 {int(_youtube_cooldown.remaining_sec()/60)}분)"
            if _youtube_cooldown.active() else "유튜브 쿨다운 아님"
        )

        _log(click.style(
            f"■ 사이클 종료 ({cycle_elapsed/60:.1f}분 소요) — "
            f"탐색: 검색결과 {raw_hits}건 → 신규등록 {new_registered}건(필터링 {filtered_out}건)"
            + (f" [{discover_breakdown}]" if discover_breakdown else "")
            + f" / 다운로드: 시도 {total_attempted}건 → 완료 {total_done}건"
            + (f" ({platform_breakdown})" if platform_breakdown else "")
            + f" / {yt_cooldown_note}"
            + f" (다음 사이클까지 {max(0, crawl_interval - cycle_elapsed)/60:.1f}분 대기)",
            fg="magenta", bold=True,
        ))

        shutdown.wait(max(0, crawl_interval - cycle_elapsed))

    _log("Crawler 데몬 종료.")


# 슬롯 부족으로 밀린 채널을 같은 사이클 내에서 최대 몇 번 더 재시도할지
# (2026-08-23) — 무한 루프 방지용 상한. 라운드가 늘수록 이미 슬롯을 잡은
# 다른 채널들이 끝나면서 자리가 빌 가능성이 높아진다.
MAX_SLOT_RETRY_ROUNDS = 3


def _run_pool_with_slot_retries(channels: list[dict], crawl_one, max_workers: int,
                                 pfx: str = "") -> dict:
    """channels를 ThreadPoolExecutor로 처리하되, 유튜브 슬롯이 없어서 목표를
    못 채운(slot_limited) 채널은 실패 확정 대신 같은 사이클 내에서 최대
    MAX_SLOT_RETRY_ROUNDS번 재시도한다(2026-08-23).

    예전엔 슬롯을 못 잡으면 그 채널은 이번 사이클을 통째로 포기하고 다음
    사이클(최대 몇 시간 뒤)까지 기다려야 했다 — 슬롯 3~4개를 놓고 수십~수백
    채널이 경쟁하는 상황에서 대부분이 매 사이클 밀려나기만 하는 문제가 있었다.

    crawl_one(ch)은 (platform, done, attempted, slot_limited) 4-tuple을
    반환해야 한다. platform_channels(채널 수 집계)는 최종적으로 확정된
    시도(성공/실패/재시도 소진)에 대해서만 1씩 늘어난다 — 재시도 중인
    채널을 중복으로 세지 않기 위함.
    """
    platform_episodes: dict[str, int] = {}
    platform_attempted: dict[str, int] = {}
    platform_channels: dict[str, int] = {}
    total_attempted = 0
    total_done = 0

    remaining = list(channels)
    round_num = 0
    while remaining:
        round_num += 1
        next_round: list[dict] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(crawl_one, ch): ch for ch in remaining}
            for fut in as_completed(futures):
                ch = futures[fut]
                try:
                    platform, done, attempted, slot_limited = fut.result()
                except Exception as exc:
                    _log(pfx + _err(str(exc)), err=True)
                    continue
                platform_episodes[platform] = platform_episodes.get(platform, 0) + done
                platform_attempted[platform] = platform_attempted.get(platform, 0) + attempted
                total_done += done
                total_attempted += attempted
                if slot_limited and round_num < MAX_SLOT_RETRY_ROUNDS:
                    next_round.append(ch)
                else:
                    platform_channels[platform] = platform_channels.get(platform, 0) + 1
        remaining = next_round
        if remaining:
            _log(pfx + f"유튜브 슬롯 부족으로 {len(remaining)}개 채널 같은 사이클 내 재시도"
                       f" (라운드 {round_num + 1}/{MAX_SLOT_RETRY_ROUNDS})")

    return {
        "platform_episodes": platform_episodes,
        "platform_attempted": platform_attempted,
        "platform_channels": platform_channels,
        "total_done": total_done,
        "total_attempted": total_attempted,
    }


def _run_crawl_cycle(cfg, discovery, crawler, limit: int, tier: int, pfx: str = "") -> dict:
    """DB active 채널 크롤 1사이클 실행. run 모드 공통 로직.

    Returns:
        dict: 사이클 요약 로그(daemon 루프)용 — {"attempted": int, "done": int}.
    """
    from .state_manager.state_manager import StateManager

    try:
        sm = StateManager(cfg)
        tier_filter = tier if tier > 0 else None
        channels = sm.get_channels_to_crawl(tier=tier_filter)
    except Exception as exc:
        raise click.ClickException(f"DB 접속 실패: {exc}")

    # get_channels_to_crawl()은 last_crawled_at ASC로 정렬돼 있다(오래 안 돈
    # 채널 우선 — 의도된 동작, 유지). 근데 discover가 한 번에 대량 등록한
    # 채널은 last_crawled_at이 전부 NULL이라 discover 순서(카테고리순, 경제
    # 먼저) 그대로 줄서있게 된다 — 이 NULL 그룹만 셔플해서 카테고리 뭉침을
    # 없애고, 이미 크롤 이력이 있는(NOT NULL) 채널들의 "오래된 순" 우선순위는
    # 그대로 둔다.
    never_crawled = [ch for ch in channels if not ch.get("last_crawled_at")]
    already_crawled = [ch for ch in channels if ch.get("last_crawled_at")]
    random.shuffle(never_crawled)
    channels = never_crawled + already_crawled

    if not channels:
        _log(pfx + "크롤링할 채널 없음 (모두 주기 미도래 또는 saturated)")
        return {"attempted": 0, "done": 0, "platform_attempted": {}, "platform_done": {}}

    max_workers = getattr(cfg.crawler, "max_parallel", 4)
    _log(pfx + f"대상 채널 {len(channels)}개 (병렬 {min(max_workers, len(channels))})")
    slots = _WorkerSlots(min(max_workers, len(channels)), "C")

    def _crawl_one(ch: dict) -> tuple[str, int, int, bool]:
        platform = ch.get("platform") or "youtube"
        with slots.acquire() as wtag:
            wtag = f"{wtag}-{platform}"
            eff_limit = _effective_limit(cfg, limit, ch.get("platform"))
            _log(f"{_tier_label(ch['tier'])} "
                 f"{click.style(ch['channel_name'], bold=True)} "
                 f"({ch['category']}, {platform}) — 목표 {eff_limit}개",
                 tag=wtag)
            # 실측(2026-08-23): 슬롯 3~4개가 긴 채널로 거의 계속 차 있으면,
            # 자리가 없는 걸 fetch_episodes()로 후보를 다 검색한 뒤에야
            # 알게 되는 게 낭비다 — 미리 확인해서 검색 자체를 생략한다
            # (최종 게이트는 _download_until()의 실제 acquire가 그대로 맡음).
            # slot_limited=True 반환 시 호출부(_run_pool_with_slot_retries)가
            # 같은 사이클 내에서 재시도한다.
            if platform == "youtube" and not _youtube_slot_available():
                _log(f"{_err('유튜브 동시 다운로드 자리 없음 — 에피소드 후보 검색 생략, 같은 사이클 내 재시도 예정')}",
                     tag=wtag, err=True)
                _log("완료 0개(슬롯 없음, 후보 미확인)", tag=wtag)
                return platform, 0, 0, True
            try:
                episode_urls = discovery.fetch_episodes(
                    ch["channel_url"], limit=eff_limit + 5, sm=sm, channel_id=ch.get("channel_id"),
                    youtube_page_token=ch.get("youtube_page_token"),
                    youtube_backlog_synced=bool(ch.get("youtube_backlog_synced")),
                    rss_synced_before=ch.get("rss_synced_before"),
                )
                new_urls = sm.filter_new_episodes("download", episode_urls)
                _log(f"신규 에피소드 후보 {len(new_urls)}개", tag=wtag)
                done, tripped, attempted, slot_limited = _download_until(
                    crawler, sm, ch["channel_name"], new_urls, eff_limit,
                    worker_tag=wtag, channel_id=ch.get("channel_id"),
                    source_type=ch.get("source_type") or "podcast",
                    duration_hints=discovery.episode_duration_hints)
                # 2026-08-23: 목표치(eff_limit) 대비가 아니라 실제 후보 개수
                # 대비로 표시 — 후보가 target보다 훨씬 적은 채널(예: 5/100)을
                # "목표 대비 완료"로 보면 실패처럼 보이지만, 실제로는 있는
                # 후보를 전부 받은 정상 완주다.
                _log(f"완료 {done}/{len(new_urls)}개(후보 기준, 목표 {eff_limit}개)", tag=wtag)
                if tripped and ch.get("channel_id"):
                    try:
                        sm.demote_channel_to_quarantine(ch["channel_id"], DOWNLOAD_QUARANTINE_TIER,
                                                        DOWNLOAD_QUARANTINE_INTERVAL_HOURS)
                        _log(_err(f"채널 격리 — 다운로드 호스트 장애 추정, "
                                  f"{DOWNLOAD_QUARANTINE_TIER}티어/{DOWNLOAD_QUARANTINE_INTERVAL_HOURS}시간 주기로 전환"),
                             tag=wtag, err=True)
                    except Exception:
                        pass
                elif ch.get("tier") in (DOWNLOAD_QUARANTINE_TIER, CHANNEL_QUARANTINE_TIER) and ch.get("channel_id"):
                    try:
                        sm.restore_channel_from_quarantine(ch["channel_id"], ch["tier"],
                                                           DEFAULT_TIER, DEFAULT_CRAWL_INTERVAL_HOURS)
                        _log(f"채널 격리 해제 — 정상 tier/주기로 복구", tag=wtag)
                    except Exception:
                        pass
                sm.mark_channel_crawled(ch["channel_id"])
                return platform, done, attempted, slot_limited
            except Exception as exc:
                _log(_err("채널 오류: " + str(exc)), tag=wtag, err=True)
                try:
                    if _is_permanent_channel_failure(str(exc)):
                        sm.permanently_block_channel(ch["channel_id"], PERMANENTLY_DEAD_CHANNEL_TIER)
                    else:
                        sm.record_channel_error(ch["channel_id"], str(exc),
                                                CHANNEL_ACCESS_FAILURE_LIMIT,
                                                CHANNEL_QUARANTINE_TIER, CHANNEL_QUARANTINE_INTERVAL_HOURS)
                except Exception:
                    pass
                return platform, 0, 0, False

    result = _run_pool_with_slot_retries(channels, _crawl_one, max_workers, pfx=pfx)
    platform_episodes = result["platform_episodes"]
    platform_attempted = result["platform_attempted"]
    platform_channels = result["platform_channels"]
    total_done = result["total_done"]
    total_attempted = result["total_attempted"]

    summary = ", ".join(
        f"{p} 채널{platform_channels[p]}개/에피소드{platform_episodes[p]}개"
        for p in sorted(platform_episodes)
    )
    _log(pfx + f"크롤 완료 — {summary}")
    return {
        "attempted": total_attempted,
        "done": total_done,
        "platform_attempted": platform_attempted,
        "platform_done": platform_episodes,
    }


def _run_discover_cycle(cfg, discovery, crawler, yaml_path: str, limit: int, pfx: str = "") -> dict:
    """신규 채널 탐색 1사이클 실행. discover 모드 공통 로직.

    Returns:
        dict: 사이클 요약 로그(daemon 루프)용 통계 — raw_hits/new_registered/
        filtered_out(discover_new 참고) + attempted/done(신규 채널 다운로드).
    """
    from .state_manager.state_manager import StateManager

    try:
        sm = StateManager(cfg)
        known = sm.get_all_channel_urls()
    except Exception:
        known = set()
        sm = None

    # 시드(tier=1) YAML 자동 등록은 2026-08-22부로 중단 — tier는 앞으로
    # 수율(yield) 기반으로만 바뀌어야 하는데, 이 자동 재등록이 매 사이클마다
    # tier=1을 강제해(upsert_channel의 LEAST(tier, 새tier) 로직) 격리
    # (tier=9/10)된 시드 채널의 tier/crawl_interval_hours를 계속 되돌려버리는
    # 버그가 있었다(실측 확인, 아직 실제로 발동한 사례는 없었지만 구조적으로
    # 반드시 터짐). 기존 seed_channels.yaml은 discovery_keywords.yaml로
    # 이름을 바꾸고 seed_channels 섹션 자체를 제거했다(중복 등록된 6개
    # 채널은 병합, 나머지 tier=1은 전부 tier=2로 전환, 2026-08-22). load_seeds()/
    # `crawl --mode seed`는 코드는 남겨뒀지만(수동 1회성 등록 용도) 데몬
    # 루프에서는 더 이상 자동 호출하지 않는다.
    # 탐색 키워드는 이제 DB(discovery_keywords 테이블)가 정본이다(2026-08-24)
    # — 예전엔 YAML 파일이라 키워드가 고갈(신규 계속 0건)돼도 코드 배포
    # 없인 못 바꿨는데, DB면 모니터 웹페이지에서 바로 수정→다음 사이클부터
    # 반영된다. DB 연결 실패나 키워드가 하나도 없을 때만(최초 배포 등)
    # YAML로 폴백 — 탐색 자체가 멈추는 것보단 낫다.
    keywords = {}
    if sm:
        try:
            keywords = sm.get_active_discovery_keywords()
        except Exception:
            keywords = {}
    if not keywords:
        keywords = discovery.load_discovery_keywords(yaml_path)
    new_channels, discover_stats = discovery.discover_new(
        keywords, known_urls=known,
        limit_per_category=cfg.crawler.discover_youtube_limit_per_category,
        # Apple Podcasts(iTunes) 검색만 할당량을 따로 잡음 — youtube 대비
        # podcast 채널 비율을 맞추기 위해 config.yaml에서 독립 조절
        # (discover_youtube_limit_per_category / discover_podcast_limit_per_category).
        apple_limit_per_category=cfg.crawler.discover_podcast_limit_per_category,
        log_fn=_log, log_tag="DISCOVER",
        sm=sm,
    )
    by_platform: dict[str, int] = {}
    for ch in new_channels:
        p = ch.get("platform") or "youtube"
        by_platform[p] = by_platform.get(p, 0) + 1
    breakdown = ", ".join(f"{p} {n}" for p, n in sorted(by_platform.items()))
    _log(pfx + f"새 채널 {len(new_channels)}개 발견" + (f" ({breakdown})" if breakdown else ""))
    # keyword_stats는 여기서 바로 저장하지 않는다 — discover_stats에 실어서
    # 반환하면 데몬 루프가 사이클 끝에 record_cycle_stats() 호출 시 같이
    # 넘겨준다(2026-08-24). 그래야 cycle_id가 이미 채번된 상태로 한 번에
    # 저장돼, "예측 후 사후보정" 같은 복잡함 없이 처음부터 정확하다.
    download_stats = _crawl_channel_list(new_channels, crawler, discovery, limit, sm=sm, pfx=pfx, cfg=cfg)
    return {**discover_stats, **download_stats}


# 재시도해도 절대 성공할 수 없는 실패 유형 판정 — 실제 패턴/분류는
# error_map.py 하나로 통합(모니터의 에러 통계 패널과 같은 기준 사용).
# 매 사이클(4시간)마다 무한 재시도하는 낭비를 막기 위해 이런 에피소드는
# "failed_permanent"로 표시해 filter_new_episodes()에서 영구 제외한다(실측:
# 죽은 도메인/피드 하나가 10시간 사이클 동안 수백~수천 줄의 반복 실패
# 로그를 만들어냄). HTTP 500/503/416, 타임아웃, 봇감지 등은 일시적일 수
# 있어 permanent=False로 분류 — 계속 재시도.
def _is_permanent_failure(error_str: str) -> bool:
    return classify_download_error(error_str).permanent


# 실측(2026-08-21): CDN 자체가 죽은 채널(JTBC 레거시 팟캐스트 등)은 백카탈로그
# 전체가 100% 영구실패라, 워커 하나가 사이클 내내(13분+) 이 채널만 붙잡고
# 새 URL을 하나도 못 받는 상황이 발생 — 연속 실패가 이 값을 넘으면 해당
# 채널의 나머지 URL은 이번 사이클에서 포기하고 다음 채널로 넘어간다.
# 팟캐스트/라디오는 한 피드의 에피소드가 대부분 같은 호스트/CDN에 올라가
# 있어(2026-08-22 논의) 연속 영구실패는 "그 에피소드가 죽었다"가 아니라
# "그 채널의 호스트 자체가 죽었다"는 신호로 보는 게 더 정확 — 3회로 낮추고,
# 발동 시 채널 자체를 격리 tier로 보낸다(QUARANTINE_TIER 아래 참고).
CONSECUTIVE_PERMANENT_FAILURE_LIMIT = 3

# 실측(2026-08-24): emokko.dyndns.org 같은 호스트가 죽으면 매 에피소드가
# NETWORK_ERROR(Connection reset by peer 등)로 permanent=False 분류돼
# 위 서킷브레이커가 절대 안 걸린다 — 한 워커가 3시간 가까이(105회 재시도,
# 최종실패 35건) 이 호스트 하나를 순서대로 계속 두드리며 묶여있었음.
# 위 브레이커와 별개로, "같은 에러 카테고리가 연속 N회"면(영구/비영구
# 무관) 그 카테고리가 특정 에피소드가 아니라 호스트/채널 문제라는 신호로
# 보고 동일하게 격리 tier로 보낸다. 영구실패 브레이커보다 조금 여유를
# 둔다 — HTTP 416처럼 재시도하면 성공하는 경우가 섞인 카테고리도 있어서
# 우연의 일치로 3연속 걸리는 것까지 격리시키지 않기 위함.
CONSECUTIVE_SAME_ERROR_LIMIT = 5

# 다운로드 서킷브레이커 발동 시 채널을 이 tier로 격리 + 이 주기(시간)로만
# 재시도. status='blocked'와 달리 active를 유지하며, 다음 재크롤이 서킷
# 브레이커 없이 완주하면 원래 tier/주기로 자동 복구된다
# (state_manager.restore_channel_from_quarantine). 채널 접근 자체가 안 되는
# 경우(CHANNEL_QUARANTINE_TIER, 아래)보다는 덜 심각한 신호라 수율기반
# 1~9 tier 범위 안(최하위)에 두고, 채널 접근 불가는 그 범위 밖 tier=10을
# 완전히 별도 신호로 예약해둔다(2026-08-22 논의).
DOWNLOAD_QUARANTINE_TIER = 9
DOWNLOAD_QUARANTINE_INTERVAL_HOURS = 720  # ~1개월

# 격리 해제 시 복구할 기본값 — 채널의 격리 이전 tier는 추적하지 않고
# 고정값으로 리셋한다(수율 기반 tier 재산정 도입 전까지의 임시값).
# 실측(2026-08-22): tier=2 채널 2,674개 전부 crawl_interval_hours=4로
# 사람이 일괄 설정해둔 상태 — 스키마 기본값(168)과 다르니 반드시 이 값을 써야 함.
DEFAULT_TIER = 2
DEFAULT_CRAWL_INTERVAL_HOURS = 4

# 채널 접근(에피소드 목록 조회) 자체가 연속 실패하는 경우 — 개별 다운로드
# 실패보다 훨씬 심각한 신호(RSS 피드/유튜브 채널 자체에 문제)라 수율 tier
# 범위(1~9) 밖의 별도 sentinel tier=10을 쓰고, 훨씬 긴 3개월 주기로
# 재시도한다. 예전엔 status='blocked'로 만들어 사람이 수동 해제해야 했는데
# (실측: ssenhosting.com 호스트 자체가 죽으며 669개 채널이 한꺼번에
# blocked됨, 2026-08-22), 이제 자동 감지/복구되는 격리로 통합한다.
CHANNEL_ACCESS_FAILURE_LIMIT = 3
CHANNEL_QUARANTINE_TIER = 10
CHANNEL_QUARANTINE_INTERVAL_HOURS = 2160  # ~3개월(90일)

# 플랫폼이 명시적으로 "이 채널은 확정적으로 사라졌다"고 알려주는 경우 —
# 호스트 장애처럼 살아날 수 있는 게 아니라 재시도 자체가 의미 없으므로
# tier=10(3개월 재시도) 대신 곧장 status='blocked' + tier=99로 표시해 사람이
# 확인하게 한다. 실측(2026-08-22): 유튜브 채널 7개가 이 사유로 죽어있었음.
# 패턴은 error_map.CHANNEL_ERROR_CATEGORIES 하나로 통합.
PERMANENTLY_DEAD_CHANNEL_TIER = 99


def _is_permanent_channel_failure(error_str: str) -> bool:
    return classify_channel_error(error_str).permanent


# 실측(2026-08-23, py-spy dump로 확정): yt-dlp가 실제 파일을 스트리밍
# 다운로드하는 코드 경로(yt_dlp/downloader/http.py)에서 SSL 소켓 read()가
# socket_timeout=30 설정에도 불구하고 무한정 블로킹되는 경우가 재현됨(연결은
# 살아있는데 응답이 멈추거나 극도로 느리게 트리클되는 서버 — 개별 recv()
# 호출 자체는 매번 "일단 성공"해서 소켓 타임아웃이 안 걸림). 이 블로킹은
# C 레벨 syscall이라 파이썬에서 스레드를 강제로 끊을 방법이 없다 — 그래서
# 크롤 워커(ThreadPoolExecutor, max_workers=8) 스레드 자체가 여기 갇히면
# 영원히 못 돌아오고, 이게 8번 누적되면(관측: 몇 시간~하루 단위) 풀 전체가
# 고갈돼 사이클이 통째로 멈췄다(2026-08-22/23 두 차례 재현).
#
# 해결: 매 다운로드 시도를 "희생양" 스레드 하나에 위임하고 최대
# FETCH_EPISODE_TIMEOUT_SEC만큼만 join()으로 기다린다. 초과 시 크롤 워커는
# 그 스레드를 포기하고 즉시 다음 URL로 넘어간다 — 희생양 스레드는 백그라운드에
# daemon=True로 영원히 블로킹된 채 남지만(프로세스 종료는 안 막음), 크롤
# 워커 풀 자체의 처리량은 전혀 줄어들지 않는다(예전엔 이 블로킹이 크롤
# 워커 자체를 잡아먹어 풀이 고갈됐음 — 이제는 풀과 무관한 일회성 스레드가
# 대신 갇히므로 크롤은 계속 정상 진행).
FETCH_EPISODE_TIMEOUT_SEC = 180  # socket_timeout(30초) × 재시도(최대 3회) 여유 + 버퍼


def _fetch_episode_with_watchdog(crawler, *args, **kwargs):
    box: dict = {}

    def _run():
        try:
            box["record"] = crawler.fetch_episode(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 — 원본 예외를 그대로 재던지기 위해 보관
            box["exc"] = exc

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=FETCH_EPISODE_TIMEOUT_SEC)
    if t.is_alive():
        raise TimeoutError(
            f"{FETCH_EPISODE_TIMEOUT_SEC}초 내 응답 없음(소켓 레벨 무한 대기로 추정) — 이 시도 포기, "
            f"희생양 스레드는 백그라운드에 남음"
        )
    if "exc" in box:
        raise box["exc"]
    return box["record"]


def _download_until(crawler, sm, channel_name: str, urls: list[str], target: int,
                    worker_tag: str = "", channel_id: int | None = None,
                    source_type: str = "podcast", duration_hints: dict | None = None
                    ) -> tuple[int, bool, int, bool]:
    """urls를 순서대로 시도해 target개 성공할 때까지 다운로드.

    각 에피소드 로그에 worker_tag + URL 해시(_short_id)를 붙여 실패 시
    grep으로 어느 에피소드인지 바로 알 수 있게 한다. 성공 건은 채널 단위
    "완료 X/Y개" 요약(_crawl_one)과 DB job 레코드로 충분히 추적되므로
    에피소드 단위 시작/완료 줄은 찍지 않는다(8워커 병렬 시 줄 수 과다).

    Returns:
        (done, tripped, attempted, slot_limited)
        done: 성공 수.
        tripped: 연속 영구실패 서킷브레이커가 발동했는지(True면 호출자가
                 채널을 격리 tier로 보내야 함).
        attempted: 실제로 다운로드를 시도한 횟수(2026-08-23) — urls 후보
                   개수(목표치)가 아니라 _fetch_episode_with_watchdog를
                   실제로 호출한 횟수만 센다. 슬롯이 없어 한 번도 못
                   시도한 채널이 후보 개수(예: 20~25)를 그대로 "시도"에
                   더해 성공률을 왜곡시키던 문제 수정.
        slot_limited: 유튜브 슬롯이 없어서 target을 못 채우고 중단했는지 —
                      True면 호출자가 같은 사이클 내 재시도 대상으로 삼는다
                      (예전엔 다음 사이클까지, 최대 수 시간 대기해야 했음).
    """
    done = 0
    attempted = 0
    slot_limited = False
    consecutive_permanent = 0
    consecutive_job_ids: list[int] = []
    consecutive_same_category = 0
    last_category_code: str | None = None
    tripped = False
    for ep_url in urls:
        if done >= target:
            break
        # 유튜브 세션 전체가 rate-limit 걸린 상태면(_youtube_cooldown 참고)
        # 이 URL은 물론 이 채널의 나머지 유튜브 URL도 어차피 다 막혀있다 —
        # 헛수고하지 않고 곧장 포기한다(실패로 기록하지도 않음, 다음 사이클에
        # 자연히 다시 시도됨).
        if _is_youtube_url(ep_url) and _youtube_cooldown.active():
            _log(
                f"{_err(f'유튜브 세션 rate-limit 중(남은 {int(_youtube_cooldown.remaining_sec()/60)}분) — 남은 URL 건너뜀')}",
                tag=worker_tag, err=True,
            )
            break
        tag = f"{worker_tag}|{_short_id(ep_url)}" if worker_tag else _short_id(ep_url)
        progress = f"({done + 1}/{target})"
        is_yt = _is_youtube_url(ep_url)
        acquired_yt_slot = False
        if is_yt:
            acquired_yt_slot = _youtube_semaphore.acquire(timeout=YOUTUBE_SEMAPHORE_WAIT_SEC)
            if not acquired_yt_slot:
                # 2026-08-23: 예전엔 "이번 사이클 포기 → 다음 사이클까지 대기"
                # 였는데, slot_limited=True로 호출자에게 알려서 같은 사이클
                # 내에서 재시도되게 바꿈(아래 호출부의 재시도 라운드 참고).
                _log(
                    f"{_err(f'유튜브 동시 다운로드 자리 없음({YOUTUBE_SEMAPHORE_WAIT_SEC}초 대기) — 같은 사이클 내 재시도 예정')}",
                    tag=worker_tag, err=True,
                )
                slot_limited = True
                break
        attempted += 1
        try:
            record = _fetch_episode_with_watchdog(
                crawler, channel_name, ep_url, source_type=source_type,
                duration_hint_sec=(duration_hints or {}).get(ep_url),
                log_fn=_log, log_tag=tag,
            )
            if sm:
                try:
                    file_size = None
                    try:
                        file_size = os.path.getsize(record.local_path)
                    except OSError:
                        pass
                    sm.upsert_job(ep_url, "download", "done",
                                  local_path=record.local_path,
                                  channel_id=channel_id,
                                  duration_sec=record.duration_sec or None,
                                  file_size_bytes=file_size)
                except Exception:
                    pass
                # MinIO 아카이브(2026-10-08) — jobs.local_path는 그대로 두고
                # (경로 문자열 자체가 MinIO object key 계산에도 쓰이는 기준이라
                # DB 스키마/다운스트림 변경 불필요), 실제 파일만 올리고 로컬
                # 에서 지운다. 소믈리에가 처리 시점에 이 local_path 기준으로
                # 다시 받아온다(sommelier_process.py._stage_batch 참고).
                if file_size is not None:
                    _minio_archive_upload_and_delete(record.local_path, crawler.raw_root, log_fn=_log)
            done += 1
            consecutive_permanent = 0
            consecutive_job_ids = []
            consecutive_same_category = 0
            last_category_code = None
        except RateLimitError as exc:
            # 개별 요청 제한(429)이든 세션 단위 제한(retry_after가 훨씬 긺)이든
            # 이 채널만의 문제가 아니라 전체 유튜브 풀에 영향을 주는 신호라
            # 공유 게이트를 걸고 이 채널의 나머지 URL도 곧장 포기한다.
            # 이 채널/에피소드 잘못이 아니므로 failed_permanent가 아니라
            # failed로 남겨 다음 사이클에 재시도되게 한다.
            _youtube_cooldown.trigger(exc.retry_after)
            if sm:
                try:
                    sm.upsert_job(ep_url, "download", "failed", error=str(exc),
                                  channel_id=channel_id)
                except Exception:
                    pass
            _log(
                f"{_err(f'유튜브 세션 rate-limit 발동 — {exc.retry_after/60:.0f}분간 전체 유튜브 다운로드 일시정지: {exc}')}",
                tag=worker_tag, err=True,
            )
            break
        except Exception as exc:
            exc_str = str(exc)
            category = classify_download_error(exc_str)
            status = "failed_permanent" if category.permanent else "failed"
            job_id = None
            if sm:
                try:
                    job_id = sm.upsert_job(ep_url, "download", status, error=exc_str,
                                           channel_id=channel_id)
                except Exception:
                    pass
            marker = " [영구실패]" if status == "failed_permanent" else ""
            _log(f"{progress} {_err('실패' + marker + ': ' + exc_str)}", tag=tag, err=True)

            # 카테고리 무관 "동일 에러 연속" 카운터 — 영구/비영구 둘 다 여기 잡힌다
            # (2026-08-24, emokko.dyndns.org류 NETWORK_ERROR가 permanent=False라
            # 아래 영구실패 브레이커를 절대 못 타던 문제 대응. 아래 참고).
            if category.code == last_category_code:
                consecutive_same_category += 1
            else:
                consecutive_same_category = 1
                last_category_code = category.code

            if status == "failed_permanent":
                consecutive_permanent += 1
                if job_id:
                    consecutive_job_ids.append(job_id)
            else:
                consecutive_permanent = 0
                consecutive_job_ids = []

            # 실측: CDN 자체가 죽은 채널(예: JTBC 레거시 팟캐스트)은 남은
            # 백카탈로그 전체가 100% 영구실패라 워커 하나가 사이클 내내
            # (13분+) 헛수고하며 새 URL을 하나도 못 받는다 — 연속
            # N회 넘으면 이 채널의 나머지 URL은 이번 사이클에서 포기하고
            # 다음 채널로 넘어간다. 이 정도 연속이면 개별 에피소드가 아니라
            # 채널 호스트 자체가 죽었다고 보는 게 맞아, 호출자가 채널을
            # 격리 tier로 보낼 수 있게 tripped=True를 알려준다. 이때
            # 트리거한 job들은 failed_permanent가 아니라 failed로 되돌려
            # (호스트 장애일 뿐일 수 있으니) 격리 해제 후 재시도 대상에 남긴다.
            if status == "failed_permanent" and consecutive_permanent >= CONSECUTIVE_PERMANENT_FAILURE_LIMIT:
                tripped = True
                if sm and consecutive_job_ids:
                    try:
                        sm.downgrade_permanent_failures(consecutive_job_ids)
                    except Exception:
                        pass
                _log(
                    f"{_err(f'채널 다운로드 중단 — 연속 {consecutive_permanent}회 영구실패, 남은 URL 스킵')}",
                    tag=worker_tag, err=True,
                )
                break
            # 실측(2026-08-24): emokko.dyndns.org — 같은 NETWORK_ERROR가
            # permanent=False라 위 브레이커는 못 타지만, 105회 연속 재시도
            # (35건 최종실패)로 워커 하나가 3시간 가까이 묶였다. 영구/비영구
            # 무관하게 "같은 카테고리가 계속 반복"되면 그 자체가 호스트
            # 문제라는 신호 — job은 이미 올바르게 failed(재시도 가능)로
            # 남아있으니 downgrade는 불필요, 채널만 격리한다.
            if consecutive_same_category >= CONSECUTIVE_SAME_ERROR_LIMIT:
                tripped = True
                _log(
                    f"{_err(f'채널 다운로드 중단 — 연속 {consecutive_same_category}회 동일 에러({category.label}), 남은 URL 스킵')}",
                    tag=worker_tag, err=True,
                )
                break
        finally:
            if acquired_yt_slot:
                _youtube_semaphore.release()
    return done, tripped, attempted, slot_limited


def _crawl_channel_list(channels: list[dict], crawler, discovery, limit: int,
                        sm=None, pfx: str = "", cfg=None) -> dict:
    """채널 목록에서 에피소드를 다운로드하고 결과를 출력하는 공통 헬퍼.

    _run_crawl_cycle과 동일하게 cfg.crawler.max_parallel만큼 채널을 병렬
    처리한다 — 기존엔 순차 for 루프라 discover로 한 번에 수백 개 채널이
    쏟아져도 한 번에 하나씩만 처리돼 max_parallel(8) 설정이 사실상
    무의미했다.

    channels는 discover_new()가 찾은 순서 그대로 들어온다(방송사→YouTube→
    Apple검색→Apple차트, 카테고리는 경제가 항상 맨 앞) — 셔플 없이 그대로
    ThreadPoolExecutor에 넣으면 FIFO 큐라 앞쪽(경제 등 먼저 발견된 카테고리)
    채널이 항상 먼저 처리되고, 사이클이 도중에 끊기면(완주한 적 없음, 실측)
    뒤쪽 카테고리는 계속 밀린다. 그래서 처리 순서를 무작위화한다.
    """
    channels = list(channels)
    random.shuffle(channels)

    if sm is None:
        try:
            from .state_manager.state_manager import StateManager
            from .config import load_config
            sm = StateManager(load_config())
        except Exception:
            sm = None

    max_workers = getattr(cfg.crawler, "max_parallel", 4) if cfg else 4
    slots = _WorkerSlots(min(max_workers, len(channels)) or 1, "D")

    def _crawl_one(ch: dict) -> tuple[str, int, int, bool]:
        platform = ch.get("platform") or "youtube"
        with slots.acquire() as wtag:
            wtag = f"{wtag}-{platform}"
            name = ch.get("channel_name", ch["channel_url"])
            eff_limit = _effective_limit(cfg, limit, ch.get("platform"))
            _log(f"{click.style(name, bold=True)}  "
                 f"({ch.get('category', '-')}, {platform}) — 목표 {eff_limit}개",
                 tag=wtag)

            ch_id = None
            if sm:
                try:
                    ch_id = sm.upsert_channel(**ch)
                except Exception as exc:
                    # 실측(2026-08-24): channels.source_type이 ENUM이던 시절,
                    # "youtube"를 넣으려다 strict SQL 모드에서 INSERT 자체가
                    # 거부됐는데 여기서 조용히 삼켜서 신규 채널 등록이 전부
                    # 조용히 실패해도 로그에 아무 흔적이 안 남았다(배포 후
                    # 발견까지 오래 걸림). 이제 최소한 로그는 남긴다.
                    _log(_err(f"채널 DB 등록 실패(무시하고 계속): {exc}"), tag=wtag, err=True)

            # 실측(2026-08-23): 슬롯 3~4개가 긴 채널로 거의 계속 차 있으면,
            # 자리가 없는 걸 fetch_episodes()로 후보를 다 검색한 뒤에야
            # 알게 되는 게 낭비다 — 미리 확인해서 검색 자체를 생략한다
            # (최종 게이트는 _download_until()의 실제 acquire가 그대로 맡음).
            # slot_limited=True 반환 시 호출부(_run_pool_with_slot_retries)가
            # 같은 사이클 내에서 재시도한다.
            if platform == "youtube" and not _youtube_slot_available():
                _log(f"{_err('유튜브 동시 다운로드 자리 없음 — 에피소드 후보 검색 생략, 같은 사이클 내 재시도 예정')}",
                     tag=wtag, err=True)
                _log("완료 0개(슬롯 없음, 후보 미확인)", tag=wtag)
                return platform, 0, 0, True

            try:
                episode_urls = discovery.fetch_episodes(
                    ch["channel_url"], limit=eff_limit + 5, sm=sm, channel_id=ch_id)
            except Exception as exc:
                _log(_err("에피소드 목록 실패: " + str(exc)), tag=wtag, err=True)
                # 신규 발견 채널은 이번이 첫 시도라 record_channel_error()의
                # "연속 3회" 유예를 줄 이력 자체가 없다 — 발견 시점에 정보가
                # 아예 없으면(피드/채널이 죽어있으면) 일반 재크롤 사이클을
                # 3번(tier=2 기준 최대 12시간) 더 기다릴 필요 없이 곧장 격리
                # tier로 등록해 불필요한 재시도를 막는다(2026-08-22 결정).
                if ch_id and sm:
                    try:
                        if _is_permanent_channel_failure(str(exc)):
                            sm.permanently_block_channel(ch_id, PERMANENTLY_DEAD_CHANNEL_TIER)
                        else:
                            sm.demote_channel_to_quarantine(ch_id, CHANNEL_QUARANTINE_TIER,
                                                            CHANNEL_QUARANTINE_INTERVAL_HOURS)
                    except Exception:
                        pass
                return platform, 0, 0, False

            new_urls = episode_urls
            if sm:
                try:
                    new_urls = sm.filter_new_episodes("download", episode_urls)
                except Exception:
                    pass

            _log(f"신규 에피소드 후보 {len(new_urls)}개", tag=wtag)
            done, tripped, attempted, slot_limited = _download_until(
                crawler, sm, name, new_urls, eff_limit, worker_tag=wtag,
                channel_id=ch_id, source_type=ch.get("source_type") or "podcast",
                duration_hints=discovery.episode_duration_hints)
            _log(f"완료 {done}/{len(new_urls)}개(후보 기준, 목표 {eff_limit}개)", tag=wtag)

            if tripped and ch_id and sm:
                try:
                    sm.demote_channel_to_quarantine(ch_id, DOWNLOAD_QUARANTINE_TIER,
                                                    DOWNLOAD_QUARANTINE_INTERVAL_HOURS)
                    _log(_err(f"채널 격리 — 다운로드 호스트 장애 추정, "
                              f"{DOWNLOAD_QUARANTINE_TIER}티어/{DOWNLOAD_QUARANTINE_INTERVAL_HOURS}시간 주기로 전환"),
                         tag=wtag, err=True)
                except Exception:
                    pass

            if ch_id and sm:
                try:
                    sm.mark_channel_crawled(ch_id)
                except Exception:
                    pass
            return platform, done, attempted, slot_limited

    result = _run_pool_with_slot_retries(channels, _crawl_one,
                                          min(max_workers, len(channels)) or 1, pfx=pfx)
    platform_episodes = result["platform_episodes"]
    platform_attempted = result["platform_attempted"]
    platform_channels = result["platform_channels"]
    total_done = result["total_done"]
    total_attempted = result["total_attempted"]

    if platform_episodes:
        summary = ", ".join(
            f"{p} 채널{platform_channels[p]}개/에피소드{platform_episodes[p]}개"
            for p in sorted(platform_episodes)
        )
        _log(pfx + f"신규채널 크롤 완료 — {summary}")
    else:
        _log(pfx + "신규채널 크롤 완료 — 대상 없음")

    return {
        "attempted": total_attempted,
        "done": total_done,
        "platform_attempted": platform_attempted,
        "platform_done": platform_episodes,
    }


# ── admin 명령 ────────────────────────────────────────────────────────────────

@main.command()
@click.option("--db-ping", is_flag=True, help="MySQL 연결 확인.")
@click.option("--reset", is_flag=True, help="잡 상태 초기화.")
@click.option("--job-ids", default="", help="쉼표 구분 job ID 목록.")
@click.option("--backfill-sizes", is_flag=True,
              help="file_size_bytes 컬럼 추가 이전에 완료된 다운로드 job의 "
                   "실제 파일 크기를 os.path.getsize()로 읽어 채운다 — "
                   "모니터 대시보드가 du -sb 대신 DB SUM()을 쓰기 위한 1회성 백필.")
@click.option("--backfill-durations", is_flag=True,
              help="jobs.duration_sec을 ffprobe 실측값으로 (재)채운다(2026-08-28) — "
                   "RSS/yt-dlp 메타데이터 우선 방식이 라디오 소스에서 38.3% NULL, "
                   "일부는 실제 파일과 수 초 오차를 낸 걸 확인해 크롤러를 ffprobe "
                   "실측 우선으로 바꿨다. 이미 완료된 다운로드도 같은 기준으로 "
                   "통일하기 위한 백필 — 대상이 많을 수 있으니 --limit으로 먼저 "
                   "소규모 테스트를 권장.")
@click.option("--only-missing", is_flag=True,
              help="--backfill-durations와 함께: duration_sec이 NULL인 job만 대상으로 한다 "
                   "(기본은 이미 값이 있는 job도 재측정해 덮어씀).")
@click.option("--source-type", "backfill_source_type", default=None,
              help="--backfill-durations와 함께: channels.source_type으로 범위 제한(예: radio).")
@click.option("--limit", "backfill_limit", type=int, default=None,
              help="--backfill-durations와 함께: 처리할 최대 job 수.")
@click.option("--workers", "backfill_workers", type=int, default=8,
              help="--backfill-durations와 함께: ffprobe 병렬 실행 워커 수(기본 8).")
@click.pass_context
def admin(ctx, db_ping, reset, job_ids, backfill_sizes, backfill_durations,
          only_missing, backfill_source_type, backfill_limit, backfill_workers):
    """관리 명령 (DB 연결 확인, 상태 초기화 등)."""
    cfg = ctx.obj["config"]

    if db_ping:
        _do_db_ping(cfg.database)
        return

    if reset:
        ids = [i.strip() for i in job_ids.split(",") if i.strip()]
        if not ids:
            raise click.UsageError("--reset 사용 시 --job-ids 필요")
        from .state_manager.state_manager import StateManager
        sm = StateManager(cfg)
        for job_id in ids:
            sm.reset_job(int(job_id))
            click.echo(f"job_id={job_id}: checkpoints/workers/jobs 삭제 완료")
        return

    if backfill_sizes:
        _do_backfill_sizes(cfg)
        return

    if backfill_durations:
        _do_backfill_durations(cfg, only_missing=only_missing,
                                source_type=backfill_source_type,
                                limit=backfill_limit, workers=backfill_workers)
        return

    click.echo(ctx.get_help())


def _do_backfill_sizes(cfg):
    from .state_manager.state_manager import StateManager

    sm = StateManager(cfg)
    jobs = sm.jobs_done_missing_file_size()
    updated = 0
    for j in jobs:
        try:
            size = os.path.getsize(j["local_path"])
        except OSError:
            continue
        sm.set_job_file_size(j["job_id"], size)
        updated += 1

    click.echo(f"완료 — {updated}/{len(jobs)}개 job file_size_bytes 갱신")


def _do_backfill_durations(cfg, only_missing: bool, source_type: str | None,
                           limit: int | None, workers: int) -> None:
    """jobs.duration_sec을 ffprobe 실측값으로 (재)채운다.

    실측(2026-08-28): RSS/yt-dlp 메타데이터 우선 방식이 라디오 소스에서
    duration_sec의 38.3%를 NULL로 남기고 일부는 실제 파일과 수 초 어긋나게
    했다 — 크롤러를 ffprobe 실측 우선으로 바꾼 뒤, 이미 완료된 다운로드도
    같은 기준으로 통일하기 위한 1회성 백필.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .state_manager.state_manager import StateManager
    from .crawler.crawler import _probe_actual_duration_sec

    sm = StateManager(cfg)
    jobs = sm.jobs_done_for_duration_backfill(
        source_type=source_type, only_missing=only_missing, limit=limit,
    )
    click.echo(f"대상 {len(jobs)}개 job — ffprobe 실측 시작(workers={workers})")

    updated = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_job = {
            pool.submit(_probe_actual_duration_sec, j["local_path"]): j
            for j in jobs
        }
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            measured = future.result()
            if measured is None:
                failed += 1
                continue
            sm.set_job_duration(job["job_id"], measured)
            updated += 1

    click.echo(f"완료 — {updated}/{len(jobs)}개 job duration_sec 갱신, "
               f"{failed}개 실측 실패(스킵, 기존 값 유지)")


def _do_db_ping(cfg):
    try:
        import pymysql
        conn = pymysql.connect(
            host=cfg.host, port=cfg.port,
            user=cfg.user, password=cfg.password,
            database=cfg.database, connect_timeout=5,
        )
        conn.close()
        click.echo(f"OK  — {cfg.host}:{cfg.port}/{cfg.database}")
    except Exception as exc:
        click.echo(f"FAIL — {exc}", err=True)
        sys.exit(1)
