"""
DB에서 다운로드 완료 잡을 가져와 Sommelier(main_original_ASR_MoE.py)에 태우고
결과를 우리 manifest 포맷(crawl_speech_collector.models.ProcessedUtterance +
ManifestWriter)으로 저장한다. gpu-node-b에서 collector-sommelier
컨테이너 안에서 실행.

processor/ 파이프라인(diarization_engine.py 등)을 대체 — SNR/감정/지시문
등 Sommelier가 안 주는 필드는 채우지 않고 null/placeholder로 둔다. 실제 사용
여부는 이 결과물을 보고 나중에 결정.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crawl_speech_collector.config import load_config
from crawl_speech_collector.state_manager.state_manager import StateManager
from crawl_speech_collector.processor.manifest_writer import ManifestWriter
from crawl_speech_collector.models import ProcessedUtterance

# 기본은 실서비스 경로. --test 플래그를 주면 두 경로 모두 _sommelier_test/
# 하위로 옮겨서(main()에서 재설정) 검증 중인 결과가 실제 dataset/에 안
# 섞이게 한다(2026-08-22, "테스트는 다른 곳에 저장" 지시). manifest.jsonl은
# 이제 전역 파일이 아니라 job 폴더별로 쓰므로(2026-08-28) 별도 상수 불필요 —
# DATASET_ROOT가 test 모드일 때 이미 격리되므로 manifest도 자동으로 같이 격리됨.
BATCH_ROOT = "/data/shared/crawled_speech/_sommelier_batch"
DATASET_ROOT = "/data/shared/crawled_speech/dataset"
RAW_SOURCE_ROOT = "/data/shared/crawled_speech/raw_source"

# MinIO 아카이브 연동(2026-10-06) — NAS 용량 문제로 raw_source/dataset을
# MinIO로 옮기고 로컬엔 상시 보관하지 않기로 함. 그래서 여기서는 처리 시점에
# 필요한 raw_source만 그때그때 MinIO에서 받아오고(_stage_batch), 처리가 끝난
# dataset 출력은 올린 뒤 로컬에서 지운다(_process_one_job) — NAS가 계속
# 쌓이는 문제의 근본 해결.
#
# on/off는 config.yaml의 minio.enabled로 명시적으로 제어한다(2026-10-08,
# cli.py 크롤러 쪽과 동일 패턴) — 파일 존재 여부만으로 암묵적으로 켜지지
# 않게 함. main()이 cfg.minio 값으로 아래 전역을 채운다. 기본값
# (enabled=False)이면 rclone이 실제로 있어도 건너뛰고 기존 동작(로컬
# 파일을 그대로 씀)을 유지한다.
_MINIO_ENABLED = False
RCLONE_BIN = "/data/user/workspace/gitlab/crawl-speech-collector/.tmp_migration/rclone"
RCLONE_CONFIG = "/data/user/.config/rclone/rclone.conf"
MINIO_REMOTE = "miniocs:crawled-speech"


def _configure_minio_archive(cfg) -> None:
    global _MINIO_ENABLED, RCLONE_BIN, RCLONE_CONFIG, MINIO_REMOTE
    _MINIO_ENABLED = bool(cfg.minio.enabled)
    RCLONE_BIN = cfg.minio.rclone_bin
    RCLONE_CONFIG = cfg.minio.rclone_config
    MINIO_REMOTE = cfg.minio.remote


def _minio_archive_available() -> bool:
    return _MINIO_ENABLED and os.path.isfile(RCLONE_BIN) and os.path.isfile(RCLONE_CONFIG)


def _rclone(args: list[str], timeout: int = 1800) -> bool:
    try:
        r = subprocess.run(
            [RCLONE_BIN, "--config", RCLONE_CONFIG] + args,
            capture_output=True, text=True, timeout=timeout,
        )
        if r.returncode != 0:
            _log(f"  rclone 실패({args[0]} {args[1] if len(args) > 1 else ''}): "
                 f"{r.stderr.strip()[:300]}")
            return False
        return True
    except Exception as exc:
        _log(f"  rclone 예외({args[0] if args else ''}): {exc}")
        return False

# 오늘 하루 실측 검증한 옵션 그대로 고정.
SOMMELIER_ARGS = [
    "--sepreformer", "--demucs", "--vad", "--dia3", "--no-initprompt",
    "--merge_gap", "2.0", "--seg_th", "0.11",
    "--min_cluster_size", "11", "--clust_th", "0.5",
    "--LLM", "case_0", "--korean",
    # 한국어 3모델 앙상블(Whisper+Nemotron+Qwen3-ASR) 운영 반영(2026-08-27) —
    # 언어게이트가 ko가 아니면 스킵하므로 비한국어 구간엔 추가 비용 없음.
    "--korean-ensemble",
]

# 그레이스풀 셧다운(2026-08-25) — 실측: Slurm scancel로 80개 배치가 GPU
# 처리 중간에 강제로 끊겨 jobs가 stage='process'/status='running'으로
# 영구히 갇히고(claim_unprocessed_downloads()는 이 stage 행이 하나라도
# 있으면 재시도 대상에서 영영 제외), dataset/ 아래 절반만 쓰인 FLAC이
# 고아로 남았다. 신호 핸들러는 배치 처리 도중(subprocess.run 블로킹 중)에도
# 등록만 해두면 즉시 실행되지 않고 "현재 배치가 끝난 뒤" 루프 체크 지점에서
# 확인되므로, 진행 중인 GPU 작업을 중간에 끊지는 않는다.
_shutdown = threading.Event()


def _handle_shutdown_signal(signum, frame) -> None:
    _log(f"종료 신호 수신(signal={signum}) — 현재 배치 완료 후 종료합니다...")
    _shutdown.set()


def _stage_batch(jobs: list[dict], batch_dir: Path, sm: StateManager) -> tuple[dict[str, dict], list[Path]]:
    """jobs의 local_path를 batch_dir에 심볼릭 링크. stem(확장자 없는 파일명) → job dict 매핑과,
    이번 배치를 위해 MinIO에서 새로 받아온 raw_source 경로 목록(처리 후 정리용)을 반환.

    claim_unprocessed_downloads()가 이미 status='running'으로 확정해둔
    잡들이라, local_path가 없어 못 스테이징하는 경우 조용히 건너뛰면 안 되고
    반드시 'failed'로 마킹해야 함 — 안 그러면 'running'에 영구히 갇힘.
    """
    batch_dir.mkdir(parents=True, exist_ok=True)
    stem_to_job: dict[str, dict] = {}
    fetched_paths: list[Path] = []
    for job in jobs:
        src = Path(job["local_path"]) if job["local_path"] else None
        if src and _minio_archive_available():
            # MinIO가 켜져 있으면 로컬에 파일이 남아있어도(옛 흔적, 경쟁
            # 상태 등) 무시하고 항상 MinIO를 단일 소스로 삼아 새로 받는다
            # (2026-10-08, 사용자 지시 — "로컬에 있으면 쓰고 없으면 받는"
            # 조건부 동작은 실제로 어떤 사본을 처리했는지 알 수 없게 만들어
            # 위험하다는 판단). 받기 실패하면 혹시 모를 로컬 잔여 파일을
            # 조용히 대신 쓰지 않고 바로 'failed' 처리 — 다음 폴링에서
            # 다시 시도된다.
            ok = False
            try:
                rel = src.relative_to(RAW_SOURCE_ROOT)
            except ValueError:
                rel = None
            if rel is not None:
                src.parent.mkdir(parents=True, exist_ok=True)
                ok = _rclone(["copyto", f"{MINIO_REMOTE}/raw_source/{rel.as_posix()}", str(src)])
            if ok:
                fetched_paths.append(src)
                _log(f"  MinIO에서 raw_source 받아옴: {rel}")
            else:
                sm.upsert_job(job["episode_url"], "process", "failed",
                              error=f"MinIO에서 raw_source 받기 실패: {rel if rel is not None else job.get('local_path')}")
                continue
        elif not src or not src.exists():
            sm.upsert_job(job["episode_url"], "process", "failed",
                          error=f"local_path 없음/파일 없음: {job.get('local_path')}")
            continue
        # job_id/channel_id/source_type을 파일명에 인코딩(2026-08-23,
        # 2026-08-28 형식 단순화) — main_original_ASR_MoE.py가 이 stem을
        # 파싱해서 최종 dataset/ 경로에 FLAC을 직접 쓴다(중간 MP3+재변환
        # 단계 제거, export_segments_with_enhanced_audio() 참고). 원본
        # 파일명(src.stem)은 stem 충돌 방지용으로 붙였었는데 job_id 자체가
        # 이미 유일하므로 불필요 — 빼서 "{source_type}_{channel_id}_{job_id}"
        # 로 단순화(최종 JSON/manifest 파일명도 이 stem 기반으로 정해짐).
        channel_id = job.get("channel_id") or 0
        source_type = job.get("source_type") or "podcast"
        stem = f"{source_type}_{channel_id}_{job['job_id']}"
        dst = batch_dir / f"{stem}{src.suffix}"
        dst.symlink_to(src)
        stem_to_job[stem] = job
    return stem_to_job, fetched_paths


# 무출력(정지) 판정 기준(2026-09-02) — 2026-09-02 사고(torch.compile fork+CUDA
# 데드락으로 16시간+ 방치)를 계기로 도입. main_original_ASR_MoE.py는 세그먼트
# 단위로 계속 로그를 찍고(Demucs도 이제 출력을 그대로 흘려보내므로 진행 중엔
# 절대 이 시간만큼 조용할 일이 없다 — separate_full_vocals_demucs() 참고),
# 그래서 "이만큼 무출력이면 죽은 것"으로 간주해도 정상 케이스를 오탐할 위험이
# 낮다.
# 전부 env var로 오버라이드 가능 — 운영 튜닝 및 테스트용(짧은 값으로 워치독
# 동작 자체를 빠르게 검증할 때 코드 수정 없이 가능하게 함, 2026-09-02).
STALL_TIMEOUT_SEC = float(os.environ.get("SOMMELIER_STALL_TIMEOUT_SEC", 1800))

# 하드 상한(정지 감지로도 못 잡는 예외 케이스 대비, 최후의 안전망) — 로그는
# 계속 찍히는데 뭔가 끝없이 도는 경우. 오디오 길이에 비례해서 넉넉하게 잡는다
# (2026-09-02 실측: DB의 46%가 30분 넘는 에피소드, 최대 16시간짜리도 있어서
# 고정값은 정상 케이스를 죽일 위험이 큼 — RTF 실측치도 "우리가 잰 최선의
# 조건"일 뿐 최악을 대표하지 않는다는 점 반영해 10배로 넉넉히).
HARD_TIMEOUT_FLOOR_SEC = float(os.environ.get("SOMMELIER_HARD_TIMEOUT_FLOOR_SEC", 3600))
HARD_TIMEOUT_MULTIPLIER = float(os.environ.get("SOMMELIER_HARD_TIMEOUT_MULTIPLIER", 10))


class _SommelierHang(Exception):
    """무출력(stall) 또는 하드 상한 초과로 서브프로세스를 강제 종료했을 때."""


def _run_sommelier(batch_dir: Path, hard_timeout_sec: float,
                    sm: StateManager, job_ids: list[int]) -> None:
    """main_original_ASR_MoE.py를 서브프로세스로 실행하되, 출력이 STALL_TIMEOUT_SEC
    동안 전혀 없거나 전체 소요시간이 hard_timeout_sec을 넘으면 프로세스 그룹
    전체(자식+그 자식이 fork한 손자까지)를 강제 종료한다.

    새 세션(start_new_session=True)으로 띄워서, 타임아웃 시
    os.killpg()로 그룹 전체를 죽인다 — 자식만 죽이면 fork로 뜬 손자
    프로세스(예: torch._inductor compile_worker)가 고아로 남을 수 있음
    (2026-09-02 사고 원인, docker top으로 실측 확인됨).

    출력 활동이 있을 때마다 sm.update_heartbeat()로 workers 테이블을 갱신 —
    모니터링 페이지가 이 값을 읽어 데몬별 정지 여부를 표시할 수 있게 함
    (실제 로그 활동 기반이라 "프로세스는 살아있는데 멈춤" 케이스도 정확히
    반영됨 — 기존 start_heartbeat()의 맹목적 60초 타이머와 달리 진짜 진행
    여부를 반영).
    """
    cmd = [sys.executable, "main_original_ASR_MoE.py",
           "--input_folder_path", str(batch_dir)] + SOMMELIER_ARGS
    # DATASET_ROOT를 환경변수로 전달 — main_original_ASR_MoE.py의
    # export_segments_with_enhanced_audio()가 이걸 보고 직접 FLAC을 쓸지
    # (파이프라인 경유) 예전처럼 MP3로 폴백할지(단독 실행) 판단한다.
    env = dict(os.environ)
    env["DATASET_ROOT"] = DATASET_ROOT

    proc = subprocess.Popen(
        cmd, cwd=os.path.dirname(os.path.abspath(__file__)), env=env,
        start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )

    state = {"last_activity": time.monotonic(), "last_heartbeat_write": 0.0}
    lock = threading.Lock()

    def _pump_output():
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            now = time.monotonic()
            with lock:
                state["last_activity"] = now
                # heartbeat DB 갱신은 최대 10초에 한 번으로 스로틀 — 출력이
                # 잦아도 DB에 매 줄마다 쓰지 않도록.
                do_write = now - state["last_heartbeat_write"] >= 10
                if do_write:
                    state["last_heartbeat_write"] = now
            if do_write:
                for jid in job_ids:
                    try:
                        sm.update_heartbeat(jid, "process")
                    except Exception as exc:
                        _log(f"  heartbeat 갱신 실패(무시): {exc}")

    pump = threading.Thread(target=_pump_output, daemon=True)
    pump.start()

    start = time.monotonic()
    try:
        while True:
            if proc.poll() is not None:
                break
            time.sleep(5)
            with lock:
                idle_sec = time.monotonic() - state["last_activity"]
            elapsed = time.monotonic() - start
            if idle_sec > STALL_TIMEOUT_SEC:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                pump.join(timeout=5)
                raise _SommelierHang(
                    f"{STALL_TIMEOUT_SEC}초간 출력 없음(정지 감지) — 프로세스 그룹 강제 종료"
                )
            if elapsed > hard_timeout_sec:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                pump.join(timeout=5)
                raise _SommelierHang(
                    f"하드 타임아웃({hard_timeout_sec:.0f}초) 초과 — 프로세스 그룹 강제 종료"
                )
    finally:
        pump.join(timeout=5)

    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _process_one_job(job: dict, batch_dir: Path, sm: StateManager) -> None:
    source_type = job["source_type"]
    channel_id = job.get("channel_id") or 0
    job_id = job["job_id"]

    # main_original_ASR_MoE.py가 이제 save_path 자체를 dataset/{source_type}/
    # {channel_id}/{job_id}/로 잡아서 FLAC과 JSON을 둘 다 처음부터 거기 직접
    # 쓴다(2026-08-23, main_process()의 save_path 결정 로직 참고) — 그래서
    # 더 이상 batch_dir 아래 임시 _final/... 경로를 보지 않고, 복사 단계도
    # 필요 없다(예전엔 batch_dir에서 읽어 dataset/로 복사했었음).
    out_dir = Path(DATASET_ROOT) / source_type / str(channel_id) / str(job_id)
    # 2026-08-28: main_original_ASR_MoE.py가 최종 JSON 파일명을 스테이징
    # stem("{source_type}_{channel_id}_{job_id}")이 아니라 FLAC 규칙과 맞춘
    # "{channel_id}_{job_id}.json"으로 재구성해서 쓰므로, 여기서도 그 규칙
    # 그대로 기대 경로를 만든다(stem을 그대로 쓰면 안 맞음).
    json_path = out_dir / f"{channel_id}_{job_id}.json"
    if not json_path.exists():
        sm.upsert_job(job["episode_url"], "process", "failed",
                      error=f"Sommelier 결과 없음: {json_path}")
        return

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # 실제 오디오 길이(ffprobe 대조 검증됨, duration_sec보다 신뢰도 높음) —
    # jobs.audio_duration_sec에 캐싱해서 모니터링이 매번 JSON을 다시 안 읽게 함(2026-08-28).
    audio_duration_sec = data.get("metadata", {}).get("audio_duration_seconds")

    writer = ManifestWriter()
    written = 0
    for idx, seg in enumerate(data.get("segments", [])):
        speaker_label = seg.get("speaker", "UNKNOWN")
        # speaker_id: Sommelier의 SPEAKER_NN은 에피소드 내부 스코프 라벨이라
        # 채널 단위로만 유일함(전역 화자 dedup 없음, 2026-08-22 결정) — 나중에
        # 화자 dedup을 붙이면 이 값을 교체하면 됨. 파일명엔 안 넣음(channel_id
        # 중복 방지, 2026-08-23) — manifest.jsonl/segments 테이블 메타데이터로만 남김.
        speaker_id = f"ch{channel_id}_{speaker_label}"

        out_flac = out_dir / f"{channel_id}_{job_id}_{idx:06d}.flac"
        if not out_flac.exists():
            continue

        # demucs/sepreformer: 소믈리에가 세그먼트별로 기록해둔 처리 이력
        # (2026-08-27) — 모니터링에서 "음악제거/overlap분리된 세그먼트만
        # 따로 듣기", "이 둘 빼고 수율 계산"에 씀. is_separated는 항상
        # True로 나오는 버그가 있는 필드라(enhanced_audio 키 존재 여부만
        # 볼 뿐 실제 patch 여부를 안 봄, 확인됨) 여기선 안 쓴다 — 실제로
        # 오디오가 patch됐는지는 sepreformer 필드만 정확함.
        demucs_removed = bool(seg.get("demucs", False))
        sepreformer_applied = bool(seg.get("sepreformer", False))
        # language(2026-08-27): asr()의 언어 게이트를 거쳐 이 JSON에 남은
        # 세그먼트는 이미 "ko"만 통과한 것들 — 그대로 옮겨온다(게이트가 없던
        # 과거 데이터는 backfill_language.py가 별도로 채움).
        language = seg.get("language")
        # 한국어 3모델 앙상블(2026-08-27) 개별 모델 원문 — 앙상블 미적용
        # 세그먼트(비한국어 스킵, 앙상블 이전 처리분)는 이 키들 자체가
        # JSON에 없으므로 seg.get()이 자연스럽게 None을 준다.
        # `or None`(2026-08-27 긴급 수정) — _run_nemotron()/_run_qwen3_asr()가
        # 내부에서 실패하면 예외를 삼키고 빈 문자열("")을 반환하는데(정상 동작),
        # 그 값이 그대로 여기까지 흘러오면 ManifestWriter.write()의 "빈 문자열
        # 금지" 검증에 걸려 ValueError가 나서 세그먼트 하나 때문에 에피소드
        # 전체(다른 수백 개 정상 세그먼트 포함)가 실패 처리됐다(실측 확인,
        # 배포 중 12건 실패 중 4건이 이 버그). 빈 문자열은 None으로 정규화.
        text_whisper = seg.get("text_whisper") or None
        text_nemotron = seg.get("text_nemotron") or None
        text_qwen3_asr = seg.get("text_qwen3_asr") or None

        utterance = ProcessedUtterance(
            audio_path=str(out_flac),
            snr_before=0.0,   # Sommelier는 SNR 측정 안 함 — 미측정 placeholder
            snr_after=None,
            start_time=float(seg["start"]),
            end_time=float(seg["end"]),
            speaker_id=speaker_id,
            source_type=source_type,
            source_url=job["episode_url"],
            license_status=job.get("license_status", "unknown"),
            transcript=seg.get("text"),
            verbatim_flag=False,
            demucs_removed=demucs_removed,
            sepreformer_applied=sepreformer_applied,
            language=language,
            text_whisper=text_whisper,
            text_nemotron=text_nemotron,
            text_qwen3_asr=text_qwen3_asr,
        )
        # 2026-08-28: 전역 manifest.jsonl(144만+ 줄, 데몬 30개가 파일 하나에
        # flock 경합) 대신 job 폴더별로 manifest.jsonl을 따로 씀 — 경합 자체가
        # 없어지고, job 폴더 삭제(재클레임 처리)만으로 stale 항목도 같이
        # 정리됨(기존엔 전체 파일 재작성 필요, 2026-08-27 사고 참고). 학습 시
        # 필요하면 `cat dataset/**/manifest.jsonl`로 합치면 됨.
        writer.write(utterance, str(out_dir))

        # segments 테이블 병행 기록(2026-08-23) — manifest.jsonl(RFP 정본)은
        # 그대로 두고, channel_id/job_id로 빠르게 조회하기 위한 DB 인덱스를
        # 추가로 남긴다. 실패해도 manifest.jsonl 기록엔 영향 없게 무시.
        try:
            sm.insert_segment(
                job_id=job_id, channel_id=channel_id, seg_index=idx,
                speaker_id=speaker_id, source_type=source_type,
                audio_path=str(out_flac), transcript=seg.get("text"),
                start_time=float(seg["start"]), end_time=float(seg["end"]),
                source_url=job["episode_url"],
                file_size_bytes=out_flac.stat().st_size if out_flac.exists() else None,
                license_status=job.get("license_status", "unknown"),
                verbatim_flag=False,
                demucs_removed=demucs_removed,
                sepreformer_applied=sepreformer_applied,
                language=language,
                text_whisper=text_whisper,
                text_nemotron=text_nemotron,
                text_qwen3_asr=text_qwen3_asr,
            )
        except Exception as exc:
            _log(f"  segments 테이블 기록 실패(무시, manifest.jsonl은 정상): {exc}")

        written += 1

    # written==0이면 json은 있었지만 Sommelier가 쓴 FLAC 파일을 하나도 못
    # 찾은 것(경로 불일치 등) — 이 경우도 "done"으로 찍으면 manifest에 한
    # 줄도 없는데 DB만 완료로 남는 유령 상태가 된다(실측 2026-08-23: 과거
    # 테스트 manifest/dataset을 통째로 지운 뒤 이 무조건 done 처리 때문에
    # DB엔 완료로 남았지만 실제 산출물은 하나도 없는 job이 다수 발견됨).
    if written == 0:
        sm.upsert_job(job["episode_url"], "process", "failed",
                      error=f"세그먼트 0개 기록됨(json은 존재): {json_path}")
        return

    # MinIO 아카이브(2026-10-06): out_dir(FLAC+manifest.jsonl+json) 안에
    # 세그먼트당 FLAC 하나씩이라 에피소드 하나가 수백 개 파일 — job마다
    # 개별 파일로 올리면 2500만 개 단위 오브젝트가 쌓여 S3 API 호출
    # 오버헤드가 용량보다 더 큰 병목이 된다(실측: raw_source 32TB/62만 개는
    # 1일 10시간, dataset은 파일 수가 40배인데 건당 용량은 훨씬 작음).
    # job 폴더 전체를 tar 하나로 묶어 오브젝트 1개로 올린다 — 나중에
    # 다시 쓰려면 같은 상대경로의 .tar를 받아서 풀면 됨. 업로드 실패 시엔
    # 로컬 파일을 지우지 않고 'failed'로 마킹 — 데이터 손실 없이 다음
    # 폴링에서 재시도되게 함.
    if _minio_archive_available():
        rel_out = out_dir.relative_to(DATASET_ROOT)
        tar_path = out_dir.parent / f"{out_dir.name}.tar"
        try:
            with tarfile.open(tar_path, "w") as tf:
                tf.add(out_dir, arcname=out_dir.name)
            uploaded = _rclone(["copyto", str(tar_path),
                                 f"{MINIO_REMOTE}/dataset/{rel_out.as_posix()}.tar"])
        finally:
            tar_path.unlink(missing_ok=True)
        if uploaded:
            shutil.rmtree(out_dir, ignore_errors=True)
            _log(f"  dataset 출력 tar로 MinIO 업로드 후 로컬 삭제: {rel_out}.tar")
        else:
            sm.upsert_job(job["episode_url"], "process", "failed",
                          error=f"dataset MinIO 업로드 실패: {out_dir}")
            return

    sm.upsert_job(job["episode_url"], "process", "done",
                  audio_duration_sec=audio_duration_sec)
    # claim_unprocessed_downloads()의 초기 수율 샘플링 우선순위 판단용
    # 캐시 컬럼(2026-08-27) — 여기서만 증가시킨다(성공적으로 세그먼트가
    # 기록된 경우만 "수율 신호를 얻었다"고 봄).
    sm.increment_channel_processed_count(channel_id)


def _ts() -> str:
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=9))).strftime("%H:%M:%S")


def _log(msg: str) -> None:
    # GPU 1장당 데몬 여러 개(2026-08-27, 한국어 앙상블 도입 후 6개/GPU)를
    # 띄우면 같은 Slurm job 로그 파일에 여러 데몬 출력이 섞인다 — DAEMON_IDX
    # (slurm/sommelier_daemon.sbatch가 주입)로 어느 데몬인지 구분 가능하게 함.
    tag = f"gpu{os.environ.get('CUDA_VISIBLE_DEVICES', '?')}-{os.environ.get('DAEMON_IDX', '0')}"
    print(f"{_ts()} [SOMMELIER:{tag}] {msg}", flush=True)


def _cleanup_batch(batch_dir: Path, fetched_paths: list[Path]) -> None:
    """batch_dir(심볼릭 링크들)과, MinIO에서 이번 배치용으로 받아온 raw_source
    실제 파일들을 같이 정리 — 안 지우면 로컬에 raw_source가 다시 쌓인다."""
    shutil.rmtree(batch_dir, ignore_errors=True)
    for p in fetched_paths:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


def run_once(sm: StateManager, batch_size: int, platforms: list[str] | None, server_id: str) -> int:
    # claim_unprocessed_downloads: GPU 8슬롯 × 슬롯당 10데몬(총 80개, 2026-08-27
    # 정정)이 동시에 폴링해도 같은 job을 중복으로 집어가지 않도록 원자적으로
    # 선점(2026-08-22). 반환된
    # job은 이미 jobs(stage='process', status='running')로 확정된 상태.
    # platform(실제 호스팅 플랫폼)으로 필터한다 — source_type='radio'
    # 채널도 대부분 실제론 youtube.com URL이라 source_type만으론 "진짜
    # 방송사 RSS radio"를 골라낼 수 없다(2026-08-23).
    #
    # platforms 우선순위 목록(2026-09-02 추가) — "라디오 먼저, 없으면
    # 팟캐스트, 그다음도 없으면 유튜브" 같은 폴백 순서를 지원한다. 폴링
    # 한 번마다 리스트 순서대로 claim을 시도하다 처음으로 job을 얻은
    # 플랫폼에서 멈춘다(그 플랫폼에 남은 게 없어지면 다음 폴링부터
    # 자연히 다음 플랫폼으로 넘어감 — 상태를 따로 기억할 필요 없음).
    # None/빈 리스트면 기존과 동일하게 필터 없이 한 번만 시도.
    if not platforms:
        jobs = sm.claim_unprocessed_downloads(limit=batch_size, platform=None,
                                               server_id=server_id)
    else:
        jobs = []
        for platform in platforms:
            jobs = sm.claim_unprocessed_downloads(limit=batch_size, platform=platform,
                                                   server_id=server_id)
            if jobs:
                break
    if not jobs:
        return 0

    # batch_{초단위 타임스탬프}는 워커 40개 이상이 동시에 폴링하면 같은 초에
    # 두 워커가 서로 다른 job인데 같은 폴더 이름을 만들 수 있어(실측
    # 2026-08-28 — 서로 다른 채널의 오디오가 한 배치 폴더에 섞여 들어감,
    # SIGABRT 크래시 22건 중 상당수가 이 충돌과 겹쳐 발생) job_id는 DB
    # AUTO_INCREMENT라 항상 유일 — 그걸로 이름을 지어 충돌 자체를 없앤다.
    batch_dir = Path(BATCH_ROOT) / ("batch_" + "-".join(str(j["job_id"]) for j in jobs))
    stem_to_job, fetched_paths = _stage_batch(jobs, batch_dir, sm)
    if not stem_to_job:
        _cleanup_batch(batch_dir, fetched_paths)
        return 0

    _log(f"배치 시작 — {len(stem_to_job)}개 잡, {batch_dir}")
    t0 = time.monotonic()
    # 하드 타임아웃: 배치 안 job들의 원본 오디오 길이 합(duration_sec)에 비례
    # (2026-09-02, 위 _run_sommelier 주석 참고). duration_sec이 없는 잡(과거
    # 데이터 등)은 0으로 취급.
    total_duration = sum(float(job.get("duration_sec") or 0) for job in stem_to_job.values())
    hard_timeout = max(HARD_TIMEOUT_FLOOR_SEC, total_duration * HARD_TIMEOUT_MULTIPLIER)
    job_ids = [job["job_id"] for job in stem_to_job.values()]
    try:
        _run_sommelier(batch_dir, hard_timeout, sm, job_ids)
    except _SommelierHang as exc:
        for job in stem_to_job.values():
            sm.upsert_job(job["episode_url"], "process", "failed",
                          error=f"Sommelier 행(hang) 감지: {exc}")
        _cleanup_batch(batch_dir, fetched_paths)
        _log(f"배치 실패 — {exc} ({time.monotonic()-t0:.1f}초)")
        return len(stem_to_job)
    except subprocess.CalledProcessError as exc:
        for job in stem_to_job.values():
            sm.upsert_job(job["episode_url"], "process", "failed",
                          error=f"Sommelier 실행 실패: {exc}")
        _cleanup_batch(batch_dir, fetched_paths)
        _log(f"배치 실패 — Sommelier 실행 오류 ({time.monotonic()-t0:.1f}초)")
        return len(stem_to_job)
    sommelier_sec = time.monotonic() - t0

    done, failed = 0, 0
    t1 = time.monotonic()
    for stem, job in stem_to_job.items():
        job_t0 = time.monotonic()
        try:
            _process_one_job(job, batch_dir, sm)
            done += 1
            _log(f"  완료 {job['episode_url']} ({time.monotonic()-job_t0:.1f}초)")
        except Exception as exc:
            failed += 1
            sm.upsert_job(job["episode_url"], "process", "failed", error=str(exc))
            _log(f"  실패 {job['episode_url']}: {exc} ({time.monotonic()-job_t0:.1f}초)")
    postprocess_sec = time.monotonic() - t1

    _cleanup_batch(batch_dir, fetched_paths)
    total_sec = time.monotonic() - t0
    _log(f"배치 종료 — 완료 {done}/{len(stem_to_job)}, 실패 {failed} "
         f"(Sommelier {sommelier_sec:.1f}초 + 후처리 {postprocess_sec:.1f}초 = 총 {total_sec:.1f}초)")
    return len(stem_to_job)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--poll-interval", type=int, default=60)
    parser.add_argument("--once", action="store_true", help="한 배치만 처리하고 종료(테스트용)")
    parser.add_argument("--platform", type=str, default=None,
                         help="실제 호스팅 플랫폼(channels.platform) 기준 필터 — "
                              "source_type이 아님에 주의: source_type='radio'인 채널도 "
                              "대부분 실제로는 youtube.com URL이라, '진짜 방송사 RSS radio만' "
                              "돌리려면 이 플래그를 써야 함(2026-08-23). "
                              "쉼표로 여러 개를 우선순위 순서로 나열 가능(2026-09-02) — "
                              "예: --platform radio,podcast,youtube 이면 라디오에 남은 job이 "
                              "있는 동안은 라디오만, 바닥나면 팟캐스트로, 그것도 바닥나면 "
                              "유튜브로 자연히 넘어간다.")
    parser.add_argument("--test", action="store_true",
                         help="배치 스테이징/dataset/manifest를 _sommelier_test/ 하위 격리 경로로 보냄")
    args = parser.parse_args()

    _valid_platforms = {"podcast", "radio", "youtube"}
    platforms: list[str] | None = None
    if args.platform:
        platforms = [p.strip() for p in args.platform.split(",") if p.strip()]
        invalid = [p for p in platforms if p not in _valid_platforms]
        if invalid:
            parser.error(f"--platform 값이 잘못됨: {invalid} (허용: {sorted(_valid_platforms)})")

    if args.test:
        global BATCH_ROOT, DATASET_ROOT
        test_root = "/data/shared/crawled_speech/_sommelier_test/eval_output"
        BATCH_ROOT = f"{test_root}/_batch"
        DATASET_ROOT = f"{test_root}/dataset"

    # GPU+데몬 단위로 구분되는 server_id — GPU 1장당 데몬 여러 개(2026-08-27,
    # 한국어 앙상블 도입 후 6개/GPU)가 동시에 도니, GPU 인덱스만으로는 같은
    # GPU 위 데몬들을 구분 못 함(전부 동일 server_id가 되어 jobs.server/
    # workers.server로 "어느 데몬이 이 job을 잡았는지" 추적이 불가능해짐 —
    # 2026-08-27 발견). DAEMON_IDX(slurm/sommelier_daemon.sbatch가 컨테이너별로
    # 주입하는 1..NUM_DAEMONS 인덱스)를 붙여 GPU+데몬 조합으로 유일하게 만든다.
    #
    # 노드 태그(2026-09-30 추가): node_id가 없으면 node-a/node-b처럼 물리
    # 노드가 다른 두 데몬이 같은 GPU 인덱스를 쓸 때 server_id가 완전히
    # 충돌한다(소믈리에가 node-a을 상시 기본, node-b를 요청 시로 나눠 쓰게
    # 되면서 두 노드가 동시에 뜨는 상황이 실제로 생김) — heartbeat/claim
    # 기록이 서로 다른 물리 컨테이너를 구분 못 하고 같은 DB row를 덮어쓰게
    # 됨. slurm/sommelier_daemon.sbatch가 Slurm이 채워주는 SLURM_NODENAME을
    # 그대로 넘겨주므로, 여기서 끝자리 숫자만 뽑아 짧은 태그(w18/w19)로 만들어
    # gpu 앞에 끼워 넣는다. node_id를 못 구하면(Slurm 밖에서 단독 실행 등)
    # "wX"로 표시해 최소한 충돌 대신 눈에 띄게 한다.
    node_id = os.environ.get("NODE_NAME", "")
    node_match = re.search(r"(\d+)\s*$", node_id)
    node_tag = f"w{node_match.group(1)}" if node_match else "wX"
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    daemon_idx = os.environ.get("DAEMON_IDX", "0")
    server_id = f"h100-sommelier-{node_tag}-gpu{gpu}-{daemon_idx}"

    cfg = load_config()
    _configure_minio_archive(cfg)
    sm = StateManager(cfg, server_id=server_id)

    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    signal.signal(signal.SIGINT, _handle_shutdown_signal)

    _log(f"데몬 시작 ({server_id}, batch_size={args.batch_size}, poll_interval={args.poll_interval}초, "
         f"platform={','.join(platforms) if platforms else '전체'}, test={args.test})")

    while True:
        n = run_once(sm, args.batch_size, platforms, server_id)
        if args.once:
            break
        if _shutdown.is_set():
            _log("종료 신호 확인 — 데몬 종료")
            break
        if n == 0 and _shutdown.wait(timeout=args.poll_interval):
            _log("종료 신호 확인 — 데몬 종료")
            break


if __name__ == "__main__":
    main()
