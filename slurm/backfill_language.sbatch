#!/bin/bash
# segments.language 백필 + 소믈리에 원본 JSON 백필 — Slurm job (2026-08-27).
# demucs/sepreformer 백필(backfill_music_overlap_flags.sbatch)과 별개 job으로
# 노드19의 다른 GPU에서 병렬 실행(사용자 지시) — --nodelist는 팀 규칙대로
# gpu-node-b 고정, GPU 인덱스는 Slurm이 자동 배정(이미 GPU0을 다른 job이
# 쓰고 있으니 자동으로 빈 GPU로 감 — Slurm은 특정 인덱스 지정 옵션이 없음).
#
# 사용법: sbatch slurm/backfill_language.sbatch
#
# backfill_language.py, models/whisper_asr.py(신규 detect_language_batch
# 포함) 둘 다 sommelier 이미지 빌드 시점 이후 추가/수정된 파일이라 바인드
# 마운트로 덮어써서 최신 코드를 쓴다.
#
# --nodelist=gpu-node-b 고정은 팀 규칙(2026-08-27) — 다른 노드로 스케줄링
# 되게 두면 안 됨. worker19가 다른 사용자(team)의 rt_hsy_* job으로 막히면
# 노드를 바꾸지 말고 /data/shared/scancel_gpu19.sh로 정리 후 재시도할 것.

#SBATCH --job-name=backfill-language
#SBATCH --partition=gpu-team
#SBATCH --nodelist=gpu-node-b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/data/shared/crawled_speech/_slurm_logs/backfill_language_%j.log

set -euo pipefail

# 샤딩(2026-08-27, NFS I/O 병목 완화 시도로 GPU 2개 병렬) — 제출 시
# `sbatch --export=SHARD=0,NUM_SHARDS=2 slurm/backfill_language.sbatch` 처럼
# 지정. 기본은 샤딩 없음(단일 워커).
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"

REPO_DIR="/data/user/workspace/gitlab/crawl-speech-collector"
PIPELINE_DIR="$REPO_DIR/src/crawl_speech_processor/podcast-pipeline"

echo "Slurm이 배정한 GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "언어 백필 시작: $(date) (shard ${SHARD}/${NUM_SHARDS})"

mkdir -p /data/shared/crawled_speech/_slurm_logs /data/shared/crawled_speech/_backfill_progress

cd "$REPO_DIR"

docker compose --profile sommelier run --rm --name "backfill-lang-${SLURM_JOB_ID}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    -e LANG_BACKFILL_SHARD="${SHARD}" \
    -e LANG_BACKFILL_NUM_SHARDS="${NUM_SHARDS}" \
    -v "${PIPELINE_DIR}/backfill_language.py:/app/backfill_language.py:ro" \
    -v "${PIPELINE_DIR}/models/whisper_asr.py:/app/models/whisper_asr.py:ro" \
    collector-sommelier sh -c \
    "cd /app && exec python3 -u backfill_language.py"

echo "언어 백필 종료: $(date)"
