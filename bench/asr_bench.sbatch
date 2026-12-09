#!/bin/bash
# ASR 순차 vs 배치 벤치마크를 전용 GPU 1개에서 실행 (읽기 전용).
#
# 사용법: sbatch bench/asr_bench.sbatch
#
# 운영 sommelier 데몬(GPU당 10개)과 GPU를 공유하면 경합 때문에 배칭 이득이
# 측정되지 않으므로, Slurm으로 GPU 1개를 전용 배정받아 단독 실행한다.

#SBATCH --job-name=asr-bench
#SBATCH --partition=gpu-team
#SBATCH --nodelist=gpu-node-b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/data/user/workspace/gitlab/crawl-speech-collector/bench/results/asr_bench_%j.log

set -euo pipefail

REPO_DIR="/data/user/workspace/gitlab/crawl-speech-collector"
LIMIT="${LIMIT:-50}"

echo "Slurm 배정 GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv

mkdir -p "$REPO_DIR/bench/results"
cd "$REPO_DIR"

# 컨테이너 안 /app에 podcast-pipeline 코드와 crawl_speech_collector가 있고,
# 벤치 스크립트는 NAS 마운트(/data/shared) 경로로 접근한다.
docker compose --profile sommelier run --rm \
    --name "asr-bench-${SLURM_JOB_ID}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    collector-sommelier sh -c \
    "cd /app && exec python3 -u ${REPO_DIR}/bench/asr_batch_vs_sequential.py \
        --limit ${LIMIT} \
        --batch-sizes 1,4,8,16,32,50 \
        --out ${REPO_DIR}/bench/results/asr_bench_${SLURM_JOB_ID}.json"
