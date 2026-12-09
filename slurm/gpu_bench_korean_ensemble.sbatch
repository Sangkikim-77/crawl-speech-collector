#!/bin/bash
# 한국어 3모델 ASR 앙상블(--korean-ensemble) 켠 상태로 프로덕션 파이프라인
# 전체(Sortformer+SepReformer+Demucs+PANNs+pyannote 임베딩+Whisper+Nemotron+
# Qwen3-ASR)를 실제 에피소드 1개로 끝까지 돌려 stage별 시간 + GPU 최대 메모리를
# 재는 1회성 벤치마크 job (2026-08-27).
#
# 이전에 같은 목적으로 ssh + docker compose run을 GPU 인덱스 수동 지정(CUDA_
# VISIBLE_DEVICES=3)해서 Slurm 스케줄러 밖에서 직접 실행했었는데, 이러면
# Slurm이 그 GPU를 "사용 중"으로 인식 못해서 다른 job과 충돌할 수 있음
# (사용자 지적, 2026-08-27) — 반드시 sbatch로 제출하고 GPU 인덱스는 Slurm이
# 배정하게 둔다.
#
# --nodelist=gpu-node-b 고정은 팀 규칙 — 다른 노드로 보내면 안 됨.
# worker19가 다른 사용자 rt_hsy_* job(CG 상태)으로 막히면 노드를 바꾸지 말고
# /data/shared/scancel_gpu19.sh로 정리 후 재시도.
#
# transformers==5.16.1은 아직 이미지에 안 구워져 있어(baked 버전은 4.51.3)
# 컨테이너 안에서 라이브 pip install — requirements.txt는 이미 5.16.1로
# 고정해뒀지만 이미지 리빌드는 별도.
#
# 사용법: sbatch slurm/gpu_bench_korean_ensemble.sbatch

#SBATCH --job-name=gpu-bench-korean-ensemble
#SBATCH --partition=gpu-team
#SBATCH --nodelist=gpu-node-b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/data/shared/crawled_speech/_slurm_logs/gpu_bench_ensemble_%j.log

set -euo pipefail

REPO_DIR="/data/user/workspace/gitlab/crawl-speech-collector"
PIPE="$REPO_DIR/src/crawl_speech_processor/podcast-pipeline"
OUT="/data/shared/crawled_speech/_gpu_bench_test"

echo "Slurm이 배정한 GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "벤치마크 시작: $(date)"

mkdir -p /data/shared/crawled_speech/_slurm_logs "$OUT/batch" "$OUT/dataset"

# 테스트용 실제 에피소드 심볼릭 링크(이미 있으면 재사용)
ln -sf "/data/shared/crawled_speech/raw_source/radio/손에잡히는경제_팟캐스트/ECONOMYPLUS_20260627.mp3" \
    "$OUT/batch/job0_ch0_radio_ECONOMYPLUS_20260627.mp3"

cd "$REPO_DIR"

# Slurm이 배정한 물리 GPU 인덱스의 메모리를 2초 간격으로 폴링(백그라운드)
: > "$OUT/gpu_mem.log"
( while true; do
    nvidia-smi --id="${CUDA_VISIBLE_DEVICES}" --query-gpu=memory.used --format=csv,noheader,nounits >> "$OUT/gpu_mem.log"
    sleep 2
  done ) &
POLL_PID=$!
trap 'kill $POLL_PID 2>/dev/null' EXIT

START_TS=$(date +%s)

docker compose --profile sommelier run --rm --name "gpu-bench-${SLURM_JOB_ID}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    -e DATASET_ROOT="$OUT/dataset" \
    -v "${PIPE}/main_original_ASR_MoE.py:/app/main_original_ASR_MoE.py:ro" \
    -v "${PIPE}/models/whisper_asr.py:/app/models/whisper_asr.py:ro" \
    collector-sommelier sh -c "
pip install -q 'transformers==5.16.1' 2>&1 | tail -5
cd /app && exec python3 -u main_original_ASR_MoE.py \
    --input_folder_path $OUT/batch \
    --sepreformer --demucs --vad --dia3 --no-initprompt \
    --merge_gap 2.0 --seg_th 0.11 \
    --min_cluster_size 11 --clust_th 0.5 \
    --LLM case_0 --korean --korean-ensemble
"

END_TS=$(date +%s)
kill $POLL_PID 2>/dev/null || true

echo "총 소요시간: $((END_TS - START_TS))초"
MAXMEM=$(sort -n "$OUT/gpu_mem.log" | tail -1)
echo "GPU(${CUDA_VISIBLE_DEVICES}) 관측 최대 메모리: ${MAXMEM}MiB"
echo "벤치마크 종료: $(date)"
