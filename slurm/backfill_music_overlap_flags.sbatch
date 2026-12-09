#!/bin/bash
# segments.demucs_removed / sepreformer_applied 백필 — Slurm job으로 제출
# (2026-08-27). 일회성 배치라 sommelier_daemon.sbatch처럼 여러 개 띄우거나
# graceful shutdown을 신경 쓸 필요 없음 — GPU 1장, 컨테이너 1개, 끝나면 종료.
# 다른 GPU는 다른 작업(소믈리에 데몬 등)이 쓰고 있어 1장만 요청한다(사용자 지시).
#
# 사용법: sbatch slurm/backfill_music_overlap_flags.sbatch
#
# backfill_music_overlap_flags.py가 아직 sommelier 이미지 빌드 시점(2일 전)에
# 없었던 새 파일이라, 이미지 재빌드 없이 바인드 마운트로 덮어써서 최신 스크립트를
# 쓴다(파일럿 검증 때와 동일한 방식).
#
# --nodelist=gpu-node-b 고정은 팀 규칙(2026-08-27, 사용자 확인) — 다른
# 노드로 스케줄링되게 두면 안 됨. worker19가 다른 사용자(team)의 rt_hsy_*
# job이 완료 중(CG) 상태로 오래 걸려있어 자원 부족으로 PENDING될 수 있는데,
# 그럴 땐 노드를 바꾸지 말고 /data/shared/scancel_gpu19.sh로 그 rt_hsy_* job을
# 정리한 뒤 재시도할 것(사용자 승인된 방법).

#SBATCH --job-name=backfill-demucs-sepreformer
#SBATCH --partition=gpu-team
#SBATCH --nodelist=gpu-node-b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/data/shared/crawled_speech/_slurm_logs/backfill_%j.log

set -euo pipefail

REPO_DIR="/data/user/workspace/gitlab/crawl-speech-collector"
SCRIPT_PATH="$REPO_DIR/src/crawl_speech_processor/podcast-pipeline/backfill_music_overlap_flags.py"

echo "Slurm이 배정한 GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "백필 시작: $(date)"

mkdir -p /data/shared/crawled_speech/_slurm_logs /data/shared/crawled_speech/_backfill_progress

cd "$REPO_DIR"

docker compose --profile sommelier run --rm --name "backfill-${SLURM_JOB_ID}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    -v "${SCRIPT_PATH}:/app/backfill_music_overlap_flags.py:ro" \
    collector-sommelier sh -c \
    "cd /app && exec python3 -u backfill_music_overlap_flags.py"

echo "백필 종료: $(date)"
