#!/bin/bash
# Sommelier 데몬 그레이스풀 종료 — Slurm(scancel)을 거치지 않고 컨테이너에
# 직접 SIGTERM을 보낸다(2026-08-25).
#
# 배경: scancel은 sbatch 스크립트(bash)와 그 직계 자식한테만 신호를
# 전달한다. 실제 Sommelier 컨테이너는 dockerd가 관리하는 별도 프로세스라
# Slurm의 신호 전달 경로에 애초에 없다 — 실측(2026-08-25): scancel 8개
# job 전부 실행 → squeue엔 아무것도 안 남았는데 컨테이너 80개가 그대로
# 살아있었음. 그래서 이 스크립트는 Slurm을 거치지 않고 dockerd에 직접
# `docker kill --signal=TERM`을 보낸다 — sommelier_process.py가 이 신호를
# 받으면(2026-08-25 추가) 지금 처리 중인 배치를 끝낸 뒤 스스로 종료한다.
#
# 컨테이너가 다 빠지면 sbatch 스크립트의 `docker compose run`도 자연히
# 끝나고 `wait`도 반환되어 Slurm job 자체도 정상 종료된다 — scancel은
# 이 스크립트로도 안 끝날 때(그레이스풀이 너무 오래 걸리는 경우)의
# 최후 수단으로만 쓴다.
#
# 사용법:
#   bash slurm/graceful_stop_sommelier.sh 127819 127820      # 특정 job만
#   bash slurm/graceful_stop_sommelier.sh --all              # sommelier-* 전부
#   bash slurm/graceful_stop_sommelier.sh --all --wait 3600  # 종료까지 최대 3600초 대기하며 진행상황 출력(기본 1800초)
#
# 기본 대기시간 1800초(30분, 2026-08-27 사용자 지시)로 상향 — 한국어
# 3모델 앙상블 켠 뒤 에피소드당 처리시간이 실측 17~22분(안정화 구간)이라
# 예전 기본값 300초(5분)로는 정상 처리 중에도 매번 "아직 안 끝남" 경고가
# 뜸(오탐).

set -euo pipefail

WAIT_SEC=1800
targets=()

while [ $# -gt 0 ]; do
    case "$1" in
        --wait)
            WAIT_SEC="$2"
            shift 2
            ;;
        --all)
            targets=("--all")
            shift
            ;;
        *)
            targets+=("$1")
            shift
            ;;
    esac
done

if [ ${#targets[@]} -eq 0 ]; then
    echo "사용법: $0 <job_id> [<job_id> ...] | --all [--wait SEC]" >&2
    exit 1
fi

if [ "${targets[0]}" = "--all" ]; then
    names=$(docker ps --filter "name=sommelier-" --format '{{.Names}}')
else
    names=""
    for jid in "${targets[@]}"; do
        names+=$'\n'"$(docker ps --filter "name=sommelier-${jid}-" --format '{{.Names}}')"
    done
fi

names=$(echo "$names" | grep -v '^$' || true)

if [ -z "$names" ]; then
    echo "대상 컨테이너 없음(이미 다 종료됐거나 job_id가 틀렸을 수 있음)."
    exit 0
fi

count=$(echo "$names" | wc -l)
echo "대상 컨테이너 ${count}개에 SIGTERM 전달:"
echo "$names" | sed 's/^/  /'

while IFS= read -r name; do
    docker kill --signal=TERM "$name" 2>&1 || echo "  (실패: $name — 이미 종료된 걸 수도 있음)"
done <<< "$names"

echo ""
echo "각 데몬이 현재 배치(GPU 처리 중)를 끝내고 스스로 종료할 때까지 최대 ${WAIT_SEC}초 대기..."

elapsed=0
while [ "$elapsed" -lt "$WAIT_SEC" ]; do
    remaining=$(docker ps --filter "name=sommelier-" --format '{{.Names}}' | grep -F -x -f <(echo "$names") || true)
    remaining_count=$(echo "$remaining" | grep -v '^$' | wc -l || true)
    if [ "$remaining_count" -eq 0 ]; then
        echo "전부 정상 종료됨 (${elapsed}초 소요)."
        exit 0
    fi
    echo "  [${elapsed}s] 아직 살아있음: ${remaining_count}개"
    sleep 10
    elapsed=$((elapsed + 10))
done

echo ""
echo "경고: ${WAIT_SEC}초 지났는데도 아직 살아있는 컨테이너:"
echo "$remaining" | sed 's/^/  /'
echo "필요하면 강제 종료: docker kill \$(echo \"\$remaining\" 안의 이름들)"
exit 1
