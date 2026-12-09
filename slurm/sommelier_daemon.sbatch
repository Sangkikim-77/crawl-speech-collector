#!/bin/bash
# Sommelier 처리 데몬을 Slurm job으로 제출하는 템플릿(2026-08-23).
#
# 배경: 지금까지 gpu-node-b에서 SSH로 직접 `docker run -e
# CUDA_VISIBLE_DEVICES=N`으로 데몬을 띄웠는데, 이 노드는 Slurm이 관리하는
# 공유 클러스터 노드라 이 방식은 Slurm 스케줄러 장부에 전혀 안 잡힌다 —
# Slurm이 "비어있다"고 판단한 GPU에 다른 사용자 job이 스케줄링되면 우리
# 컨테이너와 충돌할 수 있다. 이 스크립트는 Slurm이 실제로 GPU 1개를
# 배정하게 해서 그 충돌 리스크를 없앤다.
#
# 설계: Slurm job 1개 = 물리 GPU 1개(--gres=gpu:1). 그 GPU 위에서 여러 개
# 데몬을 동시에 띄우고 싶으면(예: GPU당 7개) NUM_DAEMONS를 그만큼 지정 —
# Slurm은 GPU 단위로만 배정하고 "GPU 하나 위에 컨테이너 몇 개"는 우리
# 스크립트가 직접 관리한다(fractional GPU sharing을 Slurm이 기본 지원하지
# 않기 때문).
#
# 사용법:
#   sbatch --export=NUM_DAEMONS=7,PLATFORM=radio,BATCH_SIZE=1 slurm/sommelier_daemon.sbatch
#   (NUM_DAEMONS 생략 시 기본 1, BATCH_SIZE 생략 시 기본 1 — 2026-08-23
#   "완료되면 바로 반영" 요청으로 배치=1개로 운영 중, docker 수동 기동 때와
#   동일 기본값을 맞춰둠)
#
# 기본 노드(2026-09-30부터): gpu-node-a. 상시 운영은 여기서 돌리고,
# gpu-node-b는 사용자가 그때그때 요청할 때만 --nodelist=gpu-node-b로
# 오버라이드해서 쓴다(command line 옵션이 위 #SBATCH 기본값을 이긴다):
#   sbatch --nodelist=gpu-node-b --export=NUM_DAEMONS=5 slurm/sommelier_daemon.sbatch
#
# 주의: 컨테이너를 백그라운드(-d)로 띄우면 Slurm은 스크립트가 바로
# 끝난 걸로 보고 GPU 배정을 즉시 반납해버린다 — 그러면 데몬은 계속
# 살아있는데 Slurm 장부엔 "이 GPU 안 씀"으로 잘못 기록된다. 그래서 여기선
# 컨테이너를 포그라운드로 띄우고 백그라운드 쉘잡(&)+wait로 Slurm job
# 수명을 데몬 수명과 정확히 맞춘다.
#
# 그레이스풀 셧다운(2026-08-25): scancel이 이 스크립트(bash) 프로세스에
# SIGTERM을 보내도, 백그라운드로 띄운 `docker compose run` 프로세스나 그
# 안의 컨테이너까지 자동으로 신호가 전달되지는 않는다(실측: scancel 후
# squeue엔 job이 안 보이는데 컨테이너 80개가 그대로 살아있었음) — dockerd가
# 관리하는 컨테이너는 Slurm의 프로세스 트리 추적/cgroup kill 대상이 아니기
# 때문. 그래서 trap으로 SIGTERM을 받으면 각 컨테이너에 `docker kill
# --signal=TERM`을 명시적으로 전달해야 한다. sommelier_process.py가 이
# SIGTERM을 받으면 현재 배치 완료 후 스스로 종료하므로(2026-08-25 추가),
# 이 스크립트는 신호만 전달하고 각 데몬이 알아서 끝내고 나가는 걸 기다린다
# (아래 wait가 컨테이너 종료 시 자연히 반환됨).

#SBATCH --job-name=sommelier
#SBATCH --partition=gpu-team
#SBATCH --nodelist=gpu-node-a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/data/shared/crawled_speech/_slurm_logs/sommelier_%j.log

set -euo pipefail

NUM_DAEMONS="${NUM_DAEMONS:-1}"
# 2026-09-03: PLATFORM 기본값을 콤마로 여러 개 나열 — 콤마가 든 값을
# `sbatch --export=PLATFORM="a,b,c"`로 넘기면 Slurm의 --export 자체가
# 콤마를 VAR=VALUE 구분자로 파싱해서 첫 값만 남고 나머지가 잘려나가는
# 버그가 있었다(실측 2026-09-02, production 8개 job 전부 platform=radio만
# 적용됨). 그래서 PLATFORM은 --export로 넘기지 않고 이 기본값을 그대로
# 쓴다 — 콤마 파싱 경로 자체를 안 타므로 버그가 없다. 다른 값이 필요하면
# --export=PLATFORM=<콤마없는 단일 값>만 넘길 것.
#
# 2026-10-13: "radio,podcast,youtube" → "podcast,radio,youtube"로 순서
# 변경(사용자 요청, 팟캐스트 우선) — claim_unprocessed_downloads()가 리스트
# 순서대로 시도하다 처음 잡히는 플랫폼에서 멈추는 구조라(run_once() 참고),
# radio 백로그가 거의 안 마르는 규모(53만+)라서 1순위였던 동안 podcast는
# 사실상 거의 못 돌았다(완료 기준 radio 42,953 vs podcast 136, 12일 누적).
# 팟캐스트 claim 가능한 게 없을 때만 radio/youtube로 폴백.
PLATFORM="${PLATFORM:-podcast,radio,youtube}"
BATCH_SIZE="${BATCH_SIZE:-1}"
POLL_INTERVAL="${POLL_INTERVAL:-30}"
REPO_DIR="/data/user/workspace/gitlab/crawl-speech-collector"
PIPE="$REPO_DIR/src/crawl_speech_processor/podcast-pipeline"

echo "Slurm이 배정한 GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "이 GPU 위에 데몬 ${NUM_DAEMONS}개 기동 (platform=${PLATFORM}, batch_size=${BATCH_SIZE})"

mkdir -p /data/shared/crawled_speech/_slurm_logs

cd "$REPO_DIR"

# 2026-08-28: 이미지 리빌드(collector-sommelier, requirements.txt의
# transformers==5.16.1 등 전부 반영) 완료 — 바인드마운트/라이브 pip install
# 우회 제거. 이제부터 코드 변경은 반드시 (1) 데몬 전부 정지 (2) 수정
# (3) 이미지 리빌드 (4) 데몬 1개·에피소드 1개 검증 (5) GPU 1개·데몬 6개
# 검증 (6) 나머지 GPU 배포 순서를 지킨다 — 살아있는 컨테이너가 물고 있는
# 파일 라이브 편집 금지(NFS 바인드마운트 stale 사고, 2026-08-28 확인).
EXTRA_MOUNTS=()
PIP_BOOTSTRAP=""

container_names=()

_forward_shutdown() {
    echo "SIGTERM/SIGINT 수신 — ${#container_names[@]}개 컨테이너에 graceful stop 전달 (각자 현재 배치 완료 후 종료)"
    for name in "${container_names[@]}"; do
        docker kill --signal=TERM "$name" 2>/dev/null || true
    done
}
trap _forward_shutdown TERM INT

pids=()
for i in $(seq 1 "$NUM_DAEMONS"); do
    name="sommelier-${SLURM_JOB_ID}-${i}"
    container_names+=("$name")
    # exec 없이 "sh -c 'cd .. && python3 ...'"로 띄우면 컨테이너 PID 1이
    # python3가 아니라 그 부모 sh가 되어, `docker kill`이 PID 1(sh)에만
    # 보내는 신호가 sommelier_process.py까지 안 전달될 수 있다(실측
    # 2026-08-25: 배치 처리 중 docker kill --signal=TERM을 보냈는데
    # "종료 신호 수신" 로그가 전혀 안 찍힘). exec로 python3가 PID 1을
    # 이어받게 해서 신호가 직접 꽂히게 한다.
    #
    # NODE_NAME(2026-09-30 추가): sommelier_process.py의 server_id에 물리
    # 노드 태그를 끼워 넣기 위한 값. 이 스크립트는 sbatch가 배정한 노드
    # 위에서 그대로 실행되므로 `hostname -s`가 곧 그 노드 이름(예:
    # gpu-node-a) — node-a을 상시 기본, node-b를 요청 시로 나눠 쓰게
    # 되면서 두 노드가 동시에 뜨는 경우가 생겨, 이 태그 없이는 같은 GPU
    # 인덱스의 server_id가 노드 간에 충돌한다.
    docker compose --profile sommelier run --rm --name "$name" \
        -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
        -e DAEMON_IDX="${i}" \
        -e SELF_ID="${i}" \
        -e NODE_NAME="$(hostname -s)" \
        "${EXTRA_MOUNTS[@]}" \
        collector-sommelier sh -c \
        "${PIP_BOOTSTRAP}cd /app && exec python3 -u sommelier_process.py --platform ${PLATFORM} --batch-size ${BATCH_SIZE} --poll-interval ${POLL_INTERVAL}" &
    pids+=("$!")
    sleep 2  # 동시에 N개가 몰려서 컨테이너 기동 자체가 경합하지 않도록 약간 텀
done

echo "데몬 ${NUM_DAEMONS}개 백그라운드 쉘잡으로 기동됨, PIDs: ${pids[*]}"
echo "그레이스풀 종료: slurm/graceful_stop_sommelier.sh <jobid> — scancel은 쓰지 않는다(컨테이너까지 신호가 안 전달됨, 2026-08-25 실측)."

# 실측(2026-08-25): `while [ -n "$(jobs -p)" ]; do wait; done`는 커맨드
# 서브셸(`$(...)`) 안에서 `jobs -p`를 호출하는 방식이라 bash job table을
# 제대로 못 읽어 조건이 항상 참으로 남고, `wait`도 매번 즉시 반환돼 무한
# busy-loop(CPU 계속 소모, job이 안 끝남)가 됐다 — 컨테이너 10개 전부
# 정상 종료된 뒤에도 sbatch 스크립트 프로세스만 좀비처럼 CPU를 먹으며
# 안 끝났음. 저장해둔 각 PID를 명시적으로 wait하는 방식으로 교체.
for pid in "${pids[@]}"; do
    wait "$pid" 2>/dev/null || true
done
