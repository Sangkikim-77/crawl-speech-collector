#!/bin/bash
# 크롤러(collector-download) 그레이스풀 종료 — cpu-node에서 실행.
# `docker stop`/`docker compose stop`은 쓰지 않는다(2026-10-08).
#
# 배경: collector-download는 restart: unless-stopped가 걸려있고, 한 크롤
# 사이클이 최대 수십 분~1시간 가까이 걸린다(config.yaml crawl_interval_sec
# 주석의 18.2분/61분 실측 참고). docker-compose.yml에 stop_grace_period가
# 없어 `docker stop`/`compose stop`은 기본값 10초 뒤 SIGKILL을 보낸다 —
# 사이클 중간에 다운로드가 강제로 끊긴다(업로드 전이면 로컬 파일만 버려지고
# 데이터 손실은 없지만, 불필요하게 재시도 비용이 든다).
#
# crawl --daemon의 신호 핸들러(cli.py, _handle_signal)는 SIGTERM/SIGINT를
# 받으면 즉시 종료하지 않고 `shutdown` Event만 세팅 — 현재 사이클이 끝난
# 뒤에야 루프를 빠져나온다. 그래서 SIGKILL 타이머 없이 SIGTERM만 보내고
# 사이클이 자연히 끝날 때까지 기다려야 한다.
#
# restart 정책을 먼저 꺼야 하는 이유: unless-stopped는 "docker stop/compose
# stop으로 명시적으로 멈춘 경우"만 재시작을 안 한다 — `docker kill`로
# SIGTERM만 보내 프로세스가 스스로(exit 0) 끝나면 Docker는 "의도치 않게
# 죽었다"고 보고 즉시 다시 띄운다(실측 확인). 그래서 kill 전에
# `docker update --restart=no`로 정책을 먼저 꺼둔다.
#
# 사용법:
#   bash scripts/graceful_stop_crawler.sh            # 기본 3600초(1시간) 대기
#   bash scripts/graceful_stop_crawler.sh --wait 7200 # 대기시간 조정
#
# 다시 켤 때: docker compose --profile cpu up -d collector-download
#   (compose 정의대로 restart: unless-stopped가 자동 복구됨)

set -euo pipefail

WAIT_SEC=3600
while [ $# -gt 0 ]; do
    case "$1" in
        --wait)
            WAIT_SEC="$2"
            shift 2
            ;;
        *)
            echo "알 수 없는 옵션: $1" >&2
            echo "사용법: $0 [--wait SEC]" >&2
            exit 1
            ;;
    esac
done

REPO_DIR="/data/user/workspace/gitlab/crawl-speech-collector"
cd "$REPO_DIR"

CID=$(docker compose --profile cpu ps -q collector-download)
if [ -z "$CID" ]; then
    echo "collector-download 컨테이너가 떠 있지 않음(이미 종료됐거나 아직 시작 전) — 할 일 없음."
    exit 0
fi

echo "대상 컨테이너: $CID"
echo "1) 재시작 정책 끄는 중(restart: unless-stopped 때문에 정상 종료해도 Docker가 되살릴 수 있음)..."
docker update --restart=no "$CID" > /dev/null

echo "2) SIGTERM 전송(SIGKILL 타이머 없음) — 현재 크롤 사이클이 끝나야 종료됨..."
docker compose --profile cpu kill -s SIGTERM collector-download

echo ""
echo "현재 사이클 완료까지 최대 ${WAIT_SEC}초 대기..."
echo "  (로그에서 'Signal 15 수신 — 현재 사이클 완료 후 종료합니다...'가 보이면 신호는 정상 전달된 것)"

elapsed=0
while [ "$elapsed" -lt "$WAIT_SEC" ]; do
    status=$(docker inspect -f '{{.State.Status}}' "$CID" 2>/dev/null || echo "gone")
    if [ "$status" != "running" ]; then
        echo "종료됨 (${elapsed}초 소요, 상태: ${status})."
        exit 0
    fi
    echo "  [${elapsed}s] 아직 사이클 진행 중(상태: ${status})..."
    sleep 10
    elapsed=$((elapsed + 10))
done

echo ""
echo "경고: ${WAIT_SEC}초 지났는데도 아직 실행 중."
echo "  현재 사이클이 평소보다 오래 걸리는 중일 수 있음 — 더 기다리거나(--wait 늘려서 재실행),"
echo "  지금 바로 끌 거면: docker compose --profile cpu stop -t 30 collector-download"
echo "  (이 경우 진행 중이던 다운로드는 유실되고 다음 사이클에서 재시도됨 — 데이터 손실은 없음)"
exit 1
