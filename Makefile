# ---------------------------------------------------------------
# 실행 환경
#   CPU 서버 (gpu-node02): build-cpu, up-cpu, down-cpu
#   GPU 서버 (gpu-node-b H100): build-gpu, up-gpu, test
# ---------------------------------------------------------------
.PHONY: build-cpu build-gpu up-cpu up-gpu test down-cpu down-gpu apply-schema download-models monitor

build-cpu:
	docker compose --profile cpu build

build-gpu:
	docker compose --profile gpu build

up-cpu:
	docker compose --profile cpu up -d

up-gpu:
	docker compose --profile gpu up -d

# GPU 서버(gpu-node-b)에서 실행. git pull 후 아래 명령 실행.
test:
	docker compose --profile test build
	docker compose --profile test run --rm collector-test

down-cpu:
	docker compose --profile cpu down --remove-orphans

down-gpu:
	docker compose --profile gpu down --remove-orphans

# aihub MySQL에 crawl_speech DB 추가 (최초 1회)
# 사용법: make apply-schema DB_ROOT_PASSWORD=<비밀번호>
DB_ROOT_PASSWORD ?=
apply-schema:
	@test -n "$(DB_ROOT_PASSWORD)" || (echo "ERROR: DB_ROOT_PASSWORD 필요. 사용법: make apply-schema DB_ROOT_PASSWORD=<비밀번호>"; exit 1)
	docker exec -i aihub-db mysql -u root -p$(DB_ROOT_PASSWORD) < schema/add_crawl_speech_db.sql

# 모니터링 대시보드 — CPU 서버에서 실행, http://<server-ip>:8080
monitor:
	docker compose --profile monitor build
	docker compose --profile monitor up -d

# HuggingFace 모델 사전 다운로드 — CPU 서버(gpu-node02)에서 실행, 인터넷 연결 필요
# 다운로드된 모델은 NAS(/data/shared/models/)에 저장 → H100에서 오프라인 로드
# 사용법: make download-models   (HF_TOKEN은 .env에서 읽음, pyannote 라이선스 동의 필요)
download-models:
	docker compose --profile models build
	docker compose --profile models run --rm \
		--entrypoint python \
		collector-models /scripts/download_models.py
