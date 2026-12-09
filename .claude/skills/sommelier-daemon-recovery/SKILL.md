---
name: sommelier-daemon-recovery
description: Use when the user reports a Sommelier GPU daemon problem for crawl-speech-collector — "소믈리에 주황불 들어왔다", "데몬 죽었어", "gpuN 데몬 이상해" style requests, or when asked to check/restart a stopped Sommelier daemon on gpu-node-b.
---

# Sommelier 데몬 복구

## Overview

node-b(gpu-node-b)에는 8개 GPU × 5개 데몬 = 40개 `sommelier-<slurm_jobid>-<daemon_idx>`
컨테이너가 항상 떠 있어야 한다. 모니터 대시보드(`/monitoring` 데몬 상태 탭)에서 색이
바뀌는 건 heartbeat 나이 기준 판정(`monitor/app.py:_compute_sommelier_status`)이라
"주황불"은 실제로는 **stall(노랑)** 아니면 daemon이 완전히 죽어서 **idle(빨강)**으로
보이는 것 — 사용자가 색 이름을 정확히 안 쓸 수 있으니 **사용자가 말한 GPU/데몬 번호를
그대로 믿지 말고 항상 아래 0단계로 직접 스캔해서 확인**하고, 스캔 결과가 사용자 말과
다르면 그 사실을 먼저 알린다.

이 스킬은 즉시 조사 → (알려진 원인이면) 자동 복구 → 결과 보고까지 자율적으로 수행한다.
단, DB에 쓰기가 필요한 정리나 원인 불명 크래시는 사람 확인 없이 진행하지 않는다
([[feedback_node-b_use_slurm_for_gpu]] — node-b는 항상 Slurm 경유, bare docker run 금지).

## 0단계 — 실제로 죽은 데몬 스캔 (사용자 말 검증)

```bash
ssh gpu-node-b 'docker ps --filter "name=sommelier-" --format "{{.Names}}" | sort > /tmp/live.txt
for j in $(squeue -u $USER -h -o "%i" -n sommelier); do
  for i in 1 2 3 4 5; do echo "sommelier-${j}-${i}"; done
done | sort > /tmp/expected.txt
echo "=== missing ==="
comm -23 /tmp/expected.txt /tmp/live.txt'
```

`squeue`가 로컬에서 바로 되면 (`squeue -u $USER`) job id 목록은 로컬에서 뽑아도 된다 —
현재 운영 구성은 job마다 GPU 1장(`--gres=gpu:1`), `NUM_DAEMONS=5`
([[decision_sommelier_daemon_count_5]] — 6으로 올리지 말 것, OOM 전례 있음)이므로
1~5 고정이면 된다. 결과가 비어있으면 "지금은 다 정상"이라고 보고하고 끝낸다.

## 1단계 — job_id → GPU 번호 매핑

```bash
grep -m1 "데몬 시작" /data/shared/crawled_speech/_slurm_logs/sommelier_<jobid>.log
```

`[SOMMELIER:gpu<N>-<daemon_idx>] 데몬 시작 (h100-sommelier-gpu<N>-<daemon_idx>, ...)` 형태로
바로 GPU 번호가 나온다. 의심되면 `scontrol show job <jobid> -dd | grep GRES`로
`GRES=gpu:h100:1(IDX:N)`을 대조 확인.

이제 사용자가 말한 GPU/데몬 번호와 실제 스캔 결과를 맞춰보고, **다르면 그 차이를
먼저 알린다** ("gpu3 데몬3이라고 하셨는데 실제로는 gpu5의 데몬1,3이 죽어있습니다" 식).

## 2단계 — 죽은 데몬 로그에서 원인 확인

```bash
grep -n "gpu<N>-<idx>\]" /data/shared/crawled_speech/_slurm_logs/sommelier_<jobid>.log | tail -6
grep -n "^Traceback" /data/shared/crawled_speech/_slurm_logs/sommelier_<jobid>.log | tail -3
```

트레이스백을 찾아서 아래 "알려진 원인" 표와 대조한다. **표에 없는 새로운 에러면
추측으로 원인을 단정하지 말고, 트레이스백 원문을 그대로 사용자에게 보여주고
"확인된 것"과 "추정" 을 구분해서 보고한다** — 이 경우 5단계(자동 복구)로 넘어가지 않는다.

### 알려진 원인

| 증상 (트레이스백 핵심 라인) | 원인 | 데이터 손상 | 조치 |
|---|---|---|---|
| `pymysql.err.IntegrityError: (1062, ... 'jobs.uq_episode_stage')` at `state_manager.py:691` (`claim_unprocessed_downloads`) | 두 데몬이 동시에 같은 에피소드를 claim — `SELECT...FOR UPDATE SKIP LOCKED`로도 못 막는 레이스(2026-09-08 실측, 반복 재현됨). **커밋 `e0b5092`에서 코드는 고쳤지만, 이 이미지를 리빌드+재기동하지 않은 컨테이너는 여전히 걸림.** | 없음 — claim 시도 중(배치 사이) 크래시라 마지막 job은 항상 `status='done'`으로 정상 종료돼 있음. DB 정리 불필요(3단계에서 재확인만) | 5단계로 바로 복구 |
| `FileExistsError: ... symlink_to` at `sommelier_process.py:_stage_batch` | 배치 심볼릭 링크 대상이 이미 존재 — 보통 그 job을 예전에 (SIGKILL 등으로) 비정상 종료시켰을 때 `_sommelier_batch/batch_<download_job_id>/` 폴더가 안 지워지고 남아있다가, 같은 에피소드가 나중에 재claim되면서 부딪힘 | 없음(심볼릭 링크 파일 하나만 존재, raw_source 원본은 안 건드림) | 4단계에서 고아 배치 폴더 확인 후 삭제, 그 다음 5단계 |
| 위 표에 없는 에러 | 미확인 | 미확인 — **손상 여부 확인 전엔 재시작하지 않는다** | 트레이스백 그대로 보고, 사용자 판단 대기 |

## 3단계 — DB 상태 확인 (claim 레이스 케이스)

```python
# .env 로드 후 pymysql로 직접 조회
SELECT job_id, episode_url, status, started_at, error FROM jobs
WHERE server='h100-sommelier-gpu<N>-<idx>' AND stage='process'
ORDER BY job_id DESC LIMIT 3;
```

마지막 행이 `status='done'`이면 정상(3단계 종료, 4단계 스킵하고 5단계로).
`status='running'`으로 orphan돼 있거나 `status='failed'`가 방금 것이면(이 데몬이
죽기 전에 남긴 흔적) — **DB DELETE/UPDATE는 항상 실행 전에 정확한 SQL을 사용자에게
보여주고 승인받는다** (auto-mode 분류기도 직접 DB write는 막음, 우회하지 않는다).
정리가 필요하면: `DELETE FROM jobs WHERE job_id IN (...) AND stage='process'` +
해당 `channel_id`들의 `claimed_count`를 `GREATEST(claimed_count-1,0)`로 복구.

## 4단계 — 고아 배치 폴더 확인 (FileExistsError 케이스만)

트레이스백의 `dst.symlink_to(src)` 대상 경로(`_sommelier_batch/batch_<N>/...`)를 확인:

```bash
ls -la "/data/shared/crawled_speech/_sommelier_batch/batch_<N>/"
```

안에 심볼릭 링크 파일 하나뿐인지(진짜 오디오 파일이 아닌지) 확인한 뒤 삭제해도
되는지 사용자에게 물어본다 — `rm -rf`는 auto-mode 분류기가 막으므로 어차피
승인 없이는 실행 자체가 안 됨.

## 5단계 — 이미지 확인 후 재기동

먼저 `collector-sommelier` 이미지가 최신 코드로 빌드돼 있는지 확인:

```bash
ssh gpu-node-b 'docker images crawl-speech-collector-collector-sommelier --format "{{.CreatedAt}}"'
git log -1 --format=%ci -- src/crawl_speech_collector/state_manager/state_manager.py src/crawl_speech_processor/
```

이미지 생성 시각이 관련 커밋보다 오래됐으면 먼저 리빌드:

```bash
ssh gpu-node-b 'docker compose -f /data/user/workspace/gitlab/crawl-speech-collector/docker-compose.yml --profile sommelier build'
```

(src/를 이미지에 COPY하는 방식이라 바인드마운트 없음 — 리빌드 안 하면 옛날 코드
그대로 돈다. 이미 떠 있는 다른 데몬들은 이 리빌드로 영향받지 않음 — 새로 띄우는
컨테이너부터만 새 이미지 사용.)

그 다음 **해당 job의 기존 GPU 할당 안에서** `srun --overlap`으로 딱 그 데몬 슬롯만
추가한다 — GPU 전체를 그레이스풀 셧다운할 필요 없음(다른 4개 데몬은 안 건드림).

```bash
ssh gpu-node-b '
cd /data/user/workspace/gitlab/crawl-speech-collector
setsid nohup srun --overlap --jobid=<jobid> bash -c "
  docker compose --profile sommelier run --rm --name sommelier-<jobid>-<idx> \
    -e CUDA_VISIBLE_DEVICES=\"\$CUDA_VISIBLE_DEVICES\" \
    -e DAEMON_IDX=<idx> -e SELF_ID=<idx> \
    collector-sommelier sh -c \"cd /app && exec python3 -u sommelier_process.py --platform radio,podcast,youtube --batch-size 1 --poll-interval 30\"
" >> /data/shared/crawled_speech/_slurm_logs/sommelier_<jobid>.log 2>&1 < /dev/null &
disown
sleep 1
echo launched
'
```

**절대 잊으면 안 되는 함정**: `docker compose ...`를 `srun --overlap`의 인자로
직접 넘기면(`srun ... docker compose -e CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" ...`)
`$CUDA_VISIBLE_DEVICES`가 **srun이 환경변수를 세팅하기 전에 바깥 쉘에서 먼저
치환**돼버려 빈 문자열이 들어간다(2026-09-08 실측 — 컨테이너가 CPU로 돌다가
ASR 모델 로딩에서 매번 즉시 실패하는 루프에 빠져 몇 분 만에 에피소드 여러 개를
잘못 `failed`로 기록했다). 반드시 위처럼 `bash -c "..."`로 감싸서 `$CUDA_VISIBLE_
DEVICES` 평가를 **srun이 실행한 내부 쉘**로 미뤄야 한다.

## 6단계 — 검증 (반드시 확인, 재기동만으로 끝내지 않는다)

```bash
ssh gpu-node-b 'docker logs sommelier-<jobid>-<idx> 2>&1 | grep -i "cuda_visible_devices\|no gpu detected"'
```

`ENV: CUDA_VISIBLE_DEVICES = <기대한 GPU 번호>`가 나와야 정상. 비어있거나
"No GPU detected"가 보이면 **즉시 그 컨테이너를 죽이고**(`docker kill`, SIGTERM이
안 먹히면 SIGKILL) 원인을 다시 조사한다 — 잘못된 채로 몇 분만 돌아도 정상 에피소드
여러 건을 `failed`로 잘못 기록하고, SIGKILL로 죽이면 처리 중이던 배치의 고아
심볼릭 링크가 남아 다음번 4단계 케이스를 유발할 수 있다.

`docker ps --filter name=sommelier-<jobid>-<idx>`로 컨테이너가 계속 떠 있는지,
로그 태그(`[SOMMELIER:gpu<N>-<idx>]`)가 기대한 번호와 일치하는지도 같이 확인.

## 보고 형식

항상 다음을 구분해서 말한다(추정과 확인을 섞지 않는다):
1. **확인**: 어느 GPU의 몇 번 데몬인지 (사용자가 말한 것과 다르면 그 차이도)
2. **원인**: 트레이스백 기반 확인된 원인 (표에 없으면 "미확인"이라고 명시하고 원문 인용)
3. **조치**: 무엇을 했는지(재기동/DB정리 등), 검증 결과(GPU 인식 로그)
4. **당장 해결 안 됐으면**: 왜 못 했는지(원인 불명/DB 승인 대기 등) + 사람이 할 일

## 알려진 제약 (건드리지 말 것)

- NUM_DAEMONS은 항상 5/GPU 유지 — [[decision_sommelier_daemon_count_5]]
- node-b GPU 작업은 항상 Slurm(`srun`/`sbatch`) 경유 — bare `ssh`+`docker run` 금지,
  [[feedback_node-b_use_slurm_for_gpu]]
- 전체 8GPU/40데몬 일괄 재배포(그레이스풀 셧다운→재제출)는 이 스킬의 범위 밖 —
  옛날 이미지로 도는 나머지 데몬들이 같은 레이스 버그로 하나씩 죽는 것 자체는
  발생 확률이 낮다고 판단해 "죽는 대로 이 스킬로 재기동"하는 방식을 사용자가
  선택함(2026-09-08). 재발이 잦아지면 전체 배포 여부를 사람에게 다시 확인할 것.
