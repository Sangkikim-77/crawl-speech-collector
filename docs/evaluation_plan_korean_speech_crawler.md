# Evaluation Plan — 한국어 구어체 음성 데이터 자체 수집·가공 파이프라인

| 항목 | 값 |
|---|---|
| 문서 버전 | v0.3 |
| 작성일 | 2026-08-20 |
| 상위 문서 | `docs/SRS.md`, `docs/HLD.md`, `docs/LLD.md` |
| 대상 독자 | Agent 2 (Claude Code) — Unit Test 및 KPI 검증 구현 기준 |

---

## 1. 목적

`docs/SRS.md`에 정의된 목표 수량 및 KPI를 모듈별/파이프라인 전체 단위로 어떻게 측정·검증할지 정의한다. Agent 2는 본 문서를 기준으로 Unit Test를 작성하고, 스프린트 단위로 KPI 달성 여부를 보고한다.

## 2. 검증 레벨

| 레벨 | 범위 | 빈도 |
|---|---|---|
| L1 — 모듈 Unit Test | LLD 각 모듈의 입출력/예외처리 | 코드 변경 시마다 (CI) |
| L2 — 파이프라인 통합 검증 | 전체 흐름(크롤링→정제→전사→메타데이터) 샘플 배치 | 주 1회 또는 배치 완료 시 |
| L3 — 샘플링 품질 검수 | 전체 누적 데이터의 5% 샘플 | 1,000시간 누적마다 |
| L4 — 누적 진행률 리뷰 | 전체 목표(15,800h) 대비 진행 상황 | 스프린트(2주) 단위 |

## 3. 모듈별 KPI 및 검증 방법 (LLD 매핑)
| 모듈 | KPI | 측정 방법 | 합격 기준 |
|---|---|---|---|
| Channel Discovery | 도메인 비중 다양성 | 채널 메타의 카테고리 태그 분포 집계 | 시사20/생활30/과학20/건강15/기타15% 근접 (±10%p 허용) |
| Crawler | 다운로드 성공률 | jobs 테이블 `stage='download', status='done'/'failed'` 비율 집계 | 성공률 ≥ 95% (3회 재시도 후) |
| Processor 데몬 | 처리 성공률 | jobs 테이블 `stage='process', status='done'/'failed'` 비율 집계 | 성공률 ≥ 95% |
| Processor 데몬 | 처리 지연 | `stage=download done` → `stage=process done` 시각 차이 | 모니터링 전용 (베이스라인 측정 후 기준 설정) |
| Sommelier — Diarization | 중첩 발화 잔존율 | 샘플 청취 검수 (L3) | 0% (Sortformer 출력 기준) |
| Sommelier — BGM 제거 | Demucs 효과 검증 | snr_after - snr_before 분포 집계 (§3.6 SNR 가드) | snr_after < snr_before - 2.0인 경우 자동 원본 fallback. rollback 비율 모니터링 |
| Sommelier — ASR MoE | CER | 레퍼런스 전사본 대조 (샘플 5%) | 1차 ≤ 3%, 목표 ≤ 1% |
| Sommelier — SNR | SNR 합격률 | manifest `snr_after` 필드 자동 집계 | 35dB 미만 0건 |
| 변환 레이어 | 포맷 정합성 | Unit Test — Mono/24kHz/16bit/-23LUFS, duration 정합성 자동 검증 | 100% |
| Metadata Writer | 스키마 정합성 | Unit Test — 필수 필드 누락, duration == end_time - start_time | 0건 위반 |
| Speaker ID | 화자 다양성 | manifest `speaker_id` 고유값 집계 | 1,000명 이상, 단일 화자 비중 ≤ 1% |
| Verbatim 태그 | 태그 커버리지 | — | **TODO — 1차 수집 완료 후 후처리 단계에서 측정** |
| Emotion Labeler | 레이블 분포 | manifest `emotion_label` 집계 | **1차: "neutral" 기본값. TODO — 모델 기반 분류 적용 후 8종 분포 측정** |
## 4. 파이프라인 전체 KPI (L2/L4)

| 항목 | 목표값 | 측정 시점 |
|---|---|---|
| 누적 처리 시간 | 15,800시간 | 스프린트별 누적 그래프 |
| 처리량 (시간/시간분량) | H100 1장 기준 베이스라인 측정 후 보정 | 초기 배치(100시간) 처리 시 1회 측정, 이후 모니터링 |
| 성별 분포 | 남 40~50% / 여 50~60% | L4 |
| 연령 분포 | 20~60대 고른 분포 (메타 추정 또는 음성 기반 추정 모델 활용) | L4 |
| 지역 방언 비중 | 10% 이상 (목표치, 소스 제약 시 미달 허용) | L4, 미달 시 별도 보강 채널 검토 |

## 5. 실패/반려 처리 기준

| 상황 | 처리 |
|---|---|
| SNR/CER/태그누락 등 개별 파일 기준 미달 | 해당 파일만 폐기, 전체 배치 영향 없음 |
| 중첩 발화 1건 이상 / 아티팩트 1건 이상 발견 (L3) | 해당 배치 전량 재처리 (HLD/LLD 기준과 동일하게 내부 품질 기준으로 유지) |
| Instruction 지시문 템플릿 자동 생성 적발 (고유 문장 비율 < 70%) | 해당 배치 전량 반려, human-in-the-loop 재작성 |
| 스키마 검증 실패(필수 필드 누락 등) | CI 단계에서 자동 차단, 머지 불가 |

> 외주 RFP와 달리 본 파이프라인은 사내 자체 운영이므로 "반려·재납품·지체상금" 같은 계약적 패널티는 없다. 다만 동일한 품질 기준(SNR/CER/Verbatim 등)을 내부 품질 게이트로 유지해 추후 모델 학습 품질 저하를 방지한다.

## 6. 보고 체계

- 스프린트(2주) 단위로 Agent 2가 본 평가 기준에 따른 KPI 달성 현황을 `docs/sprint_log.md`(또는 기존 한국어 스프린트 로그 형식)에 기록
- L3 샘플링 검수는 1,000시간 누적마다 1회, 결과를 `docs/evaluation_plan.md` 본 문서의 부록 또는 별도 리포트로 누적 관리 (요청 시 템플릿 추가 작성)
- 누적 진행률은 Reporter 대시보드(기존 `aihub-speech-collector` 자산)에서 실시간 확인

## 7. 코드-문서 동기화

조직 지침 §5에 따라, Agent 2는 코드 변경 시 본 Evaluation Plan 및 `docs/LLD.md`와의 동기화 여부를 확인해야 한다. KPI 기준이 변경될 경우 본 문서를 우선 갱신한 뒤 코드를 수정한다.
