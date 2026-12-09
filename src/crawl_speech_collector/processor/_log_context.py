"""
현재 처리 중인 job의 로그 라벨(예: "job-1") 공유.

Pipeline._process_one은 ProcessPoolExecutor 워커(별도 프로세스)에서 실행되고,
그 안에서 DiarizationEngine 등 여러 모듈이 각자 로그를 남긴다. 모듈 간
label 파라미터를 계속 관통시키는 대신, 워커 프로세스 시작 시 한 번 설정하는
프로세스 전역 상태로 공유한다(워커는 job 하나당 새 프로세스라 안전).
"""
_current_label: str | None = None


def set_job_label(label: str | None) -> None:
    global _current_label
    _current_label = label


def get_job_label() -> str | None:
    return _current_label
