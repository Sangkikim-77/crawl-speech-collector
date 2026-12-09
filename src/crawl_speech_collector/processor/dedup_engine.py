"""
화자 중복 제거 엔진 인터페이스.

실제 구현(Chromaprint + Redis): aihub-speech-collector 코드 참조 — 신규 구현 금지.
NullDedupEngine: 중복 제거 비활성화 (개발/테스트 환경, 단독 실행용).
"""
from __future__ import annotations


class NullDedupEngine:
    """중복 제거를 수행하지 않는 패스스루 구현. 항상 False(중복 아님) 반환."""

    def is_duplicate(self, audio_path: str) -> bool:
        return False
