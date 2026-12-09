from typing import Optional

VALID_EMOTIONS = frozenset({
    "joy", "sadness", "anger", "calm", "surprise", "fear", "whisper", "neutral"
})

# hun3359/klue-bert-base-sentiment 레이블 → VALID_EMOTIONS 매핑
_KO_TO_EMOTION: dict[str, str] = {
    "공포": "fear",
    "놀람": "surprise",
    "분노": "anger",
    "슬픔": "sadness",
    "중립": "neutral",
    "행복": "joy",
    "혐오": "anger",
    "기쁨": "joy",
    "당황": "surprise",
    "불안": "fear",
}


class EmotionLabeler:
    def __init__(self, config=None):
        self._model = None      # 음향 모델 (지연 로딩)
        self._text_clf = None   # 텍스트 감정 분류 모델 (지연 로딩)

    def _run_model(self, audio_path: str, transcript: str) -> str:
        """
        음향 특징(RMS, ZCR) + 전사 키워드 기반 감정 분류. 테스트에서 override.

        개선 방향: wav2vec2 기반 감정 모델로 교체 예정.
        """
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(np.float32)

        rms = float(np.sqrt(np.mean(data ** 2))) if len(data) > 0 else 0.0

        # 물리적 저음량 → whisper 최우선
        if rms < 0.005:
            return "whisper"

        t = transcript or ""

        _KEYWORDS: dict[str, list[str]] = {
            "joy":      ["하하", "ㅎㅎ", "크크", "헤헤", "기쁘", "좋아", "신나", "즐거", "웃음"],
            "sadness":  ["슬프", "눈물", "울었", "힘들", "아프", "외로", "그리워", "안타깝"],
            "anger":    ["화가", "짜증", "분노", "열받", "억울", "불만", "싫어", "화나"],
            "surprise": ["헐", "어머", "정말요", "진짜요", "깜짝", "놀랐"],
            "fear":     ["무서", "두렵", "겁나", "공포", "불안", "걱정"],
            "calm":     ["차분", "편안", "고요", "평화", "진정"],
        }

        scores = {
            emotion: sum(1 for kw in kws if kw in t)
            for emotion, kws in _KEYWORDS.items()
        }
        best = max(scores, key=lambda e: scores[e])
        return best if scores[best] > 0 else "neutral"

    def _text_classify(self, transcript: str) -> str:  # pragma: no cover
        """klue-bert-base-sentiment로 텍스트 감정 분류. 테스트에서 override."""
        from transformers import pipeline as hf_pipeline
        import torch

        if self._text_clf is None:
            self._text_clf = hf_pipeline(
                "text-classification",
                model="hun3359/klue-bert-base-sentiment",
                device=0 if torch.cuda.is_available() else -1,
            )
        result = self._text_clf(transcript[:512], truncation=True)[0]
        return _KO_TO_EMOTION.get(result["label"], "neutral")

    def label(self, audio_path: str, transcript: str) -> str:
        """
        8종 감정 중 하나로 분류.
        - whisper: 물리적 저음량 특징 최우선
        - 모호한 경우 → "neutral"

        Returns:
            str: VALID_EMOTIONS 중 하나
        Raises:
            ValueError: 모델이 알 수 없는 레이블 반환 시
        """
        result = self._run_model(audio_path, transcript)
        if result not in VALID_EMOTIONS:
            raise ValueError(f"알 수 없는 감정 레이블: {result!r}")
        return result

    def label_with_crosscheck(
        self, audio_path: str, transcript: str
    ) -> tuple[str, Optional[str]]:
        """
        음향 레이블 + 텍스트 교차검증 결과 반환.

        Returns:
            (audio_emotion, text_emotion_or_None)
            - text_emotion이 None이면 교차검증 불가 (빈 전사 또는 모델 오류)
            - audio_emotion이 항상 최종 레이블 (텍스트는 모니터링 전용)
        """
        audio_emotion = self.label(audio_path, transcript)
        if not transcript:
            return audio_emotion, None
        try:
            text_emotion = self._text_classify(transcript)
        except Exception:
            return audio_emotion, None
        return audio_emotion, text_emotion
