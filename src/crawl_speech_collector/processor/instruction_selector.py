from crawl_speech_collector.models import ProcessedUtterance, AnnotationTask

INSTRUCTION_RATIO_MIN = 0.10    # LLD §8.3
INSTRUCTION_DIVERSITY_MIN = 0.70


class InstructionSelector:
    def __init__(self, emotion_labeler=None):
        self._st_model = None
        self._emotion_labeler = emotion_labeler  # 텍스트 교차검증용 (옵션)

    def select_for_instruction(
        self, utterances: list[ProcessedUtterance]
    ) -> list[ProcessedUtterance]:
        """
        감정이 명확(non-neutral)하고 SNR 우수한 발화를 우선 선별.
        emotion_labeler 제공 시: 텍스트 교차검증 후 합의된 발화를 앞으로 정렬.
        선별 결과가 전체의 INSTRUCTION_RATIO_MIN(10%) 미만이면 neutral 발화로 보충.
        """
        if not utterances:
            return []

        min_count = max(1, int(len(utterances) * INSTRUCTION_RATIO_MIN))

        primary = [
            u for u in utterances
            if u.emotion_label is not None
            and u.emotion_label != "neutral"
            and 3.0 <= u.duration <= 12.0
            and u.snr_before >= 38.0
        ]

        # 텍스트 교차검증: transcript가 있고 아직 미검증된 발화에만 실행
        if self._emotion_labeler is not None:
            for u in primary:
                if u.text_emotion_label is None and u.transcript:
                    _, text_em = self._emotion_labeler.label_with_crosscheck(
                        u.audio_path, u.transcript
                    )
                    u.text_emotion_label = text_em

        # 합의 여부로 정렬: 일치(1) > 미검증(0) > 불일치(-1)
        def _agreement_key(u: ProcessedUtterance) -> int:
            if u.text_emotion_label is None:
                return 0
            return 1 if u.emotion_label == u.text_emotion_label else -1

        primary_sorted = sorted(primary, key=_agreement_key, reverse=True)

        if len(primary_sorted) >= min_count:
            return primary_sorted

        # 부족분 보충: neutral 포함, 음질 기준만 충족
        supplemental = [
            u for u in utterances
            if u not in primary
            and 3.0 <= u.duration <= 12.0
            and u.snr_before >= 38.0
        ]
        return primary_sorted + supplemental[: min_count - len(primary_sorted)]

    def compute_agreement_rate(self, utterances: list[ProcessedUtterance]) -> float:
        """
        교차검증된 발화 중 음향/텍스트 감정 레이블 일치율. 배치 단위 모니터링 지표.
        text_emotion_label이 None인 발화(미검증)는 분모에서 제외.
        """
        checked = [u for u in utterances if u.text_emotion_label is not None]
        if not checked:
            return 0.0
        agreed = sum(1 for u in checked if u.emotion_label == u.text_emotion_label)
        return agreed / len(checked)

    def submit_for_human_annotation(
        self, utterance: ProcessedUtterance
    ) -> AnnotationTask:
        """
        human-in-the-loop 큐에 등록.
        instruction_text 템플릿 자동 생성 금지 (RFP §6.4) — 인간 작성 대기.
        """
        from pathlib import Path

        utterance_id = Path(utterance.audio_path).stem
        return AnnotationTask(
            utterance_id=utterance_id,
            audio_path=utterance.audio_path,
            transcript=utterance.transcript or "",
            emotion_label=utterance.emotion_label or "neutral",
        )

    def check_diversity(self, instructions: list[str]) -> float:
        """
        sentence-transformers 코사인 유사도로 고유 문장 비율 반환.
        동일 감정 배치 내 타 문장과 코사인 유사도 < 0.9인 문장이 '고유'로 판정.
        """
        if not instructions:
            return 0.0
        if len(instructions) == 1:
            return 1.0

        import numpy as np

        if self._st_model is None:  # pragma: no cover
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(
                "paraphrase-multilingual-MiniLM-L12-v2"
            )

        embs = self._st_model.encode(instructions, normalize_embeddings=True)
        sim = embs @ embs.T  # (n, n) 코사인 유사도 행렬

        n = len(instructions)
        unique = sum(
            1 for i in range(n)
            if all(sim[i][j] < 0.9 for j in range(n) if j != i)
        )
        return unique / n
