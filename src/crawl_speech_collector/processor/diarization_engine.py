from crawl_speech_collector.models import SpeakerSegment
from crawl_speech_collector.processor._log_context import get_job_label

CONFIDENCE_THRESHOLD = 0.85  # LLD §3.3, HLD §6 고정값
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
EMBEDDING_MODEL = "speechbrain/spkrec-ecapa-voxceleb"  # LLD §3.3 confidence proxy


def _log(message: str) -> None:
    label = get_job_label()
    prefix = f"[{label}] " if label else ""
    print(f"[Diarization] {prefix}{message}", flush=True)


def _patch_torch_amp_compat() -> None:
    import functools
    import torch

    if not hasattr(torch, "amp"):
        return
    if hasattr(torch.amp, "custom_fwd"):
        return
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "custom_fwd"):
        _log("patching torch.amp.custom_fwd/custom_bwd for speechbrain compatibility")

        def _custom_fwd(func=None, *, device_type=None, cast_inputs=None):
            del device_type
            if func is None:
                return functools.partial(
                    _custom_fwd,
                    device_type=device_type,
                    cast_inputs=cast_inputs,
                )
            return torch.cuda.amp.custom_fwd(func, cast_inputs=cast_inputs)

        def _custom_bwd(func=None, *, device_type=None):
            del device_type
            if func is None:
                return functools.partial(_custom_bwd, device_type=device_type)
            return torch.cuda.amp.custom_bwd(func)

        torch.amp.custom_fwd = _custom_fwd
        torch.amp.custom_bwd = _custom_bwd


def _patch_numpy_compat() -> None:
    import numpy as np

    if not hasattr(np, "NaN"):
        _log("patching numpy.NaN alias for pyannote compatibility")
        np.NaN = np.nan


def _suppress_noisy_library_warnings() -> None:
    """
    정확성과 무관한 라이브러리 내부 경고를 로그에서 제거.
    - pyannote TF32 재현성 경고: 의도적으로 TF32를 끈 것에 대한 안내일 뿐 오류 아님
    - pyannote pooling std() 경고: 길이가 매우 짧은 세그먼트에서 발생하는
      통계적 노이즈(자유도 <= 0)로, 해당 세그먼트 결과에 실질적 영향 없음
    """
    import warnings

    warnings.filterwarnings(
        "ignore", message=r".*TensorFloat-32.*", module="pyannote.*"
    )
    warnings.filterwarnings(
        "ignore", message=r".*degrees of freedom is <= 0.*"
    )


class DiarizationEngine:
    def __init__(self):
        self._pipeline = None
        self._embedder = None

    def _load_embedder(self):  # pragma: no cover
        """ECAPA-TDNN 화자 임베딩 모델 지연 로딩 (싱글톤)."""
        import os
        import torch

        if self._embedder is None:
            _patch_torch_amp_compat()
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier

            savedir = os.environ.get(
                "SPEECHBRAIN_CACHE", "/data/shared/models/speechbrain"
            ) + "/spkrec-ecapa-voxceleb"
            # 명시적 "cuda:0" 대신 "cuda"만 넘기면 speechbrain 내부에서 장치 문자열
            # 파싱에 실패해 "Could not parse CUDA device string" 경고 후 device 0로
            # 폴백한다 — 인덱스까지 명시해 경고 자체를 없앤다.
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            _log(f"loading speaker embedder from {savedir} (device={device})")
            self._embedder = EncoderClassifier.from_hparams(
                source=EMBEDDING_MODEL, savedir=savedir,
                run_opts={"device": device},
            )
        return self._embedder

    def _embed_segment(self, audio_path: str, start: float, end: float):  # pragma: no cover
        """세그먼트 구간을 잘라 화자 임베딩 벡터 추출 (LLD §3.3 confidence proxy)."""
        import torch
        import torchaudio

        _log(f"embedding segment {start:.2f}-{end:.2f}s (duration={end - start:.2f}s)")

        waveform, sr = torchaudio.load(audio_path)
        mono = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
        start_sample = int(start * sr)
        end_sample = min(int(end * sr), mono.shape[0])
        chunk = mono[start_sample:end_sample].unsqueeze(0)

        embedder = self._load_embedder()
        with torch.no_grad():
            emb = embedder.encode_batch(chunk)
        return emb.squeeze().cpu().numpy()

    @staticmethod
    def _confidence_from_embeddings(embeddings: list, speaker_ids: list[str]) -> list[float]:
        """
        LLD §3.3 해결 방안: 동일 화자로 분류된 세그먼트들 간 임베딩 cosine similarity
        평균을 confidence proxy로 사용 (pyannote 3.x가 세그먼트별 confidence 미제공).

        같은 화자의 비교 대상 세그먼트가 없으면(화자당 세그먼트 1개) 비교 불가 —
        기존 동작(1.0, 신뢰)을 유지한다.
        """
        import numpy as np

        n = len(embeddings)
        confidences = [1.0] * n
        for i in range(n):
            same_spk_idx = [
                j for j in range(n) if j != i and speaker_ids[j] == speaker_ids[i]
            ]
            if not same_spk_idx:
                continue
            sims = []
            for j in same_spk_idx:
                a, b = embeddings[i], embeddings[j]
                denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
                sims.append(float(np.dot(a, b)) / denom)
            confidences[i] = sum(sims) / len(sims)
        return confidences

    @staticmethod
    def _force_offline_hf_hub_download():  # pragma: no cover
        """
        HF_HUB_OFFLINE=1이어도 pyannote.audio가 내부적으로 hf_hub_download를
        local_files_only 없이 호출해(세그먼트 서브모델 등 재귀 로딩 경로에서도
        재현됨) 오프라인 캐시를 못 찾고 네트워크 시도 후 실패하는 문제 우회.
        pyannote가 import해 간 hf_hub_download 심볼들에 local_files_only=True를
        강제 주입하는 래퍼로 교체한다(H100은 인터넷 차단 환경이므로 안전).
        """
        import huggingface_hub

        if getattr(huggingface_hub.hf_hub_download, "_offline_patched", False):
            return

        _orig = huggingface_hub.hf_hub_download

        def _patched(*args, **kwargs):
            kwargs["local_files_only"] = True
            return _orig(*args, **kwargs)

        _patched._offline_patched = True
        huggingface_hub.hf_hub_download = _patched

        import pyannote.audio.core.pipeline as _pl_mod
        import pyannote.audio.core.model as _model_mod
        _pl_mod.hf_hub_download = _patched
        _model_mod.hf_hub_download = _patched

    @staticmethod
    def _resolve_local_snapshot_dir(repo_id: str):  # pragma: no cover
        import os
        from pathlib import Path

        clean_repo_id = repo_id.split("@", 1)[0]
        hf_home = Path(os.environ.get("HF_HOME", "/data/shared/models/hf_cache"))
        repo_dir = hf_home / "hub" / f"models--{clean_repo_id.replace('/', '--')}"
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.exists():
            return None

        ref_main = repo_dir / "refs" / "main"
        if ref_main.exists():
            snapshot_dir = snapshots_dir / ref_main.read_text(encoding="utf-8").strip()
            if snapshot_dir.exists():
                return snapshot_dir

        candidates = sorted(
            (path for path in snapshots_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    @classmethod
    def _resolve_local_repo_file(cls, repo_id: str, relative_path: str):  # pragma: no cover
        snapshot_dir = cls._resolve_local_snapshot_dir(repo_id)
        if snapshot_dir is None:
            return None

        target = snapshot_dir / relative_path
        return target if target.exists() else None

    @classmethod
    def _resolve_local_model_asset(cls, repo_id: str):  # pragma: no cover
        for relative_path in ("pytorch_model.bin", "speaker-embedding.onnx"):
            target = cls._resolve_local_repo_file(repo_id, relative_path)
            if target is not None:
                return target
        return None

    @classmethod
    def _offline_pipeline_config(cls, local_config_path: str):  # pragma: no cover
        from pathlib import Path

        import yaml

        def _replace_repo_ids(node):
            if isinstance(node, dict):
                return {key: _replace_repo_ids(value) for key, value in node.items()}
            if isinstance(node, list):
                return [_replace_repo_ids(value) for value in node]
            if isinstance(node, str) and node.startswith("pyannote/"):
                model_asset = cls._resolve_local_model_asset(node)
                if model_asset is None:
                    raise FileNotFoundError(
                        f"Offline model asset for '{node}' not found under HF_HOME. "
                        "Run make download-models first."
                    )
                return str(model_asset)
            return node

        config_path = Path(local_config_path)
        with config_path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        return _replace_repo_ids(config)

    @classmethod
    def _load_local_pipeline(cls, local_config_path: str):  # pragma: no cover
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import yaml
        from pyannote.audio import Pipeline

        cls._force_offline_hf_hub_download()
        rewritten_config = cls._offline_pipeline_config(local_config_path)

        with TemporaryDirectory(prefix="pyannote-offline-") as temp_dir:
            temp_config_path = Path(temp_dir) / "config.yaml"
            with temp_config_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(rewritten_config, handle, sort_keys=False)
            return Pipeline.from_pretrained(str(temp_config_path))

    def _run_model(self, audio_path: str) -> list[SpeakerSegment]:  # pragma: no cover
        """PyAnnote speaker-diarization-3.1 실행. 테스트에서 override."""
        import os
        import torch

        _patch_numpy_compat()
        _suppress_noisy_library_warnings()
        from pyannote.audio import Pipeline

        if self._pipeline is None:
            _log("initializing pyannote pipeline")
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                local_config_path = self._resolve_local_repo_file(
                    DIARIZATION_MODEL, "config.yaml"
                )
                if local_config_path is None:
                    raise FileNotFoundError(
                        f"Offline config for '{DIARIZATION_MODEL}' not found under HF_HOME. "
                        "Run make download-models first."
                    )
                pipeline = self._load_local_pipeline(str(local_config_path))
            else:
                hf_token = os.environ.get("HF_TOKEN", "")
                pipeline = Pipeline.from_pretrained(
                    DIARIZATION_MODEL,
                    use_auth_token=hf_token or None,
                )

            if torch.cuda.is_available():
                _log("moving pyannote pipeline to CUDA")
                pipeline = pipeline.to(torch.device("cuda"))
            self._pipeline = pipeline

        _log(f"running diarization for {audio_path}")
        diarization = self._pipeline(audio_path)

        # (start, end, speaker) 목록 수집
        raw: list[tuple[float, float, str]] = [
            (turn.start, turn.end, spk)
            for turn, _, spk in diarization.itertracks(yield_label=True)
        ]
        _log(f"diarization produced {len(raw)} raw segments")

        _log("computing speaker embeddings for confidence proxy")
        embeddings = [self._embed_segment(audio_path, s, e) for s, e, _ in raw]
        speaker_ids = [spk for _, _, spk in raw]
        confidences = self._confidence_from_embeddings(embeddings, speaker_ids)

        # 다른 화자 세그먼트와 시간 겹침 → overlap=True
        result = []
        for i, (s, e, spk) in enumerate(raw):
            overlap = any(
                spk2 != spk and s < e2 and e > s2
                for j, (s2, e2, spk2) in enumerate(raw)
                if i != j
            )
            result.append(SpeakerSegment(
                start_time=round(s, 6),
                end_time=round(e, 6),
                speaker_local_id=spk,
                confidence=confidences[i],
                overlap=overlap,
            ))

        _log(f"confidence proxy computed for {len(result)} segments")
        return result

    def diarize(self, audio_path: str) -> list[SpeakerSegment]:
        """
        화자 분리 후 필터링:
          - confidence < CONFIDENCE_THRESHOLD → 폐기
          - overlap=True → 폐기

        단일 화자 파일(팟캐스트 1인 진행)은 overlap=False 단일 세그먼트로 정상 처리.
        """
        raw = self._run_model(audio_path)
        filtered = [
            seg for seg in raw
            if seg.confidence >= CONFIDENCE_THRESHOLD and not seg.overlap
        ]
        low_confidence = sum(1 for seg in raw if seg.confidence < CONFIDENCE_THRESHOLD)
        overlapping = sum(1 for seg in raw if seg.overlap)
        both = sum(
            1 for seg in raw
            if seg.confidence < CONFIDENCE_THRESHOLD and seg.overlap
        )
        _log(
            f"filtered {len(raw)} raw segments down to {len(filtered)} usable segments "
            f"(low_confidence={low_confidence}, overlap={overlapping}, both={both})"
        )
        if raw:
            confidences = [seg.confidence for seg in raw]
            _log(
                f"confidence stats: min={min(confidences):.3f} "
                f"max={max(confidences):.3f} "
                f"avg={sum(confidences) / len(confidences):.3f}"
            )
        return filtered
