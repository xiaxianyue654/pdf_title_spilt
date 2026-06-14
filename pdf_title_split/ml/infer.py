from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol

from ..models import PdfLine
from .model import FeatureNormalizer, MAX_LEVEL, build_feature_vector, build_pattern_id


@dataclass
class ModelFeatures:
    text: str
    pattern: str
    raw_level_from_regex: int
    page_number: int
    line_number: int
    font_size_delta: float
    centered_score: float
    prev_gap: float
    next_gap: float
    is_bold_like: bool
    x0_ratio: float
    text_length: int
    digit_ratio: float
    has_colon: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "pattern": self.pattern,
            "raw_level_from_regex": self.raw_level_from_regex,
            "page_number": self.page_number,
            "line_number": self.line_number,
            "font_size_delta": round(self.font_size_delta, 4),
            "centered_score": round(self.centered_score, 4),
            "prev_gap": round(self.prev_gap, 4),
            "next_gap": round(self.next_gap, 4),
            "is_bold_like": self.is_bold_like,
            "x0_ratio": round(self.x0_ratio, 4),
            "text_length": self.text_length,
            "digit_ratio": round(self.digit_ratio, 4),
            "has_colon": self.has_colon,
        }


@dataclass
class ModelPrediction:
    is_heading_prob: float
    predicted_level: int
    level_confidence: float


class TitleClassifier(Protocol):
    def predict(self, features: ModelFeatures) -> ModelPrediction:
        ...


def build_model_features(line: PdfLine, pattern: str, raw_level_from_regex: int, body_font_size: float) -> ModelFeatures:
    text = line.text
    return ModelFeatures(
        text=text,
        pattern=pattern,
        raw_level_from_regex=raw_level_from_regex,
        page_number=line.page_number,
        line_number=line.line_number,
        font_size_delta=line.font_size_max - body_font_size,
        centered_score=line.centered_score,
        prev_gap=line.prev_gap,
        next_gap=line.next_gap,
        is_bold_like=line.is_bold_like,
        x0_ratio=(line.x0 / line.page_width) if line.page_width else 0.0,
        text_length=len(text),
        digit_ratio=_digit_ratio(text),
        has_colon=("：" in text or ":" in text),
    )


def load_title_classifier(model_dir: str) -> TitleClassifier:
    path = Path(model_dir)
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    backend = metadata.get("backend", "transformers")
    if backend == "mock":
        return DirectoryMockClassifier(metadata)
    return TransformerTitleClassifier(path, metadata)


class DirectoryMockClassifier:
    def __init__(self, metadata: dict[str, Any]) -> None:
        self.default_heading_prob = float(metadata.get("default_heading_prob", 0.9))
        self.default_level = int(metadata.get("default_level", 2))
        self.default_level_confidence = float(metadata.get("default_level_confidence", 0.9))
        self.rules = metadata.get("rules", [])

    def predict(self, features: ModelFeatures) -> ModelPrediction:
        for rule in self.rules:
            keyword = rule.get("keyword")
            if keyword and keyword in features.text:
                return ModelPrediction(
                    is_heading_prob=float(rule.get("is_heading_prob", self.default_heading_prob)),
                    predicted_level=int(rule.get("predicted_level", self.default_level)),
                    level_confidence=float(rule.get("level_confidence", self.default_level_confidence)),
                )
        return ModelPrediction(
            is_heading_prob=self.default_heading_prob,
            predicted_level=self.default_level,
            level_confidence=self.default_level_confidence,
        )


class TransformerTitleClassifier:
    def __init__(self, model_dir: Path, metadata: dict[str, Any]) -> None:
        self.model_dir = model_dir
        self.metadata = metadata
        try:
            import torch  # type: ignore
            from transformers import AutoModel, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Transformer inference requires 'torch' and 'transformers'. "
                "Install them before enabling the ML classifier."
            ) from exc

        self._torch = torch
        self._device = self._resolve_device(metadata)
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._encoder = AutoModel.from_pretrained(str(model_dir))
        self._encoder.to(self._device)
        self._encoder.eval()
        self._classifier_state = self._load_classifier_head(model_dir)
        self._normalizer = FeatureNormalizer.from_dict(metadata["feature_normalizer"])
        self._max_length = int(metadata.get("max_length", 128))

    def predict(self, features: ModelFeatures) -> ModelPrediction:
        tokens = self._tokenizer(
            features.text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self._max_length,
        )
        tokens = {key: value.to(self._device) for key, value in tokens.items()}
        numeric_values = self._normalizer.normalize(build_feature_vector(features))
        numeric_tensor = self._torch.tensor([numeric_values], dtype=self._torch.float32, device=self._device)
        pattern_tensor = self._torch.tensor([build_pattern_id(features.pattern)], dtype=self._torch.long, device=self._device)
        raw_level_tensor = self._torch.tensor([max(0, min(int(features.raw_level_from_regex), MAX_LEVEL))], dtype=self._torch.long, device=self._device)

        with self._torch.no_grad():
            outputs = self._encoder(**tokens)
            pooled = outputs.last_hidden_state[:, 0, :]
            combined = self._encode_combined_features(pooled, numeric_tensor, pattern_tensor, raw_level_tensor)
            hidden = self._torch.relu(combined @ self._classifier_state["fusion_weight"] + self._classifier_state["fusion_bias"])
            heading_logits = hidden @ self._classifier_state["heading_weight"] + self._classifier_state["heading_bias"]
            level_logits = hidden @ self._classifier_state["level_weight"] + self._classifier_state["level_bias"]
            heading_prob = float(self._torch.sigmoid(heading_logits).item())
            level_probs = self._torch.softmax(level_logits, dim=-1)
            level_confidence, level_idx = self._torch.max(level_probs, dim=-1)

        return ModelPrediction(
            is_heading_prob=heading_prob,
            predicted_level=int(level_idx.item()),
            level_confidence=float(level_confidence.item()),
        )

    def _encode_combined_features(self, pooled: Any, numeric_tensor: Any, pattern_tensor: Any, raw_level_tensor: Any) -> Any:
        pattern_embedding = self._classifier_state["pattern_embedding"][pattern_tensor]
        raw_level_embedding = self._classifier_state["raw_level_embedding"][raw_level_tensor]
        return self._torch.cat([pooled, numeric_tensor, pattern_embedding, raw_level_embedding], dim=-1)

    def _load_classifier_head(self, model_dir: Path) -> dict[str, Any]:
        head_path = model_dir / "classifier_head.pt"
        if not head_path.exists():
            raise FileNotFoundError(f"Classifier head not found: {head_path}")
        return self._torch.load(head_path, map_location=self._device)

    def _resolve_device(self, metadata: dict[str, Any]) -> str:
        requested = str(metadata.get("device", "cpu"))
        if requested.startswith("cuda") and not self._torch.cuda.is_available():
            return "cpu"
        return requested


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digit_like = sum(1 for ch in text if ch.isdigit() or ch in ".-/%")
    return digit_like / len(text)
