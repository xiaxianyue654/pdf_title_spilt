from __future__ import annotations

from dataclasses import dataclass
from typing import Any


PATTERN_VOCAB = {
    "unknown": 0,
    "chapter": 1,
    "part": 2,
    "appendix": 3,
    "attachment": 4,
    "attached_table": 5,
    "decimal": 6,
    "section": 7,
    "cn_list": 8,
    "cn_paren": 9,
    "unstyled_centered": 10,
    "suspected": 11,
}

FEATURE_DIM = 9
MAX_LEVEL = 5


@dataclass(frozen=True)
class FeatureNormalizer:
    means: tuple[float, ...]
    stds: tuple[float, ...]

    def normalize(self, values: list[float]) -> list[float]:
        normalized: list[float] = []
        for value, mean, std in zip(values, self.means, self.stds):
            normalized.append((value - mean) / std if std > 1e-6 else value - mean)
        return normalized

    def to_dict(self) -> dict[str, list[float]]:
        return {"means": list(self.means), "stds": list(self.stds)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureNormalizer":
        return cls(
            means=tuple(float(value) for value in payload["means"]),
            stds=tuple(float(value) for value in payload["stds"]),
        )


def build_feature_vector(features: Any) -> list[float]:
    return [
        float(features.font_size_delta),
        float(features.centered_score),
        float(features.prev_gap),
        float(features.next_gap),
        1.0 if features.is_bold_like else 0.0,
        float(features.x0_ratio),
        float(features.text_length),
        float(features.digit_ratio),
        1.0 if features.has_colon else 0.0,
    ]


def build_pattern_id(pattern: str) -> int:
    return PATTERN_VOCAB.get(pattern, PATTERN_VOCAB["unknown"])


def compute_normalizer(samples: list[Any]) -> FeatureNormalizer:
    if not samples:
        return FeatureNormalizer(means=(0.0,) * FEATURE_DIM, stds=(1.0,) * FEATURE_DIM)

    columns = list(zip(*(build_feature_vector(sample.features) for sample in samples)))
    means: list[float] = []
    stds: list[float] = []
    for values in columns:
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = variance ** 0.5
        means.append(mean)
        stds.append(std if std > 1e-6 else 1.0)
    return FeatureNormalizer(means=tuple(means), stds=tuple(stds))


def require_training_dependencies() -> tuple[Any, Any]:
    try:
        import torch  # type: ignore
        import transformers  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Training the ML classifier requires 'torch' and 'transformers'. "
            "Install them before running pdf_title_split.ml.train."
        ) from exc
    return torch, transformers
