from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Iterable

from .infer import ModelFeatures


@dataclass
class LabeledTitleSample:
    features: ModelFeatures
    label_is_heading: bool
    label_level: int

    def to_dict(self) -> dict[str, object]:
        payload = self.features.to_dict()
        payload.update(
            {
                "label_is_heading": self.label_is_heading,
                "label_level": self.label_level,
            }
        )
        return payload


def load_labeled_samples(jsonl_path: str) -> list[LabeledTitleSample]:
    path = Path(jsonl_path)
    samples: list[LabeledTitleSample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        samples.append(_sample_from_payload(payload))
    return samples


def write_labeled_samples(samples: Iterable[LabeledTitleSample], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(sample.to_dict(), ensure_ascii=False) for sample in samples]
    path.write_text("\n".join(lines), encoding="utf-8")


def split_samples(
    samples: list[LabeledTitleSample],
    train_ratio: float = 0.8,
    seed: int = 42,
    shuffle: bool = True,
) -> tuple[list[LabeledTitleSample], list[LabeledTitleSample]]:
    if not samples:
        return [], []
    ordered = list(samples)
    if shuffle:
        random.Random(seed).shuffle(ordered)
    split_idx = min(max(1, int(len(ordered) * train_ratio)), max(len(ordered) - 1, 1))
    return ordered[:split_idx], ordered[split_idx:]


def _sample_from_payload(payload: dict[str, Any]) -> LabeledTitleSample:
    features = ModelFeatures(
        text=str(payload["text"]),
        pattern=str(payload["pattern"]),
        raw_level_from_regex=int(payload.get("raw_level_from_regex", payload.get("raw_level", 0))),
        page_number=int(payload["page_number"]),
        line_number=int(payload["line_number"]),
        font_size_delta=float(payload.get("font_size_delta", payload.get("font_size_max_delta", 0.0))),
        centered_score=float(payload["centered_score"]),
        prev_gap=float(payload["prev_gap"]),
        next_gap=float(payload["next_gap"]),
        is_bold_like=_coerce_bool(payload["is_bold_like"]),
        x0_ratio=float(payload["x0_ratio"]),
        text_length=int(payload["text_length"]),
        digit_ratio=float(payload["digit_ratio"]),
        has_colon=_coerce_bool(payload["has_colon"]),
    )
    return LabeledTitleSample(
        features=features,
        label_is_heading=_coerce_bool(payload["label_is_heading"]),
        label_level=int(payload["label_level"]),
    )


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)
