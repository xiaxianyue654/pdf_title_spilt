from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TextFragment:
    text: str
    x: float
    y: float
    font_size: float
    font_name: str | None
    width_hint: float


@dataclass
class PdfLine:
    page_number: int
    line_number: int
    text: str
    fragments: list[TextFragment]
    x0: float
    x1: float
    y: float
    font_size_max: float
    font_size_avg: float
    font_names: tuple[str, ...]
    width_hint: float
    page_width: float
    page_height: float
    is_top_margin: bool = False
    is_bottom_margin: bool = False
    prev_gap: float = 0.0
    next_gap: float = 0.0
    centered_score: float = 0.0
    is_bold_like: bool = False
    is_noise: bool = False
    noise_reasons: list[str] = field(default_factory=list)

    @property
    def text_length(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "line_number": self.line_number,
            "text": self.text,
            "x0": round(self.x0, 2),
            "x1": round(self.x1, 2),
            "y": round(self.y, 2),
            "font_size_max": round(self.font_size_max, 2),
            "font_size_avg": round(self.font_size_avg, 2),
            "font_names": list(self.font_names),
            "width_hint": round(self.width_hint, 2),
            "page_width": round(self.page_width, 2),
            "page_height": round(self.page_height, 2),
            "is_top_margin": self.is_top_margin,
            "is_bottom_margin": self.is_bottom_margin,
            "prev_gap": round(self.prev_gap, 2),
            "next_gap": round(self.next_gap, 2),
            "centered_score": round(self.centered_score, 3),
            "is_bold_like": self.is_bold_like,
            "is_noise": self.is_noise,
            "noise_reasons": list(self.noise_reasons),
        }


@dataclass
class HeadingCandidate:
    line: PdfLine
    title: str
    numbering: str | None
    pattern: str
    raw_level: int
    score: float
    reasons: list[str]
    final_level: int | None = None
    model_heading_score: float | None = None
    model_level: int | None = None
    model_level_score: float | None = None
    decision_source: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "title": self.title,
            "numbering": self.numbering,
            "pattern": self.pattern,
            "raw_level": self.raw_level,
            "final_level": self.final_level,
            "score": round(self.score, 3),
            "reasons": list(self.reasons),
            "model_heading_score": None if self.model_heading_score is None else round(self.model_heading_score, 3),
            "model_level": self.model_level,
            "model_level_score": None if self.model_level_score is None else round(self.model_level_score, 3),
            "decision_source": self.decision_source,
        }
        payload.update(self.line.to_dict())
        return payload


@dataclass
class TitleNode:
    id: str
    title: str
    level: int
    numbering: str | None
    page_start: int
    line_start: int
    page_end_hint: int | None
    line_end_hint: int | None
    score: float
    pattern: str
    model_heading_score: float | None = None
    model_level: int | None = None
    model_level_score: float | None = None
    decision_source: str = "rule"
    children: list["TitleNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "numbering": self.numbering,
            "page_start": self.page_start,
            "line_start": self.line_start,
            "page_end_hint": self.page_end_hint,
            "line_end_hint": self.line_end_hint,
            "score": round(self.score, 3),
            "pattern": self.pattern,
            "model_heading_score": None if self.model_heading_score is None else round(self.model_heading_score, 3),
            "model_level": self.model_level,
            "model_level_score": None if self.model_level_score is None else round(self.model_level_score, 3),
            "decision_source": self.decision_source,
            "children": [child.to_dict() for child in self.children],
        }


@dataclass
class ExtractionResult:
    title_tree: list[TitleNode]
    candidates: list[HeadingCandidate]
    body_font_size: float
    warnings: list[str]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_font_size": round(self.body_font_size, 2),
            "warnings": list(self.warnings),
            "metadata": self.metadata,
            "title_tree": [node.to_dict() for node in self.title_tree],
        }
