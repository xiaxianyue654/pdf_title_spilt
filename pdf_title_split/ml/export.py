from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import HeadingDetectionConfig, RE_HEAVY_DIGITS, RE_LONG_DATE, RE_SENTENCE_END
from ..detector import _collect_drop_reasons, _match_heading_pattern, _score_candidate
from ..models import PdfLine
from ..parser import estimate_body_font_size, read_pdf_lines
from .infer import build_model_features


def export_candidates_for_annotation(
    pdf_path: str,
    output_path: str,
    config: HeadingDetectionConfig | None = None,
) -> int:
    detection_config = config or HeadingDetectionConfig()
    lines, _metadata = read_pdf_lines(pdf_path, detection_config)
    body_font_size = estimate_body_font_size(lines, detection_config)
    rows: list[dict[str, Any]] = []

    for idx, line in enumerate(lines):
        if line.is_noise:
            continue

        prev_line = lines[idx - 1] if idx > 0 else None
        next_line = lines[idx + 1] if idx + 1 < len(lines) else None
        match = _match_heading_pattern(line, body_font_size, detection_config)

        if match is not None:
            rule_score, reasons = _score_candidate(line, match, prev_line, next_line, body_font_size, detection_config)
            drop_reasons = _collect_drop_reasons(line, match, prev_line, next_line, body_font_size, detection_config)
            base_row = _base_row_from_match(line, match, body_font_size)
            base_row.update(
                {
                    "matched_pattern": match.pattern,
                    "matched_raw_level": match.raw_level,
                    "rule_score": round(rule_score, 4),
                    "rule_passed": rule_score >= detection_config.heading_score_threshold,
                    "rule_reasons": reasons,
                    "drop_reasons": drop_reasons,
                    "is_suspected_heading": False,
                    "suspect_reasons": [],
                }
            )
            rows.append(
                {
                    **base_row,
                    "stage": "matched",
                    "suggested_label_is_heading": False,
                    "suggested_label_level": 0,
                    "label_is_heading": None,
                    "label_level": None,
                }
            )
            if drop_reasons:
                rows.append(
                    {
                        **base_row,
                        "stage": "hard_dropped",
                        "suggested_label_is_heading": _suggest_heading_from_rule(rule_score, False),
                        "suggested_label_level": _suggest_level(match.raw_level, rule_score, False),
                        "label_is_heading": None,
                        "label_level": None,
                    }
                )
            else:
                rows.append(
                    {
                        **base_row,
                        "stage": "final_candidate",
                        "suggested_label_is_heading": _suggest_heading_from_rule(rule_score, True),
                        "suggested_label_level": _suggest_level(match.raw_level, rule_score, True),
                        "label_is_heading": None,
                        "label_level": None,
                    }
                )
            continue

        suspect_reasons = _collect_suspect_reasons(line, body_font_size, detection_config)
        if not suspect_reasons:
            continue
        rows.append(
            {
                **_base_row_from_line(line, body_font_size),
                "stage": "suspected_heading",
                "matched_pattern": None,
                "matched_raw_level": None,
                "rule_score": None,
                "rule_passed": False,
                "rule_reasons": [],
                "drop_reasons": [],
                "is_suspected_heading": True,
                "suspect_reasons": suspect_reasons,
                "suggested_label_is_heading": True,
                "suggested_label_level": _suggest_level_from_layout(line, body_font_size, detection_config),
                "label_is_heading": None,
                "label_level": None,
            }
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )
    return len(rows)


def _base_row_from_match(line: PdfLine, match: Any, body_font_size: float) -> dict[str, Any]:
    features = build_model_features(line, match.pattern, match.raw_level, body_font_size)
    return {
        **features.to_dict(),
        "numbering": match.numbering,
        "title": match.title,
        "raw_level": match.raw_level,
    }


def _base_row_from_line(line: PdfLine, body_font_size: float) -> dict[str, Any]:
    features = build_model_features(line, "suspected", 0, body_font_size)
    return {
        **features.to_dict(),
        "numbering": None,
        "title": line.text,
        "raw_level": 0,
    }


def _collect_suspect_reasons(line: PdfLine, body_font_size: float, config: HeadingDetectionConfig) -> list[str]:
    text = line.text.strip()
    reasons: list[str] = []
    if len(text) < 2 or len(text) > 40:
        return reasons
    if RE_SENTENCE_END.search(text):
        return reasons
    if RE_LONG_DATE.search(text) or RE_HEAVY_DIGITS.search(text):
        return reasons
    if _contains_any(text, config.engineering_unit_keywords):
        return reasons
    if _looks_like_field_content(text, config):
        return reasons
    if _digit_ratio(text) >= 0.35:
        return reasons

    if line.centered_score >= 1.0 - config.centered_tolerance_ratio and line.font_size_max >= body_font_size + config.large_font_delta:
        reasons.append("centered_large_font")
    if line.font_size_max >= body_font_size + config.very_large_font_delta and line.prev_gap >= body_font_size * 1.2 and line.next_gap >= body_font_size * 1.1:
        reasons.append("large_font_with_spacing")
    if line.is_bold_like and len(text) <= 24:
        reasons.append("bold_like_short_line")
    if len(text) <= 18 and "：" not in text and ":" not in text and not _looks_like_narrative(text, config):
        reasons.append("short_phrase_like_heading")

    return reasons


def _suggest_heading_from_rule(rule_score: float, not_dropped: bool) -> bool:
    if not_dropped and rule_score >= 0.60:
        return True
    return rule_score >= 0.78


def _suggest_level(raw_level: int, rule_score: float, not_dropped: bool) -> int:
    if _suggest_heading_from_rule(rule_score, not_dropped):
        return raw_level
    return 0


def _suggest_level_from_layout(line: PdfLine, body_font_size: float, config: HeadingDetectionConfig) -> int:
    if line.centered_score >= 1.0 - config.centered_tolerance_ratio and line.font_size_max >= body_font_size + config.very_large_font_delta:
        return 2
    if line.is_bold_like and line.font_size_max >= body_font_size + config.large_font_delta:
        return 2
    return 3


def _looks_like_field_content(text: str, config: HeadingDetectionConfig) -> bool:
    if ("：" in text or ":" in text) and len(text.split("：")[-1].split(":")[-1].strip()) > 2:
        return True
    return _contains_any(text, config.field_like_keywords)


def _looks_like_narrative(text: str, config: HeadingDetectionConfig) -> bool:
    return _contains_any(text, config.narrative_keywords)


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digit_like = sum(1 for ch in text if ch.isdigit() or ch in ".-/%")
    return digit_like / len(text)
