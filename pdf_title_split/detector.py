from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from typing import Iterable

from .config import (
    HeadingDetectionConfig,
    RE_ALNUM_CODE,
    RE_APPENDIX,
    RE_ATTACHMENT,
    RE_ATTACHED_TABLE,
    RE_CHAPTER,
    RE_CN_LIST,
    RE_CN_PAREN,
    RE_DECIMAL,
    RE_DECIMAL_TIGHT,
    RE_HEAVY_DIGITS,
    RE_LONG_DATE,
    RE_PART,
    RE_SECTION,
    RE_SENTENCE_END,
)
from .models import ExtractionResult, HeadingCandidate, PdfLine, TitleNode
from .parser import estimate_body_font_size, read_pdf_lines


@dataclass
class PatternMatch:
    title: str
    numbering: str | None
    pattern: str
    raw_level: int
    base_score: float
    reasons: list[str]


def extract_title_tree(pdf_path: str, config: HeadingDetectionConfig | None = None) -> ExtractionResult:
    detection_config = config or HeadingDetectionConfig()
    lines, metadata = read_pdf_lines(pdf_path, detection_config)
    body_font_size = estimate_body_font_size(lines, detection_config)
    candidates = detect_heading_candidates(lines, body_font_size, detection_config)
    warnings: list[str] = []
    nodes = build_title_tree(candidates, lines, warnings)
    return ExtractionResult(
        title_tree=nodes,
        candidates=candidates,
        body_font_size=body_font_size,
        warnings=warnings,
        metadata=metadata,
    )


def detect_heading_candidates(
    lines: list[PdfLine],
    body_font_size: float,
    config: HeadingDetectionConfig,
) -> list[HeadingCandidate]:
    candidates: list[HeadingCandidate] = []
    for idx, line in enumerate(lines):
        if line.is_noise:
            continue
        prev_line = lines[idx - 1] if idx > 0 else None
        next_line = lines[idx + 1] if idx + 1 < len(lines) else None
        match = _match_heading_pattern(line, body_font_size, config)
        if match is None:
            continue
        if _should_drop_match(line, match, prev_line, next_line, body_font_size, config):
            continue
        score, reasons = _score_candidate(line, match, prev_line, next_line, body_font_size, config)
        if score < config.heading_score_threshold:
            continue
        candidates.append(
            HeadingCandidate(
                line=line,
                title=match.title,
                numbering=match.numbering,
                pattern=match.pattern,
                raw_level=match.raw_level,
                score=min(score, 1.0),
                reasons=reasons,
            )
        )
    return _deduplicate_candidates(candidates)


def build_title_tree(
    candidates: list[HeadingCandidate],
    lines: list[PdfLine],
    warnings: list[str],
) -> list[TitleNode]:
    page_line_counts = _page_line_counts(lines)
    nodes: list[TitleNode] = []
    stack: list[TitleNode] = []
    id_sequence = count(1)

    for candidate in candidates:
        node = TitleNode(
            id=f"node-{next(id_sequence)}",
            title=candidate.title,
            level=max(candidate.raw_level, 1),
            numbering=candidate.numbering,
            page_start=candidate.line.page_number,
            line_start=candidate.line.line_number,
            page_end_hint=None,
            line_end_hint=None,
            score=candidate.score,
            pattern=candidate.pattern,
        )

        while stack and stack[-1].level >= node.level:
            stack.pop()
        if stack and node.level > stack[-1].level + 1:
            warnings.append(
                f"Level jump on page {node.page_start} line {node.line_start}: "
                f"{stack[-1].level} -> {node.level}, clamped to {stack[-1].level + 1}."
            )
            node.level = stack[-1].level + 1

        if stack:
            stack[-1].children.append(node)
        else:
            nodes.append(node)
        stack.append(node)

    flat_nodes = list(_walk_nodes(nodes))
    for idx, node in enumerate(flat_nodes):
        next_peer = next((later for later in flat_nodes[idx + 1 :] if later.level <= node.level), None)
        if next_peer is None:
            node.page_end_hint = max(page_line_counts)
            node.line_end_hint = page_line_counts[node.page_end_hint]
            continue
        if next_peer.page_start == node.page_start:
            node.page_end_hint = node.page_start
            node.line_end_hint = max(next_peer.line_start - 1, node.line_start)
        else:
            node.page_end_hint = next_peer.page_start - 1
            node.line_end_hint = page_line_counts.get(node.page_end_hint)
    return nodes


def _match_heading_pattern(line: PdfLine, body_font_size: float, config: HeadingDetectionConfig) -> PatternMatch | None:
    text = line.text.strip()
    if len(text) < config.min_title_length or len(text) > config.max_title_length:
        return None

    for regex, pattern, raw_level, score in (
        (RE_CHAPTER, "chapter", 1, 0.55),
        (RE_PART, "part", 2, 0.52),
        (RE_APPENDIX, "appendix", 2, 0.48),
        (RE_ATTACHMENT, "attachment", 2, 0.46),
        (RE_ATTACHED_TABLE, "attached_table", 3, 0.43),
    ):
        matched = regex.match(text)
        if matched:
            numbering = matched.group(1)
            suffix = matched.group(2) if matched.lastindex and matched.lastindex >= 2 else ""
            title = _clean_title(suffix or text, text)
            return PatternMatch(title=title, numbering=numbering, pattern=pattern, raw_level=raw_level, base_score=score, reasons=[pattern])

    matched = RE_DECIMAL.match(text) or RE_DECIMAL_TIGHT.match(text)
    if matched:
        numbering = matched.group(1)
        depth = numbering.count(".") + 1
        title = _clean_title(matched.group(2), text)
        return PatternMatch(title=title, numbering=numbering, pattern="decimal", raw_level=depth + 1, base_score=0.42, reasons=["decimal"])

    matched = RE_SECTION.match(text)
    if matched:
        numbering = matched.group(1)
        title = _clean_title(matched.group(2), text)
        return PatternMatch(title=title, numbering=numbering, pattern="section", raw_level=2, base_score=0.40, reasons=["section"])

    matched = RE_CN_LIST.match(text)
    if matched:
        numbering = matched.group(1)
        title = _clean_title(matched.group(2), text)
        return PatternMatch(title=title, numbering=numbering, pattern="cn_list", raw_level=3, base_score=0.37, reasons=["cn_list"])

    matched = RE_CN_PAREN.match(text)
    if matched:
        numbering = matched.group(1)
        title = _clean_title(matched.group(2), text)
        return PatternMatch(title=title, numbering=numbering, pattern="cn_paren", raw_level=4, base_score=0.35, reasons=["cn_paren"])

    if (
        line.font_size_max >= body_font_size + config.very_large_font_delta
        and line.centered_score >= 1.0 - config.centered_tolerance_ratio
        and len(text) <= 30
        and not RE_HEAVY_DIGITS.search(text)
    ):
        return PatternMatch(
            title=text,
            numbering=None,
            pattern="unstyled_centered",
            raw_level=2,
            base_score=0.32,
            reasons=["unstyled_centered"],
        )
    return None


def _score_candidate(
    line: PdfLine,
    match: PatternMatch,
    prev_line: PdfLine | None,
    next_line: PdfLine | None,
    body_font_size: float,
    config: HeadingDetectionConfig,
) -> tuple[float, list[str]]:
    score = match.base_score
    reasons = list(match.reasons)
    title = match.title

    has_field_keyword = _contains_any(title, config.field_like_keywords)
    has_narrative_keyword = _contains_any(title, config.narrative_keywords)
    has_heading_hint = _contains_any(title, config.heading_hint_keywords)
    has_engineering_unit = _contains_any(title, config.engineering_unit_keywords)

    if line.font_size_max >= body_font_size + config.very_large_font_delta:
        score += 0.20
        reasons.append("very_large_font")
    elif line.font_size_max >= body_font_size + config.large_font_delta:
        score += 0.10
        reasons.append("large_font")

    if line.is_bold_like:
        score += 0.08
        reasons.append("bold_like")

    if 4 <= len(title) <= 18 and "：" not in title and ":" not in title and "。" not in title:
        score += 0.08
        reasons.append("compact_length")
    elif len(title) > 28:
        score -= 0.12
        reasons.append("too_long")
    elif len(title) <= 1:
        score -= 0.25
        reasons.append("too_short")

    if line.prev_gap >= body_font_size * 1.2 and line.next_gap >= body_font_size * 1.1:
        score += 0.08
        reasons.append("surrounded_by_space")
    else:
        if line.prev_gap >= body_font_size * 1.2:
            score += 0.04
            reasons.append("leading_space")
        if line.next_gap >= body_font_size * 1.1:
            score += 0.04
            reasons.append("trailing_space")

    if line.centered_score >= 1.0 - config.centered_tolerance_ratio:
        score += 0.08
        reasons.append("centered")

    if line.x0 <= 120:
        score += 0.03
        reasons.append("left_aligned_heading_zone")

    if next_line and _looks_like_body_line(next_line, line, match):
        score += 0.05
        reasons.append("followed_by_body")
    if prev_line and _looks_like_body_line(prev_line, line, match):
        score -= 0.08
        reasons.append("preceded_by_body")

    if prev_line and prev_line.page_number != line.page_number:
        score += 0.02
        reasons.append("page_start_transition")

    if RE_SENTENCE_END.search(title) and match.pattern not in {"attachment", "chapter", "part", "appendix", "attached_table"}:
        score -= 0.16
        reasons.append("sentence_punctuation")

    if "：" in title or ":" in title:
        score -= 0.15
        reasons.append("contains_colon")

    if has_field_keyword:
        score -= 0.24
        reasons.append("field_keyword")
    if has_narrative_keyword:
        score -= 0.16
        reasons.append("narrative_keyword")
    if has_heading_hint and match.pattern in {"decimal", "section"} and 2 <= len(title) <= 24:
        score += 0.10
        reasons.append("heading_hint")

    if RE_HEAVY_DIGITS.search(title):
        score -= 0.12 if match.pattern != "unstyled_centered" else 0.20
        reasons.append("digit_heavy")
    if _digit_ratio(title) >= 0.45:
        score -= 0.18
        reasons.append("digit_ratio")
    if RE_LONG_DATE.search(title):
        score -= 0.16
        reasons.append("date_like")
    if has_engineering_unit:
        score -= 0.18
        reasons.append("engineering_unit")

    if RE_ALNUM_CODE.fullmatch(line.text):
        score -= 0.30
        reasons.append("alnum_code")

    if match.pattern == "unstyled_centered":
        if next_line and RE_ALNUM_CODE.fullmatch(next_line.text):
            score -= 0.22
            reasons.append("followed_by_code")
        if prev_line and prev_line.font_size_max >= line.font_size_max and prev_line.centered_score > line.centered_score - 0.05:
            score -= 0.10
            reasons.append("subtitle_after_heading")

    return score, reasons


def _looks_like_body_line(next_line: PdfLine, current_line: PdfLine, match: PatternMatch) -> bool:
    if next_line.is_noise:
        return False
    if next_line.page_number != current_line.page_number:
        return True
    if len(next_line.text) < 3:
        return False
    if "：" in next_line.text or ":" in next_line.text:
        return True
    if abs(next_line.x0 - current_line.x0) <= 18 and len(next_line.text) > 10:
        return True
    if next_line.font_size_max <= current_line.font_size_max + 0.2:
        return True
    return match.pattern in {"chapter", "part"} and next_line.x0 > current_line.x0


def _should_drop_match(
    line: PdfLine,
    match: PatternMatch,
    prev_line: PdfLine | None,
    next_line: PdfLine | None,
    body_font_size: float,
    config: HeadingDetectionConfig,
) -> bool:
    title = match.title
    if len(title) <= 1 or title in {"如有", "无", "/"}:
        return True

    if match.pattern == "unstyled_centered":
        if line.page_number <= 2:
            return True
        if title.startswith(("（", "(")) or "提示" in title:
            return True
        if prev_line and prev_line.page_number == line.page_number and prev_line.centered_score >= 0.9:
            return True
        if next_line and RE_ALNUM_CODE.fullmatch(next_line.text):
            return True
        return False

    has_field_keyword = _contains_any(title, config.field_like_keywords)
    has_narrative_keyword = _contains_any(title, config.narrative_keywords)
    has_engineering_unit = _contains_any(title, config.engineering_unit_keywords)

    if match.pattern in {"decimal", "section"}:
        if has_field_keyword or has_narrative_keyword:
            return True
        if ("：" in title or ":" in title) and len(title.split("：")[-1].split(":")[-1].strip()) > 2:
            return True
        if title.endswith(("为", "和", "及", "的", "、")):
            return True
        if not _contains_cjk(title) and _digit_ratio(title) > 0.30:
            return True
        if _looks_like_location_fragment(title):
            return True
        if title.startswith(("（", "(", "☐", "□", "/")):
            return True
        if title.endswith(("的", "及", "和", "、")) and match.pattern not in {"chapter", "part"}:
            return True
        if len(title) > 24 and not line.is_bold_like and line.centered_score < 0.88:
            return True
        if title.count(" ") >= 5 and len(title) > 16 and not line.is_bold_like:
            return True
        if len((match.numbering or "").split(".")) >= 3 and line.font_size_max < body_font_size + config.decimal_deep_level_min_font_delta:
            return True
        if next_line and next_line.page_number == line.page_number and next_line.text.startswith("-"):
            return True
        if RE_LONG_DATE.search(title) or RE_HEAVY_DIGITS.search(title):
            return True
        if has_engineering_unit:
            return True

    if match.pattern in {"cn_list", "cn_paren"}:
        if len(title) > 22 and not line.is_bold_like:
            return True
        if _digit_ratio(title) > 0.35:
            return True

    if RE_DECIMAL.match(title) or RE_SECTION.match(title):
        return True

    return False


def _clean_title(title: str, fallback: str) -> str:
    cleaned = " ".join(title.split()).strip(" -:：")
    return cleaned or fallback


def _contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def _looks_like_location_fragment(text: str) -> bool:
    place_markers = ("省", "市", "县", "区", "镇", "乡", "路", "大道")
    marker_hits = sum(1 for marker in place_markers if marker in text)
    return marker_hits >= 2 and len(text) >= 8


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digit_like = sum(1 for ch in text if ch.isdigit() or ch in ".-/%")
    return digit_like / len(text)


def _deduplicate_candidates(candidates: list[HeadingCandidate]) -> list[HeadingCandidate]:
    seen: dict[tuple[int, int, str], HeadingCandidate] = {}
    for candidate in candidates:
        key = (candidate.line.page_number, candidate.line.line_number, candidate.title)
        existing = seen.get(key)
        if existing is None or existing.score < candidate.score:
            seen[key] = candidate
    return sorted(
        seen.values(),
        key=lambda item: (item.line.page_number, item.line.line_number, item.raw_level, item.title),
    )


def _page_line_counts(lines: list[PdfLine]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for line in lines:
        counts[line.page_number] = max(counts.get(line.page_number, 0), line.line_number)
    return counts


def _walk_nodes(nodes: Iterable[TitleNode]) -> Iterable[TitleNode]:
    for node in nodes:
        yield node
        yield from _walk_nodes(node.children)
