from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
import re

from pypdf import PdfReader

from .config import HeadingDetectionConfig, RE_DECORATION, RE_PURE_PAGE_NUM, RE_TOC_DOTS
from .models import PdfLine, TextFragment


RE_NUMBERING_ONLY = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[一二三四五六七八九十百零〇]+、|[（(][一二三四五六七八九十百零〇0-9]+[）)])$")


def _width_hint(text: str, font_size: float) -> float:
    normalized = text.replace(" ", "")
    return max(len(normalized), 1) * font_size * 0.55


def _normalize_margin_text(text: str) -> str:
    return " ".join(text.split())


def _is_bold_like(font_name: str | None) -> bool:
    if not font_name:
        return False
    lowered = font_name.lower()
    return any(token in lowered for token in ("bold", "black", "hei", "heiti", "黑体"))


def read_pdf_lines(pdf_path: str, config: HeadingDetectionConfig) -> tuple[list[PdfLine], dict[str, int]]:
    reader = PdfReader(pdf_path)
    line_rows: list[PdfLine] = []
    repeated_margin_candidates: Counter[str] = Counter()
    toc_pages: set[int] = set()

    for page_index, page in enumerate(reader.pages):
        page_number = page_index + 1
        page_width = float(page.mediabox.width)
        page_height = float(page.mediabox.height)
        fragments: list[TextFragment] = []
        zero_origin_fragments: list[TextFragment] = []

        def visitor_text(text, _cm, tm, font_dict, font_size):
            stripped = text.strip()
            if not stripped:
                return
            x = float(tm[4])
            y = float(tm[5])
            font_name = (font_dict or {}).get("/BaseFont")
            fragment = TextFragment(
                text=stripped,
                x=x,
                y=y,
                font_size=float(font_size),
                font_name=str(font_name) if font_name else None,
                width_hint=_width_hint(stripped, float(font_size)),
            )
            if _is_zero_origin_fragment(fragment, config):
                zero_origin_fragments.append(fragment)
            else:
                fragments.append(fragment)

        page.extract_text(visitor_text=visitor_text)
        if not fragments:
            continue

        grouped: dict[float, list[TextFragment]] = defaultdict(list)
        y_keys: list[float] = []
        for fragment in fragments:
            assigned_key = None
            for y_key in y_keys:
                if abs(fragment.y - y_key) <= config.y_tolerance:
                    assigned_key = y_key
                    break
            if assigned_key is None:
                y_keys.append(fragment.y)
                assigned_key = fragment.y
            grouped[assigned_key].append(fragment)

        sorted_keys = sorted(grouped.keys(), reverse=True)
        page_lines: list[PdfLine] = []
        for line_number, y_key in enumerate(sorted_keys, start=1):
            line_fragments = sorted(grouped[y_key], key=lambda item: (round(item.x, 2), item.text))
            text = " ".join(fragment.text for fragment in line_fragments).strip()
            text = " ".join(text.split())
            if not text:
                continue
            x0 = min(fragment.x for fragment in line_fragments)
            width_hint = sum(fragment.width_hint for fragment in line_fragments)
            x1 = max(fragment.x + fragment.width_hint for fragment in line_fragments)
            font_sizes = [fragment.font_size for fragment in line_fragments]
            font_names = tuple(sorted({fragment.font_name or "" for fragment in line_fragments if fragment.font_name}))
            centered_score = 1.0 - min(abs(((x0 + x1) / 2.0) - (page_width / 2.0)) / max(page_width / 2.0, 1.0), 1.0)
            page_lines.append(
                PdfLine(
                    page_number=page_number,
                    line_number=line_number,
                    text=text,
                    fragments=line_fragments,
                    x0=x0,
                    x1=x1,
                    y=y_key,
                    font_size_max=max(font_sizes),
                    font_size_avg=mean(font_sizes),
                    font_names=font_names,
                    width_hint=width_hint,
                    page_width=page_width,
                    page_height=page_height,
                    is_top_margin=line_number <= config.repeated_margin_lines,
                    is_bottom_margin=False,
                    centered_score=centered_score,
                    is_bold_like=any(_is_bold_like(name) for name in font_names),
                )
            )

        if config.enable_orphan_heading_repair and zero_origin_fragments:
            _repair_orphan_heading_lines(page_lines, zero_origin_fragments, body_font_hint=None, config=config)

        total_page_lines = len(page_lines)
        for idx, line in enumerate(page_lines):
            line.is_bottom_margin = idx >= max(total_page_lines - config.repeated_margin_lines, 0)
            line.prev_gap = page_height - line.y if idx == 0 else page_lines[idx - 1].y - line.y
            line.next_gap = line.y if idx == total_page_lines - 1 else line.y - page_lines[idx + 1].y

        if _is_toc_page(page_lines, config):
            toc_pages.add(page_number)

        if config.drop_repeated_headers_footers:
            for line in page_lines:
                if line.is_top_margin or line.is_bottom_margin:
                    normalized = _normalize_margin_text(line.text)
                    if normalized and not RE_PURE_PAGE_NUM.fullmatch(normalized):
                        repeated_margin_candidates[normalized] += 1

        line_rows.extend(page_lines)

    repeated_margin_texts = {text for text, count in repeated_margin_candidates.items() if count >= config.repeated_margin_threshold}

    for line in line_rows:
        if config.drop_toc_pages and line.page_number in toc_pages:
            line.is_noise = True
            line.noise_reasons.append("toc_page")
        if RE_PURE_PAGE_NUM.fullmatch(line.text):
            line.is_noise = True
            line.noise_reasons.append("page_number")
        if RE_DECORATION.fullmatch(line.text):
            line.is_noise = True
            line.noise_reasons.append("decoration")
        if RE_TOC_DOTS.search(line.text):
            line.is_noise = True
            line.noise_reasons.append("toc_entry")
        if config.drop_repeated_headers_footers and _normalize_margin_text(line.text) in repeated_margin_texts:
            line.is_noise = True
            line.noise_reasons.append("repeated_margin")

    metadata = {
        "page_count": len(reader.pages),
        "toc_page_count": len(toc_pages),
        "repeated_margin_count": len(repeated_margin_texts),
    }
    return line_rows, metadata


def estimate_body_font_size(lines: list[PdfLine], config: HeadingDetectionConfig) -> float:
    rounded_sizes = [
        round(line.font_size_max, config.body_font_round_digits)
        for line in lines
        if not line.is_noise and 6.0 <= line.font_size_max <= 20.0
    ]
    if not rounded_sizes:
        return 12.0
    counter = Counter(rounded_sizes)
    body_font, _ = counter.most_common(1)[0]
    return float(body_font)


def _is_toc_page(page_lines: list[PdfLine], config: HeadingDetectionConfig) -> bool:
    if not page_lines:
        return False
    texts = [line.text for line in page_lines]
    if not any(text == "目录" for text in texts):
        return False
    toc_entry_count = sum(1 for text in texts if RE_TOC_DOTS.search(text))
    return toc_entry_count >= config.toc_detection_min_entries


def _is_zero_origin_fragment(fragment: TextFragment, config: HeadingDetectionConfig) -> bool:
    return abs(fragment.x) <= config.zero_origin_epsilon and abs(fragment.y) <= config.zero_origin_epsilon


def _repair_orphan_heading_lines(
    page_lines: list[PdfLine],
    zero_origin_fragments: list[TextFragment],
    body_font_hint: float | None,
    config: HeadingDetectionConfig,
) -> None:
    if not page_lines or not zero_origin_fragments:
        return

    estimated_body_font = body_font_hint if body_font_hint is not None else _estimate_page_body_font(page_lines)
    candidates = [
        fragment
        for fragment in zero_origin_fragments
        if _looks_like_zero_origin_heading_text(fragment, estimated_body_font, config)
    ]
    if not candidates:
        return

    candidates.sort(key=lambda fragment: _zero_origin_heading_priority(fragment), reverse=True)
    used: set[int] = set()
    for index, line in enumerate(page_lines):
        if not _is_numbering_only_line(line, estimated_body_font):
            continue
        next_line = page_lines[index + 1] if index + 1 < len(page_lines) else None
        if next_line is not None and _is_numbering_only_line(next_line, estimated_body_font):
            continue
        if next_line is not None and _looks_like_headingish_line(next_line, estimated_body_font):
            continue
        candidate_idx = _pick_zero_origin_heading_candidate(candidates, used, line, estimated_body_font, config)
        if candidate_idx is None:
            continue
        used.add(candidate_idx)
        _merge_heading_fragment_into_line(line, candidates[candidate_idx], estimated_body_font)


def _estimate_page_body_font(page_lines: list[PdfLine]) -> float:
    if not page_lines:
        return 12.0
    rounded = [round(line.font_size_max, 1) for line in page_lines if 6.0 <= line.font_size_max <= 20.0]
    if not rounded:
        return 12.0
    return float(Counter(rounded).most_common(1)[0][0])


def _is_numbering_only_line(line: PdfLine, body_font_size: float) -> bool:
    text = line.text.strip()
    if len(text) > 12:
        return False
    if not RE_NUMBERING_ONLY.fullmatch(text):
        return False
    return line.font_size_max >= body_font_size


def _looks_like_zero_origin_heading_text(fragment: TextFragment, body_font_size: float, config: HeadingDetectionConfig) -> bool:
    text = fragment.text.strip()
    if len(text) < 2 or len(text) > config.orphan_heading_text_max_length:
        return False
    if text.endswith(("：", ":", "；", ";", "，", ",", "。", ".")):
        return False
    if any(ch.isdigit() for ch in text):
        return False
    if any(token in text for token in config.field_like_keywords):
        return False
    if any(token in text for token in config.engineering_unit_keywords):
        return False
    if config.orphan_heading_requires_bold_like and not _is_bold_like(fragment.font_name):
        return False
    return fragment.font_size >= body_font_size


def _zero_origin_heading_priority(fragment: TextFragment) -> tuple[float, int]:
    return (fragment.font_size, len(fragment.text))


def _pick_zero_origin_heading_candidate(
    candidates: list[TextFragment],
    used: set[int],
    line: PdfLine,
    body_font_size: float,
    config: HeadingDetectionConfig,
) -> int | None:
    available = [idx for idx, fragment in enumerate(candidates) if idx not in used]
    if not available:
        return None
    compatible = [
        idx
        for idx in available
        if candidates[idx].font_size + 0.01 >= min(line.font_size_max, body_font_size)
    ]
    pool = compatible or available
    if len(pool) == 1:
        return pool[0]
    ranked = sorted(pool, key=lambda idx: _zero_origin_heading_priority(candidates[idx]), reverse=True)
    top = candidates[ranked[0]]
    second = candidates[ranked[1]]
    if top.font_size > second.font_size + 0.2:
        return ranked[0]
    if len(top.text) >= len(second.text) + 4:
        return ranked[0]
    return None


def _merge_heading_fragment_into_line(line: PdfLine, fragment: TextFragment, body_font_size: float) -> None:
    line.fragments.append(fragment)
    line.text = f"{line.text.strip()} {fragment.text.strip()}".strip()
    line.x1 = max(line.x1, line.x0 + _width_hint(line.text, max(line.font_size_max, fragment.font_size)))
    line.width_hint = sum(item.width_hint for item in line.fragments)
    line.font_size_max = max(line.font_size_max, fragment.font_size)
    line.font_size_avg = mean(item.font_size for item in line.fragments)
    line.font_names = tuple(sorted({item.font_name or "" for item in line.fragments if item.font_name}))
    line.is_bold_like = any(_is_bold_like(name) for name in line.font_names)
    line.centered_score = line.centered_score


def _looks_like_headingish_line(line: PdfLine, body_font_size: float) -> bool:
    text = line.text.strip()
    if len(text) <= 20 and line.is_bold_like:
        return True
    if line.font_size_max >= body_font_size + 1.0 and len(text) <= 30 and not text.endswith(("：", ":", "。")):
        return True
    return False
