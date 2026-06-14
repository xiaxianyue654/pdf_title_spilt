from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class HeadingDetectionConfig:
    y_tolerance: float = 2.5
    zero_origin_epsilon: float = 1.0
    body_font_round_digits: int = 1
    repeated_margin_lines: int = 3
    repeated_margin_threshold: int = 3
    heading_score_threshold: float = 0.70
    large_font_delta: float = 1.0
    very_large_font_delta: float = 2.0
    centered_tolerance_ratio: float = 0.18
    toc_detection_min_entries: int = 3
    max_title_length: int = 60
    min_title_length: int = 2
    enable_orphan_heading_repair: bool = True
    orphan_heading_text_max_length: int = 20
    orphan_heading_requires_bold_like: bool = True
    drop_toc_pages: bool = True
    drop_repeated_headers_footers: bool = True
    decimal_deep_level_min_font_delta: float = 0.6
    enable_ml_classifier: bool = False
    model_dir: str | None = None
    ml_heading_threshold: float = 0.60
    ml_level_confidence_threshold: float = 0.45
    ml_fallback_to_rules: bool = True
    field_like_keywords: tuple[str, ...] = (
        "地址",
        "地 址",
        "电话",
        "联系人",
        "邮编",
        "招标人",
        "项目业主",
        "资金来源",
        "项目出资比例",
        "招标方式",
        "评标办法",
        "开标地点",
        "获取方式",
        "其他要求",
        "出资比例",
        "合同估算价",
        "计划工期",
        "项目类别",
        "建筑面积",
        "签约合同价",
    )
    narrative_keywords: tuple[str, ...] = (
        "应当",
        "不得",
        "可以",
        "按照",
        "根据",
        "如下",
        "具体内容详见",
        "见附录",
        "见招标公告",
        "投标人应",
        "本项目",
    )
    heading_hint_keywords: tuple[str, ...] = (
        "招标条件",
        "项目概况与招标范围",
        "投标人资格要求",
        "招标文件的获取",
        "投标文件的递交",
        "开标",
        "评标",
        "定标",
        "合同授予",
        "纪律和监督",
        "争议解决",
        "总则",
        "合同",
        "招标文件",
        "工程质量",
        "验收",
        "价格调整",
    )
    engineering_unit_keywords: tuple[str, ...] = (
        "KA",
        "kA",
        "kV",
        "KV",
        "380V",
        "220V",
        "%",
        "㎡",
        "m2",
        "m³",
        "万元",
        "日历天",
        "面积约",
    )


CHINESE_NUM = "一二三四五六七八九十百零〇"

RE_CHAPTER = re.compile(rf"^(第[{CHINESE_NUM}]+章)\s*(.+)?$")
RE_PART = re.compile(rf"^(第[{CHINESE_NUM}]+部分)\s*(.+)?$")
RE_APPENDIX = re.compile(r"^(附录\s*\d+)\s*(.+)?$")
RE_ATTACHMENT = re.compile(r"^(附件\s*\d+[:：]?)\s*(.+)?$")
RE_ATTACHED_TABLE = re.compile(r"^(附表\s*\d+)\s*(.+)?$")
RE_CN_LIST = re.compile(rf"^([{CHINESE_NUM}]+、)\s*(.+)$")
RE_CN_PAREN = re.compile(rf"^([（(][{CHINESE_NUM}0-9]+[）)])\s*(.+)$")
RE_DECIMAL = re.compile(r"^(\d+(?:\.\d+)+)\s+(.+)$")
RE_DECIMAL_TIGHT = re.compile(r"^(\d+(?:\.\d+)+)([^\d].+)$")
RE_SECTION = re.compile(r"^(\d+\.)\s*(.+)$")
RE_TOC_DOTS = re.compile(r"\.{4,}\s*\d+\s*$")
RE_PURE_PAGE_NUM = re.compile(r"^\d{1,4}$")
RE_DECORATION = re.compile(r"^[\.\-_·•\s]{4,}$")
RE_ALNUM_CODE = re.compile(r"^[A-Za-z]{1,6}\d[\w-]{4,}$")
RE_SENTENCE_END = re.compile(r"[：:；;，,。.]$")
RE_HEAVY_DIGITS = re.compile(r"(?:\d[\d\s\-./%]{5,})")
RE_LONG_DATE = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日")
