from __future__ import annotations

from typing import Any

from pypdf import PdfReader


def flatten_bookmarks(pdf_path: str) -> list[dict[str, Any]]:
    reader = PdfReader(pdf_path)
    outline = getattr(reader, "outline", None) # 获取pdf的书签结构
    flattened: list[dict[str, Any]] = []

    # 递归版本
    def visit(items: Any, level: int) -> None:
        if isinstance(items, list):
            for item in items:
                visit(item, level)
            return
        if isinstance(items, dict):
            title = str(items.get("/Title", "")).strip()
            if title:
                flattened.append({"title": title, "level": level})
            return

    # 迭代版本
    # 遍历书签结构，提取标题和层级信息，并存储在一个扁平化的列表中
    def walk(items: Any, level: int) -> None:
        if not isinstance(items, list):
            return
        last_level = level
        for item in items:
            if isinstance(item, dict):
                title = str(item.get("/Title", "")).strip()
                if title:
                    flattened.append({"title": title, "level": level})
                    last_level = level + 1
            elif isinstance(item, list):
                walk(item, last_level)

    walk(outline, 1)
    return flattened


def compare_bookmarks_to_titles(bookmarks: list[dict[str, Any]], titles: list[dict[str, Any]]) -> dict[str, Any]:
    bookmark_keys = [(item["level"], item["title"]) for item in bookmarks]
    title_keys = [(item["level"], item["title"]) for item in titles]
    bookmark_only = [title for title in bookmark_keys if title not in title_keys]
    title_only = [title for title in title_keys if title not in bookmark_keys]
    return {
        "bookmark_count": len(bookmark_keys),
        "title_count": len(title_keys),
        "bookmark_only": [{"level": level, "title": title} for level, title in bookmark_only],
        "title_only": [{"level": level, "title": title} for level, title in title_only],
    }
