from __future__ import annotations

from typing import Any

from pypdf import PdfReader


def flatten_bookmarks(pdf_path: str) -> list[dict[str, Any]]:
    reader = PdfReader(pdf_path)
    outline = getattr(reader, "outline", None)
    flattened: list[dict[str, Any]] = []

    def walk(items: Any, level: int) -> None:
        if not isinstance(items, list):
            return
        child_level = level
        for item in items:
            if isinstance(item, dict):
                title = str(item.get("/Title", "")).strip()
                if title:
                    flattened.append({"title": title, "level": level})
                    child_level = level + 1
            elif isinstance(item, list):
                walk(item, child_level)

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
