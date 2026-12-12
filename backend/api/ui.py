"""Assemble trusted UI fragments before the browser evaluates ES modules."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from backend.core import config

router = APIRouter()
_INCLUDE = re.compile(r"<!--\s*include:\s*([^\s]+)\s*-->")


def render_document(ui_dir: Path) -> str:
    root = ui_dir.resolve()
    partials = (root / "partials").resolve()

    def expand(path: Path, stack: tuple[Path, ...]) -> str:
        if path in stack:
            raise ValueError("Cyclic UI fragment include")

        def include(match: re.Match[str]) -> str:
            target = (root / match.group(1)).resolve()
            if not target.is_relative_to(partials) or target.suffix != ".html":
                raise ValueError("UI fragments must be HTML files inside partials/")
            return expand(target, (*stack, path))

        return _INCLUDE.sub(include, path.read_text(encoding="utf-8"))

    return expand(root / "gui_html.html", ())


@router.api_route("/ui/gui_html.html", methods=["GET", "HEAD"], include_in_schema=False)
def document(request: Request) -> HTMLResponse:
    response = HTMLResponse(render_document(config.UI_DIR))
    if request.method == "HEAD":
        response.body = b""
    return response
