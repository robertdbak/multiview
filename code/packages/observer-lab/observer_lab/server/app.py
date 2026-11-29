"""FastAPI application factory for Observer Lab Workbench."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .routes import router

mimetypes.add_type("application/wasm", ".wasm")

UI_DIST_DIR = Path(__file__).resolve().parents[1] / "ui_dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="Observer Lab Workbench",
        version="0.1.0",
        description="Scientific Observer Algebra Workbench: Multi-Format Ingestion, Dense Psi_m, Solo Glasses, Translation, CV, & Visual Diagnostics",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    assets_dir = UI_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False, response_model=None)
    def serve_index() -> HTMLResponse | FileResponse:
        index_html = UI_DIST_DIR / "index.html"
        if index_html.is_file():
            return FileResponse(str(index_html))
        return HTMLResponse(
            "<h2>Observer Lab API is running.</h2>"
            "<p>Build the Vue 3 + ECharts UI with <code>cd ui && npm install && npm run build</code>.</p>"
            "<p>OpenAPI docs available at <a href='/docs'>/docs</a>.</p>"
        )

    return app
