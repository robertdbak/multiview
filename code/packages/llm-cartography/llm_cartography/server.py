"""Zero-Dependency Multi-Threaded HTTP Workbench Server (`llm_cartography.server`).

Serves the prebuilt Vue 3 + Vite static bundle (`llm_cartography/ui/`) and JSON REST API using
Python's built-in `http.server.ThreadingHTTPServer` — zero Node or FastAPI needed at runtime.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

from .battery import build_book_demo_passages, build_custom_concept_presets
from .engine import LLMCartography, _extract_clean_passage_and_mentions, pull_hf_model

UI_DIR = Path(__file__).resolve().parent / "ui"

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".bin": "application/octet-stream",
    ".gz": "application/gzip",
}


def _coerce_character_specs(raw_chars: Any) -> List[str]:
    if isinstance(raw_chars, str):
        return [s.strip() for s in raw_chars.splitlines() if s.strip()]
    if isinstance(raw_chars, Sequence):
        return [str(s) for s in raw_chars]
    return []


def _parse_mentions_payload(passage: str, characters: Sequence[str]) -> Dict[str, Any]:
    clean_passage, character_names, mentions = _extract_clean_passage_and_mentions(passage, characters)
    return {
        "clean_passage": clean_passage,
        "character_names": character_names,
        "mentions": mentions,
    }


def create_server(
    carto: LLMCartography,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> ThreadingHTTPServer:
    """Creates a thread-safe `ThreadingHTTPServer` bound to `(host, port)` (`port=0` picks a free port)."""
    lock = threading.Lock()
    ui_root = UI_DIR.resolve()

    class CartographyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_static_file(self, target: Path) -> None:
            body = target.read_bytes()
            ext = target.suffix.lower()
            ctype = _MIME_OVERRIDES.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            cache = "public, max-age=31536000, immutable" if "/assets/" in target.as_posix() else "no-cache"
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            route = urlparse(self.path).path

            if route == "/api/status":
                self._send_json(carto.status_dict())
                return

            if route == "/api/atlas":
                book_demos = [
                    {
                        **dm,
                        "parsed_preview": _parse_mentions_payload(
                            str(dm.get("passage", "")),
                            _coerce_character_specs(dm.get("characters", [])),
                        ),
                    }
                    for dm in build_book_demo_passages()
                ]
                self._send_json({
                    "atlas": carto.atlas_bundle,
                    "presets": build_custom_concept_presets(),
                    "book_demos": book_demos,
                })
                return

            if route == "/api/shapes":
                self._send_json(carto.shapes_bundle)
                return

            if route == "/api/alignment":
                self._send_json(carto.alignment_bundle)
                return

            if route.startswith("/api/"):
                self._send_json({"error": f"Unknown API route: {route}"}, status=HTTPStatus.NOT_FOUND)
                return

            rel = "index.html" if route in ("/", "/index.html") else route.lstrip("/")
            candidate = (ui_root / rel).resolve()
            if candidate.is_relative_to(ui_root) and candidate.is_file():
                self._send_static_file(candidate)
                return

            self._send_json({"error": f"Not found: {route}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            route = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if route == "/api/parse_mentions":
                    passage = str(body.get("passage", ""))
                    chars = _coerce_character_specs(body.get("characters", []))
                    self._send_json({"ok": True, "result": _parse_mentions_payload(passage, chars)})
                    return

                with lock:
                    if route == "/api/load_model":
                        model_id = str(body.get("model", "Qwen2.5-0.5B")).strip()
                        if not model_id:
                            raise ValueError("Please specify a model alias or HuggingFace repo ID.")
                        res = carto.load_live_model(model_id)
                        self._send_json({"ok": True, "result": res, "status": carto.status_dict()})
                        return

                    if route == "/api/pull_model":
                        model_id = str(body.get("model", "")).strip()
                        if not model_id:
                            raise ValueError("Please specify a model alias or HuggingFace repo ID (e.g. Qwen/Qwen2.5-0.5B-Instruct).")
                        res = pull_hf_model(
                            model_id,
                            cache_dir=body.get("cache_dir"),
                            revision=body.get("revision"),
                        )
                        self._send_json({"ok": True, "result": res, "status": carto.status_dict()})
                        return

                    if route == "/api/probe_custom":
                        groups = body.get("groups", {})
                        exact_last = bool(body.get("exact_last", False))
                        is_ordinal = bool(body.get("is_ordinal", False))
                        max_len = int(body.get("max_len", 8192))
                        comp = bool(body.get("compensate_length_drift", True))
                        res = carto.probe_custom_concept_space(
                            groups, exact_last=exact_last, is_ordinal=is_ordinal, max_len=max_len, compensate_length_drift=comp
                        )
                        self._send_json({"ok": True, "result": res})
                        return

                    if route == "/api/trace_book":
                        passage = str(body.get("passage", ""))
                        chars = _coerce_character_specs(body.get("characters", []))
                        max_len = int(body.get("max_len", 8192))
                        comp = bool(body.get("compensate_length_drift", True))
                        res = carto.trace_book_passage(passage, chars, max_len=max_len, compensate_length_drift=comp)
                        self._send_json({"ok": True, "result": res})
                        return

                    if route == "/api/probe_radar":
                        text = str(body.get("text", "")).strip()
                        if not text:
                            raise ValueError("Please enter a sentence or question.")
                        max_len = int(body.get("max_len", 8192))
                        comp = bool(body.get("compensate_length_drift", True))
                        res = carto.probe_sentence_radar(text, max_len=max_len, compensate_length_drift=comp)
                        self._send_json({"ok": True, "result": res})
                        return

                    if route == "/api/scan_alignment":
                        text = str(body.get("text", "")).strip()
                        if not text:
                            raise ValueError("Please enter a prompt, command, or multi-step reasoning trace.")
                        max_len = int(body.get("max_len", 8192))
                        comp = bool(body.get("compensate_length_drift", True))
                        res = carto.scan_alignment(text, max_len=max_len, compensate_length_drift=comp)
                        self._send_json({"ok": True, "result": res})
                        return

                    if route == "/api/pontryagin_horizon":
                        text = str(body.get("text", "")).strip()
                        if not text:
                            raise ValueError("Please enter a passage.")
                        raw_layer = body.get("layer")
                        layer_val = int(raw_layer) if raw_layer not in (None, "") else None
                        n_probes = int(body.get("n_probes", 4))
                        max_len = int(body.get("max_len", 16384))
                        res = carto.compute_pontryagin_horizon(
                            text, layer=layer_val, n_probes=n_probes, max_len=max_len
                        )
                        self._send_json({"ok": True, "result": res})
                        return

                    if route == "/api/audit_passage":
                        passage = str(body.get("passage", "")).strip()
                        if not passage:
                            raise ValueError("Please enter a multi-sentence or multi-paragraph passage.")
                        n_windows = int(body.get("n_windows", 8))
                        toks_per_win = int(body.get("tokens_per_window", 16))
                        max_len = int(body.get("max_len", 32768))
                        res = carto.audit_passage_dynamics(
                            passage, n_windows=n_windows, tokens_per_window=toks_per_win, max_len=max_len
                        )
                        self._send_json({"ok": True, "result": res})
                        return

                self._send_json({"ok": False, "error": f"Unknown POST route: {route}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, int(port)), CartographyHandler)


def run_ui_server(
    carto: Optional[LLMCartography] = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    preload_model: Optional[str] = None,
) -> None:
    engine = carto if carto is not None else LLMCartography.load_default()
    if preload_model:
        print(f"[llm-cartography] Preloading live model '{preload_model}' ...", flush=True)
        info = engine.load_live_model(preload_model)
        print(f"[llm-cartography] Loaded {info['loaded']} on {info['device']} ({info['n_states']} layers) in {info['elapsed_sec']}s.", flush=True)

    srv = create_server(engine, host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"\n  LLM Cartography Interactive Workbench running at: http://{host}:{actual_port}\n  Press Ctrl+C to stop.\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[llm-cartography] Shutting down server.", flush=True)
    finally:
        srv.server_close()
