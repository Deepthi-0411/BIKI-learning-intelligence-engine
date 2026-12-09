"""The Vercel rewrite must forward /api/* like the Vite dev proxy (docs/DETAILED_GUIDE.md, Vercel)."""

import json
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


def test_vercel_rewrite_strips_the_api_prefix_like_the_dev_proxy() -> None:
    config = json.loads((FRONTEND / "vercel.json").read_text(encoding="utf-8"))
    (rule,) = [r for r in config["rewrites"] if r["source"] == "/api/:path*"]
    destination = rule["destination"]
    assert destination.startswith("https://")
    # The backend serves /health, /sessions, ... at its root: the /api prefix must not be forwarded.
    assert destination.endswith("/:path*") and "/api/" not in destination
    # The dev proxy does the same rewrite.
    assert 'p.replace(/^\\/api/, "")' in (FRONTEND / "vite.config.ts").read_text(encoding="utf-8")


def test_the_frontend_calls_the_backend_through_the_api_prefix_by_default() -> None:
    api = (FRONTEND / "src" / "services" / "api.ts").read_text(encoding="utf-8")
    assert 'import.meta.env.VITE_API_BASE_URL || "/api"' in api
