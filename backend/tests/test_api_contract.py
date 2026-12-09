"""Guards the API contract between the backend and the frontend's hand-written TypeScript types.

``frontend/src/types/api.ts`` mirrors the Pydantic response and request models. This test reads both
sides: for every TS interface that has an OpenAPI schema of the same name, the interface may not name a
field the API does not have, and must name every field the API marks as required. A backend change that
the frontend types do not follow (or the reverse) fails here instead of in the browser.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

TS_TYPES = Path(__file__).resolve().parents[2] / "frontend" / "src" / "types" / "api.ts"
INTERFACE = re.compile(r"export interface (\w+)(?: extends ([\w, ]+))? \{(.*?)\n\}", re.S)
FIELD = re.compile(r"^\s{2}(\w+)\??:", re.M)


def _ts_interfaces() -> dict[str, set[str]]:
    raw = {name: (parents, body) for name, parents, body in INTERFACE.findall(TS_TYPES.read_text("utf-8"))}

    def fields(name: str) -> set[str]:
        parents, body = raw[name]
        own = set(FIELD.findall(body))
        for parent in filter(None, (p.strip() for p in parents.split(","))):
            own |= fields(parent) if parent in raw else set()
        return own

    return {name: fields(name) for name in raw}


def test_typescript_types_match_the_openapi_schemas(client: TestClient) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    interfaces = _ts_interfaces()
    shared = sorted(set(interfaces) & set(schemas))
    # The models the UI depends on must be covered, so a rename on either side cannot hide them.
    ui_models = (
        "TutorResponse",
        "TimelineItem",
        "SessionOut",
        "ResolvedCitation",
        "TutorDiagnostics",
        # Level 2
        "LearningStateResponse",
        "EvaluationOut",
        "MisconceptionOut",
        "ConceptStateOut",
        "RecommendationOut",
        "EvaluateMessageResponse",
        "LearningReport",
    )
    for name in ui_models:
        assert name in shared, f"{name} is missing from api.ts or from the OpenAPI schemas"

    drift = {}
    for name in shared:
        props = set(schemas[name].get("properties", {}))
        required = set(schemas[name].get("required", []))
        ts_only, missing = interfaces[name] - props, required - interfaces[name]
        if ts_only or missing:
            drift[name] = {"only_in_ts": sorted(ts_only), "required_but_missing_in_ts": sorted(missing)}
    assert not drift, f"frontend/src/types/api.ts has drifted from the API: {drift}"
