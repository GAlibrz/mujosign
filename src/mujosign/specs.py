# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "gesture_spec.schema.json"
GESTURES_DIR = REPO_ROOT / "gestures"
ASL_DIR = GESTURES_DIR / "asl"

STATIC_LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")
DYNAMIC_LETTERS = ["J", "Z"]
ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def load_schema(path: Path = SCHEMA_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validator(schema: Optional[Dict[str, Any]] = None) -> Draft202012Validator:
    return Draft202012Validator(schema or load_schema())


def load_spec(path: Path | str) -> Dict[str, Any]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def validate_spec(spec: Dict[str, Any], schema: Optional[Dict[str, Any]] = None) -> List[str]:
    v = validator(schema)
    return [e.message for e in sorted(v.iter_errors(spec), key=lambda e: list(e.path))]


def asl_spec_path(letter: str, root: Path = ASL_DIR) -> Path:
    letter = letter.upper()
    return root / f"asl_{letter}.json"


def load_asl_spec(letter: str, root: Path = ASL_DIR) -> Dict[str, Any]:
    path = asl_spec_path(letter, root)
    if not path.exists():
        raise FileNotFoundError(f"ASL spec not found: {path}")
    return load_spec(path)


def iter_asl_specs(letters: Optional[Iterable[str]] = None, root: Path = ASL_DIR) -> List[Dict[str, Any]]:
    letters = list(letters) if letters is not None else ALL_LETTERS
    return [load_asl_spec(L, root) for L in letters]


def keyframe_spec(spec: Dict[str, Any], keyframe: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a dynamic keyframe onto a letter spec for scoring / solving."""
    merged = dict(spec)
    if keyframe.get("joints"):
        merged["joints"] = dict(keyframe["joints"])
    if "relations" in keyframe:
        merged["relations"] = dict(keyframe.get("relations") or {})
    if "contacts" in keyframe:
        merged["contacts"] = dict(keyframe.get("contacts") or {})
    if "orientation" in keyframe:
        merged["orientation"] = dict(keyframe.get("orientation") or spec.get("orientation") or {})
    if keyframe.get("notes"):
        merged["notes"] = keyframe["notes"]
    return merged


def spec_for_letter_or_path(token: str) -> Dict[str, Any]:
    p = Path(token)
    if p.exists():
        return load_spec(p)
    if len(token) == 1 and token.upper() in ALL_LETTERS:
        return load_asl_spec(token)
    asl = ASL_DIR / f"{token}.json"
    if asl.exists():
        return load_spec(asl)
    g = GESTURES_DIR / f"{token}.json"
    if g.exists():
        return load_spec(g)
    raise FileNotFoundError(f"Could not resolve gesture spec '{token}'")
