# SPDX-License-Identifier: MIT
from pathlib import Path

from mujosign.specs import (
    ALL_LETTERS,
    ASL_DIR,
    DYNAMIC_LETTERS,
    STATIC_LETTERS,
    load_asl_spec,
    load_schema,
    validate_spec,
)
from mujosign.utils.joint_names import DOF_MAP

ROOT = Path(__file__).resolve().parents[1]


def test_schema_loads():
    schema = load_schema()
    assert schema["title"] == "GestureSpec v1"
    assert "index_MCP_abd" in DOF_MAP
    assert DOF_MAP["index_MCP_abd"] == "mcp2_abduction"


def test_existing_gesture_specs_validate():
    schema = load_schema()
    gestures = list((ROOT / "gestures").glob("*.json"))
    assert gestures, "expected legacy gesture specs"
    for path in gestures:
        spec = __import__("json").loads(path.read_text())
        errors = validate_spec(spec, schema)
        assert errors == [], f"{path.name}: {errors}"


def test_all_asl_letters_exist_and_validate():
    schema = load_schema()
    assert set(STATIC_LETTERS).isdisjoint(DYNAMIC_LETTERS)
    assert set(STATIC_LETTERS) | set(DYNAMIC_LETTERS) == set(ALL_LETTERS)
    for letter in ALL_LETTERS:
        spec = load_asl_spec(letter)
        errors = validate_spec(spec, schema)
        assert errors == [], f"asl_{letter}: {errors}"
        assert spec["letter"] == letter
        assert spec["model"] == "myoHand"
        for dof in spec["joints"]:
            assert dof in DOF_MAP, f"{letter} unknown DOF {dof}"
        if letter in DYNAMIC_LETTERS:
            assert spec.get("dynamic") is True
            assert spec.get("keyframes")
        else:
            assert spec.get("dynamic") is False


def test_spread_letters_constrain_abduction():
    v = load_asl_spec("V")
    assert "index_MCP_abd" in v["joints"]
    assert "middle_MCP_abd" in v["joints"]
    w = load_asl_spec("W")
    assert "ring_MCP_abd" in w["joints"]
    r = load_asl_spec("R")
    assert "index_middle_crossed" in r["relations"]


def test_contact_letters_require_fingertip_contacts():
    for letter, pair in [("O", "thumb_tip:index_tip"), ("F", "thumb_tip:index_tip"), ("D", "thumb_tip:middle_tip")]:
        spec = load_asl_spec(letter)
        assert pair in spec["contacts"]["require"]
