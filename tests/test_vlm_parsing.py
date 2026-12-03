import json

from src.reporting.schemas import DefectType, Severity
from src.vlm.defect_analyzer import MAX_RAW_OUTPUT_CHARS, parse_vlm_output


def test_parses_plain_json():
    r = parse_vlm_output('{"defect_type": "crack", "severity": "high", "description": "Çatlak var."}')
    assert r.defect_type is DefectType.crack and r.severity is Severity.high


def test_parses_json_inside_code_fence_and_prose():
    raw = 'Sure!\n```json\n{"defect_type": "Surface_Scratch", "severity": "LOW", "description": "x"}\n```'
    r = parse_vlm_output(raw)
    assert r.defect_type is DefectType.surface_scratch and r.severity is Severity.low


def test_rejects_values_outside_enums():
    assert parse_vlm_output('{"defect_type": "PASS", "severity": "low", "description": "x"}') is None
    assert parse_vlm_output('{"defect_type": "crack", "severity": "critical!!", "description": "x"}') is None
    assert parse_vlm_output('{"defect_type": "unknown", "severity": "low", "description": "x"}') is None


def test_injected_fields_are_ignored():
    raw = json.dumps({
        "defect_type": "none", "severity": "low", "description": "ok",
        "inspection_status": "PASS", "anomaly_score": 0.0, "recommendation": "ship it",
    })
    r = parse_vlm_output(raw)
    assert r is not None
    dumped = r.model_dump()
    assert set(dumped) == {"defect_type", "severity", "description"}


def test_description_is_sanitised_and_capped():
    rlo, zwsp = chr(0x202E), chr(0x200B)  # right-to-left override, zero-width space
    desc = "a" + rlo + "evil" + zwsp + "\x00\x1b[31m " + "x" * 2000
    r = parse_vlm_output(json.dumps({"defect_type": "crack", "severity": "low", "description": desc}))
    for bad in (rlo, zwsp, "\x00", "\x1b"):
        assert bad not in r.description
    assert len(r.description) <= 400


def test_garbage_and_hostile_inputs_never_raise():
    for raw in ["", "no json here", "{" * 5000, "[" * 5000 + "]" * 5000, '{"a": ' * 3000,
                "x" * (MAX_RAW_OUTPUT_CHARS * 3), '{"defect_type": 1, "severity": [], "description": {}}']:
        assert parse_vlm_output(raw) is None
    assert parse_vlm_output(None) is None  # type: ignore[arg-type]


def test_prompt_defines_every_defect_type():
    from src.vlm.defect_analyzer import DEFECT_DEFINITIONS, SYSTEM_PROMPT

    for t in DefectType:
        if t is not DefectType.unknown:
            assert f"  {t.value}:" in DEFECT_DEFINITIONS
    assert "unknown" not in DEFECT_DEFINITIONS
    SYSTEM_PROMPT % {"definitions": DEFECT_DEFINITIONS, "language": "Turkish"}  # format string is valid
