"""Tests for registration, cues, decision rules, determinism, and real-case invariants."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from assemblylens.cli import analyze_loaded_case
from assemblylens.decision import PartStatus
from assemblylens.io import LoadedCase, PartSpec, discover_cases, load_case, load_config
from assemblylens.registration import register_global_ecc, warp_to_real_frame


def _make_synthetic_case(shift_x: int = 0, shift_y: int = 0) -> LoadedCase:
    """Create a deterministic synthetic assembly case with 1 large plate, 1 medium bolt, 1 tiny pin, 1 hidden part."""
    h, w = 320, 400
    cad = np.full((h, w, 3), 20, dtype=np.uint8)
    real = np.full((h, w, 3), 140, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.int32)

    # Large plate (stencil 1)
    cv2.rectangle(cad, (40, 40), (340, 260), (40, 70, 140), -1)
    cv2.rectangle(cad, (40, 40), (340, 260), (190, 210, 250), 2)
    mask[40:261, 40:341] = 1

    cv2.rectangle(real, (40 + shift_x, 40 + shift_y), (340 + shift_x, 260 + shift_y), (185, 185, 185), -1)
    cv2.rectangle(real, (40 + shift_x, 40 + shift_y), (340 + shift_x, 260 + shift_y), (50, 50, 50), 2)

    # Medium hex/circle bolt (stencil 2)
    cv2.circle(cad, (190, 150), 28, (90, 130, 200), -1)
    cv2.circle(cad, (190, 150), 28, (240, 240, 255), 2)
    cv2.circle(mask, (190, 150), 28, 2, -1)

    cv2.circle(real, (190 + shift_x, 150 + shift_y), 28, (95, 95, 95), -1)
    cv2.circle(real, (190 + shift_x, 150 + shift_y), 28, (30, 30, 30), 2)

    # Tiny part (stencil 3) — 3x3 = 9 px, below tiny_area_px=25
    mask[80:83, 80:83] = 3

    parts = [
        PartSpec(name="base_plate", stencil_value=1),
        PartSpec(name="bolt_m10_1", stencil_value=2),
        PartSpec(name="tiny_pin_1", stencil_value=3),
        PartSpec(name="hidden_rear_nut", stencil_value=4),  # 0 pixels in mask
    ]

    return LoadedCase(
        name="synthetic",
        real_full=real,
        cad_full=cad,
        mask_full=mask,
        real_work=real,
        cad_work=cad,
        mask_work=mask,
        scale_factor=1.0,
        parts=parts,
        mask_channel=0,
    )


def test_ecc_registration_recovers_known_shift() -> None:
    cfg = load_config()
    case = _make_synthetic_case(shift_x=7, shift_y=-5)
    warp, _, converged = register_global_ecc(case.cad_work, case.real_work, case.mask_work, cfg)
    assert converged
    assert abs(float(warp[0, 2]) - 7.0) < 1.5
    assert abs(float(warp[1, 2]) - (-5.0)) < 1.5

    _, mask_warped = warp_to_real_frame(case.cad_work, case.mask_work, warp, case.real_work.shape[:2])
    ys, xs = np.nonzero(mask_warped == 2)
    assert abs(float(xs.mean()) - 197.0) < 2.0
    assert abs(float(ys.mean()) - 145.0) < 2.0


def test_zero_pixel_is_not_visible_and_tiny_never_confident_absent() -> None:
    cfg = load_config()
    case = _make_synthetic_case()
    # Blank out the tiny pin region in real_work so its score is very low
    case.real_work[75:88, 75:88] = 185

    _, decisions = analyze_loaded_case(case, cfg)
    by_name = {d.score.cues.part.name: d for d in decisions}

    assert by_name["hidden_rear_nut"].status == PartStatus.NOT_VISIBLE
    assert by_name["tiny_pin_1"].status != PartStatus.ABSENT
    assert by_name["tiny_pin_1"].status in (PartStatus.UNCERTAIN, PartStatus.PRESENT)
    assert by_name["base_plate"].status == PartStatus.PRESENT
    assert by_name["bolt_m10_1"].status == PartStatus.PRESENT


def test_determinism_identical_outputs() -> None:
    cfg = load_config()
    case1 = _make_synthetic_case(shift_x=4, shift_y=3)
    case2 = _make_synthetic_case(shift_x=4, shift_y=3)

    _, dec1 = analyze_loaded_case(case1, cfg)
    _, dec2 = analyze_loaded_case(case2, cfg)

    sig1 = [
        (d.score.cues.part.stencil_value, d.status.value, round(d.score.present_confidence, 6), round(d.score.cues.null_z, 6))
        for d in dec1
    ]
    sig2 = [
        (d.score.cues.part.stencil_value, d.status.value, round(d.score.present_confidence, 6), round(d.score.cues.null_z, 6))
        for d in dec2
    ]
    assert sig1 == sig2


def test_unedited_real_images_no_false_absent_on_large_parts() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not data_dir.is_dir():
        pytest.skip("Bundled data directory not present")

    cfg = load_config()
    cases = {c.name: c for c in discover_cases(data_dir)}
    for cname in ("BG_00", "TestCase2"):
        if cname not in cases:
            continue
        cpath = cases[cname]
        loaded = load_case(
            cpath.real_path,
            cpath.cad_path,
            cpath.mask_path,
            cpath.json_path,
            case_name=cname,
            working_width=int(cfg["working_width"]),
        )
        _, decisions = analyze_loaded_case(loaded, cfg)
        large_decisions = [d for d in decisions if d.score.cues.is_large]
        assert len(large_decisions) >= 1
        for d in large_decisions:
            assert d.status != PartStatus.ABSENT, (
                f"False ABSENT on large part '{d.score.cues.part.name}' in {cname}: {d.reason}"
            )
