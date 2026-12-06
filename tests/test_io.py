"""Unit and integration tests for assemblylens.io."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from assemblylens.exceptions import (
    DataDiscoveryError,
    EmptyMaskError,
    MaskJsonMismatchError,
    MissingFileError,
)
from assemblylens.io import (
    discover_cases,
    load_case,
    load_mask_and_detect_channel,
    parse_parts_json,
)


def _write_png(path: Path, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def test_discover_both_naming_styles(tmp_path: Path) -> None:
    # Style 1 directory
    d1 = tmp_path / "style1"
    d1.mkdir()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64, 3), dtype=np.uint8)
    mask[10:20, 10:20, 0] = 1  # R channel in RGB
    _write_png(d1 / "BG_00.png", img)
    _write_png(d1 / "BG_00_Test.png", img)
    _write_png(d1 / "FG_00.png", img)
    _write_png(d1 / "Mask_00_00.bmp", mask)
    (d1 / "0000.json").write_text(
        json.dumps({"Mask_00_00.bmp": [{"NodeId": 0, "Name": "bolt_1", "StencilValue": 1}]}),
        encoding="utf-8",
    )

    # Style 2 directory
    d2 = tmp_path / "style2"
    d2.mkdir()
    _write_png(d2 / "assy_Real.png", img)
    _write_png(d2 / "assy_CAD.png", img)
    mask_g = np.zeros((64, 64, 3), dtype=np.uint8)
    mask_g[5:15, 5:15, 1] = 7  # G channel in RGB
    _write_png(d2 / "assy_Mask.png", mask_g)
    (d2 / "assy_PartNamesToPixelMap.json").write_text(
        json.dumps({"washer_1": 7}),
        encoding="utf-8",
    )

    cases = discover_cases(tmp_path)
    names = {c.name for c in cases}
    assert names == {"style1_BG_00", "style1_BG_00_Test", "style2_assy"}


def test_channel_autodetection_and_flat_json(tmp_path: Path) -> None:
    json_p = tmp_path / "parts.json"
    json_p.write_text(json.dumps({"part_a": 3, "part_b": 12}), encoding="utf-8")
    parts = parse_parts_json(json_p)
    assert [(p.name, p.stencil_value) for p in parts] == [("part_a", 3), ("part_b", 12)]

    # Put stencils in Blue channel (RGB index 2), noise 255 in R channel
    mask_rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    mask_rgb[:, :, 0] = 255
    mask_rgb[5:15, 5:15, 2] = 3
    mask_rgb[20:30, 20:30, 2] = 12
    mask_p = tmp_path / "mask.png"
    _write_png(mask_p, mask_rgb)

    mask_2d, ch = load_mask_and_detect_channel(mask_p, {3, 12})
    assert ch == 2
    assert set(np.unique(mask_2d).tolist()) == {0, 3, 12}


def test_nearest_neighbour_mask_resize(tmp_path: Path) -> None:
    real = np.zeros((100, 200, 3), dtype=np.uint8)
    cad = np.zeros((100, 200, 3), dtype=np.uint8)
    mask_small = np.zeros((50, 100, 3), dtype=np.uint8)
    mask_small[10:20, 10:20, 0] = 5

    _write_png(tmp_path / "r.png", real)
    _write_png(tmp_path / "c.png", cad)
    _write_png(tmp_path / "m.png", mask_small)
    (tmp_path / "p.json").write_text(json.dumps({"nut": 5}), encoding="utf-8")

    loaded = load_case(
        tmp_path / "r.png",
        tmp_path / "c.png",
        tmp_path / "m.png",
        tmp_path / "p.json",
        working_width=100,
    )
    assert loaded.mask_full.shape == (100, 200)
    # Nearest neighbour preserves exact discrete stencil IDs without interpolation artifacts
    assert set(np.unique(loaded.mask_full).tolist()) == {0, 5}
    assert loaded.mask_work.shape == (50, 100)
    assert loaded.scale_factor == pytest.approx(0.5)


def test_error_handling_cases(tmp_path: Path) -> None:
    with pytest.raises(MissingFileError):
        parse_parts_json(tmp_path / "missing.json")

    with pytest.raises(DataDiscoveryError):
        discover_cases(tmp_path / "nonexistent")

    empty_mask = np.zeros((32, 32, 3), dtype=np.uint8)
    _write_png(tmp_path / "empty.png", empty_mask)
    with pytest.raises(EmptyMaskError):
        load_mask_and_detect_channel(tmp_path / "empty.png", {1})

    mismatch_mask = np.zeros((32, 32, 3), dtype=np.uint8)
    mismatch_mask[5:10, 5:10, 0] = 99
    _write_png(tmp_path / "mismatch.png", mismatch_mask)
    with pytest.raises(MaskJsonMismatchError):
        load_mask_and_detect_channel(tmp_path / "mismatch.png", {1, 2})


def test_bundled_data_discovery() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not data_dir.is_dir():
        pytest.skip("Bundled data directory not present")
    cases = discover_cases(data_dir)
    case_names = [c.name for c in cases]
    assert "BG_00" in case_names
    assert "BG_00_TestImage" in case_names
    assert "BG_00_TestImage2" in case_names
    assert "BG_00_TestImage3" in case_names
    assert "TestCase2" in case_names
