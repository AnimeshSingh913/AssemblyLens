"""I/O, dataset auto-discovery, mask/JSON parsing, and resolution management."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from assemblylens.exceptions import (
    ConfigError,
    DataDiscoveryError,
    EmptyMaskError,
    InvalidMaskError,
    MaskJsonMismatchError,
    MissingFileError,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class PartSpec:
    """Metadata for a single assembly part from JSON."""

    name: str
    stencil_value: int
    node_id: int = 0


@dataclass(frozen=True)
class CasePaths:
    """File paths defining one inspection case."""

    name: str
    real_path: Path
    cad_path: Path
    mask_path: Path
    json_path: Path


@dataclass
class LoadedCase:
    """Loaded and working-resolution-prepared inspection case."""

    name: str
    real_full: np.ndarray
    cad_full: np.ndarray
    mask_full: np.ndarray
    real_work: np.ndarray
    cad_work: np.ndarray
    mask_work: np.ndarray
    scale_factor: float
    parts: list[PartSpec]
    mask_channel: int


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration, defaulting to repository config.yaml."""
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config.yaml"
        path = default_path
    else:
        path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"Configuration in {path} must be a mapping.")
    return cfg


def _imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def load_rgb_image(path: Path | str) -> np.ndarray:
    """Load an image file as RGB uint8 (H, W, 3)."""
    p = Path(path)
    if not p.is_file():
        raise MissingFileError(f"Image file not found: {p}")
    img = _imread_unicode(p)
    if img is None:
        raise InvalidMaskError(f"Failed to decode image file: {p}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3:
        if img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    raise InvalidMaskError(f"Unsupported image shape {img.shape} for {p}")


def parse_parts_json(json_path: Path | str) -> list[PartSpec]:
    """Parse part definitions from either nested list JSON or flat {name: pixel} map."""
    p = Path(json_path)
    if not p.is_file():
        raise MissingFileError(f"JSON file not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        raise MaskJsonMismatchError(f"Failed to parse JSON {p}: {exc}") from exc

    parts: list[PartSpec] = []

    if isinstance(raw, list):
        entries = raw
        parts = _parse_entry_list(entries, p)
    elif isinstance(raw, dict):
        if not raw:
            raise MaskJsonMismatchError(f"Empty JSON object in {p}")
        # Check if dict maps filename -> list of part dicts
        list_values = [v for v in raw.values() if isinstance(v, list)]
        if list_values:
            parts = _parse_entry_list(list_values[0], p)
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw.values()):
            # Simple {name: pixel_value} map
            for name, val in raw.items():
                stencil = int(val)
                if stencil < 0:
                    raise MaskJsonMismatchError(
                        f"Negative stencil value {stencil} for part '{name}' in {p}"
                    )
                parts.append(PartSpec(name=str(name), stencil_value=stencil, node_id=0))
        else:
            raise MaskJsonMismatchError(
                f"Unrecognized JSON schema in {p}; expected {{mask: [{{Name, StencilValue}}]}} "
                "or {{name: pixel_value}}."
            )
    else:
        raise MaskJsonMismatchError(f"JSON root must be an object or list in {p}")

    if not parts:
        raise MaskJsonMismatchError(f"No parts found in JSON {p}")
    return parts


def _parse_entry_list(entries: list[Any], path: Path) -> list[PartSpec]:
    parts: list[PartSpec] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise MaskJsonMismatchError(f"Expected object at index {idx} in {path}")
        if "Name" not in item or "StencilValue" not in item:
            raise MaskJsonMismatchError(
                f"Missing 'Name' or 'StencilValue' at index {idx} in {path}"
            )
        name = str(item["Name"]).strip()
        if not name:
            raise MaskJsonMismatchError(f"Empty part Name at index {idx} in {path}")
        try:
            stencil = int(item["StencilValue"])
        except (TypeError, ValueError) as exc:
            raise MaskJsonMismatchError(
                f"Invalid StencilValue for '{name}' in {path}: {item['StencilValue']}"
            ) from exc
        node_id = int(item.get("NodeId", 0) or 0)
        parts.append(PartSpec(name=name, stencil_value=stencil, node_id=node_id))
    return parts


def load_mask_and_detect_channel(
    mask_path: Path | str,
    expected_stencils: set[int],
) -> tuple[np.ndarray, int]:
    """Load mask and auto-detect which channel holds the stencil IDs.

    Returns (mask_2d_int32, channel_index_rgb_order).
    """
    p = Path(mask_path)
    if not p.is_file():
        raise MissingFileError(f"Mask file not found: {p}")
    raw = _imread_unicode(p)
    if raw is None:
        raise InvalidMaskError(f"Failed to decode mask file: {p}")

    if raw.ndim == 2:
        mask_2d = raw.astype(np.int32)
        nz = mask_2d[mask_2d > 0]
        if nz.size == 0:
            raise EmptyMaskError(f"Mask {p} contains only zeros (empty mask).")
        if expected_stencils and not (set(np.unique(nz).tolist()) & expected_stencils):
            raise MaskJsonMismatchError(
                f"Mask {p} values {sorted(np.unique(nz).tolist())[:15]} "
                f"do not overlap expected JSON stencil values {sorted(expected_stencils)[:15]}."
            )
        return mask_2d, 0

    if raw.ndim != 3 or raw.shape[2] < 3:
        raise InvalidMaskError(f"Unsupported mask shape {raw.shape} in {p}")

    # Convert BGR(A) from OpenCV to RGB(A) so channel 0=R, 1=G, 2=B
    if raw.shape[2] == 3:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    elif raw.shape[2] == 4:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
    else:
        rgb = raw

    n_channels = min(rgb.shape[2], 3)
    if all(np.all(rgb[:, :, c] == 0) for c in range(n_channels)):
        raise EmptyMaskError(f"Mask {p} contains only zeros across all RGB channels.")

    best_channel = -1
    best_score = (-1, -1.0)
    channel_summaries: list[str] = []

    for c in range(n_channels):
        ch = rgb[:, :, c]
        uniq = set(np.unique(ch).tolist()) - {0}
        channel_summaries.append(f"ch{c}: {sorted(uniq)[:10]}")
        if not uniq:
            continue
        if expected_stencils:
            overlap = len(uniq & expected_stencils)
            precision = overlap / max(len(uniq), 1)
            score = (overlap, precision)
        else:
            score = (len(uniq), 1.0)
        if score > best_score:
            best_score = score
            best_channel = c

    if best_channel < 0 or (expected_stencils and best_score[0] == 0):
        raise MaskJsonMismatchError(
            f"None of the mask channels in {p} match JSON stencil values "
            f"{sorted(expected_stencils)[:15]}. Found -> {'; '.join(channel_summaries)}"
        )

    mask_2d = rgb[:, :, best_channel].astype(np.int32)
    if not np.any(mask_2d > 0):
        raise EmptyMaskError(f"Selected mask channel {best_channel} in {p} is all zeros.")
    return mask_2d, best_channel


def load_case(
    real_path: Path | str,
    cad_path: Path | str,
    mask_path: Path | str,
    json_path: Path | str,
    case_name: str | None = None,
    working_width: int = 1600,
) -> LoadedCase:
    """Load all 4 artifacts for a case, align resolutions, and build working-resolution views."""
    real_p = Path(real_path)
    cad_p = Path(cad_path)
    mask_p = Path(mask_path)
    json_p = Path(json_path)

    parts = parse_parts_json(json_p)
    expected_stencils = {part.stencil_value for part in parts if part.stencil_value > 0}

    real_full = load_rgb_image(real_p)
    cad_full = load_rgb_image(cad_p)
    mask_full, mask_channel = load_mask_and_detect_channel(mask_p, expected_stencils)

    h_r, w_r = real_full.shape[:2]
    h_c, w_c = cad_full.shape[:2]
    h_m, w_m = mask_full.shape[:2]

    # Resize mask with nearest-neighbour if it differs from CAD or Real
    if (h_m, w_m) != (h_c, w_c):
        mask_full = cv2.resize(
            mask_full.astype(np.int32),
            (w_c, h_c),
            interpolation=cv2.INTER_NEAREST,
        )
    if (h_c, w_c) != (h_r, w_r):
        cad_full = cv2.resize(cad_full, (w_r, h_r), interpolation=cv2.INTER_AREA)
        mask_full = cv2.resize(
            mask_full.astype(np.int32),
            (w_r, h_r),
            interpolation=cv2.INTER_NEAREST,
        )

    # Downscale to working width
    if working_width > 0 and w_r > working_width:
        scale_factor = working_width / float(w_r)
        work_w = working_width
        work_h = max(1, int(round(h_r * scale_factor)))
        real_work = cv2.resize(real_full, (work_w, work_h), interpolation=cv2.INTER_AREA)
        cad_work = cv2.resize(cad_full, (work_w, work_h), interpolation=cv2.INTER_AREA)
        mask_work = cv2.resize(
            mask_full.astype(np.int32),
            (work_w, work_h),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        scale_factor = 1.0
        real_work = real_full.copy()
        cad_work = cad_full.copy()
        mask_work = mask_full.copy()

    name = case_name or real_p.stem
    return LoadedCase(
        name=name,
        real_full=real_full,
        cad_full=cad_full,
        mask_full=mask_full,
        real_work=real_work,
        cad_work=cad_work,
        mask_work=mask_work,
        scale_factor=scale_factor,
        parts=parts,
        mask_channel=mask_channel,
    )


def _find_cases_in_dir(directory: Path, root_dir: Path) -> list[CasePaths]:
    """Discover one or more cases inside a single directory supporting both naming styles."""
    files = [p for p in sorted(directory.iterdir()) if p.is_file()]
    if not files:
        return []

    json_files = [p for p in files if p.suffix.lower() == ".json"]
    if not json_files:
        return []

    # Style 2: <>_Real.*, <>_CAD.*, <>_Mask.*, <>_PartNamesToPixelMap.json
    real_style2 = [p for p in files if p.stem.lower().endswith("_real") and p.suffix.lower() in IMAGE_EXTS]
    cad_style2 = [p for p in files if p.stem.lower().endswith("_cad") and p.suffix.lower() in IMAGE_EXTS]
    mask_style2 = [p for p in files if p.stem.lower().endswith("_mask") and p.suffix.lower() in IMAGE_EXTS]
    json_style2 = [p for p in json_files if p.stem.lower().endswith("_partnamestopixelmap")]

    cases: list[CasePaths] = []

    if real_style2:
        for real_p in real_style2:
            prefix = real_p.stem[:-5]  # strip _Real / _real
            cad_p = _match_by_prefix(cad_style2, prefix, "_cad") or (cad_style2[0] if cad_style2 else None)
            mask_p = _match_by_prefix(mask_style2, prefix, "_mask") or (mask_style2[0] if mask_style2 else None)
            json_p = (
                _match_by_prefix(json_style2, prefix, "_partnamestopixelmap")
                or (json_style2[0] if json_style2 else json_files[0])
            )
            if cad_p and mask_p and json_p:
                rel_dir = directory.relative_to(root_dir)
                case_name = prefix if str(rel_dir) == "." else f"{rel_dir.as_posix().replace('/', '_')}_{prefix}"
                cases.append(CasePaths(case_name, real_p, cad_p, mask_p, json_p))
        return cases

    # Style 1: BG_*.png, FG_*.png, Mask_*.bmp/png, *.json
    real_style1 = [p for p in files if p.stem.lower().startswith("bg_") and p.suffix.lower() in IMAGE_EXTS]
    cad_style1 = [p for p in files if p.stem.lower().startswith("fg_") and p.suffix.lower() in IMAGE_EXTS]
    mask_style1 = [p for p in files if p.stem.lower().startswith("mask_") and p.suffix.lower() in IMAGE_EXTS]

    if real_style1 and cad_style1 and mask_style1:
        cad_p = cad_style1[0]
        mask_p = mask_style1[0]
        json_p = json_files[0]
        rel_dir = directory.relative_to(root_dir)
        for real_p in real_style1:
            if str(rel_dir) == ".":
                case_name = real_p.stem
            elif len(real_style1) == 1:
                case_name = rel_dir.as_posix().replace("/", "_")
            else:
                case_name = f"{rel_dir.as_posix().replace('/', '_')}_{real_p.stem}"
            cases.append(CasePaths(case_name, real_p, cad_p, mask_p, json_p))

    return cases


def _match_by_prefix(candidates: list[Path], prefix: str, suffix: str) -> Path | None:
    target = f"{prefix}{suffix}".lower()
    for p in candidates:
        if p.stem.lower() == target:
            return p
    return None


def discover_cases(data_dir: Path | str) -> list[CasePaths]:
    """Auto-discover all inspection cases under data_dir."""
    root = Path(data_dir)
    if not root.is_dir():
        raise DataDiscoveryError(f"Data directory does not exist: {root}")

    dirs = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    cases: list[CasePaths] = []
    for d in dirs:
        cases.extend(_find_cases_in_dir(d, root))

    if not cases:
        raise DataDiscoveryError(
            f"No valid inspection cases found under {root}. "
            "Expected BG_/FG_/Mask_/JSON or <>_Real/<>_CAD/<>_Mask/<>_PartNamesToPixelMap.json."
        )
    return cases
