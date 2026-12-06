"""Feature extraction and per-part visual verification cues.

Cues implemented:
1. Contour Evidence: measures real-image normalized gradient magnitude and
   exponential Canny-edge chamfer proximity along the part's mask boundary band.
2. Structural Similarity: computes colour-invariant unsigned HOG-style
   gradient-orientation cosine similarity between the aligned CAD ROI and real ROI.
3. Null-Distribution Z-Score: evaluates the combined local match score across 200
   deterministically sampled random spatial shifts of the part template (excluding
   a radius around the true position) to produce a statistical z-score.
4. Optional DINOv2 Patch Similarity (--use-dino): cosine similarity of pooled
   DINOv2 patch embeddings when locally cached weights and PyTorch are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from assemblylens.exceptions import ScoringError
from assemblylens.io import PartSpec
from assemblylens.registration import RegistrationResult


@dataclass
class PrecomputedMaps:
    """Image-wide feature maps computed once per case at working resolution."""

    real_grad_norm: np.ndarray   # (H, W) float32 in [0, 1]
    cad_grad_norm: np.ndarray    # (H, W) float32 in [0, 1]
    real_chamfer: np.ndarray     # (H, W) float32 in [0, 1]
    hog_map_real: np.ndarray     # (H, W, nbins) float32
    hog_map_cad: np.ndarray      # (H, W, nbins) float32
    hog_map_real_4x: np.ndarray  # (H//4, W//4, nbins) float32 for fast large-ROI null sampling
    hog_map_cad_4x: np.ndarray   # (H//4, W//4, nbins) float32 for fast large-ROI null sampling


@dataclass
class PartCueFeatures:
    """Raw cue measurements extracted for a single part."""

    part: PartSpec
    area_work_px: int
    area_full_px: int
    visible: bool
    is_tiny: bool
    is_large: bool
    local_shift_dx: int
    local_shift_dy: int
    grad_mean: float
    chamfer_score: float
    contour_score: float
    structural_score: float
    raw_match_score: float
    null_mean: float
    null_std: float
    null_z: float
    dino_score: float | None = None


def _build_orientation_map(gray: np.ndarray, nbins: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Build unsigned gradient magnitude and soft-binned orientation histogram map (H, W, nbins)."""
    blur = cv2.GaussianBlur(gray.astype(np.float32) / 255.0, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    # Unsigned orientation in [0, pi) handles CAD-to-real edge polarity inversions
    theta = np.mod(np.arctan2(gy, gx), np.pi)

    bin_f = (theta / np.pi) * nbins
    b0 = np.floor(bin_f).astype(np.int32) % nbins
    b1 = (b0 + 1) % nbins
    w1 = (bin_f - np.floor(bin_f)).astype(np.float32)
    w0 = 1.0 - w1

    h, w = gray.shape
    hog_map = np.zeros((h, w, nbins), dtype=np.float32)
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    np.add.at(hog_map, (ys, xs, b0), mag * w0)
    np.add.at(hog_map, (ys, xs, b1), mag * w1)
    return mag, hog_map


def precompute_feature_maps(
    real_work: np.ndarray,
    cad_aligned: np.ndarray,
    cfg: dict[str, Any],
    fg_mask: np.ndarray | None = None,
) -> PrecomputedMaps:
    """Precompute CLAHE-normalized gradient, Canny chamfer proximity, and HOG orientation maps."""
    cues_cfg = cfg.get("cues", {})
    canny_low = int(cues_cfg.get("canny_low", 35))
    canny_high = int(cues_cfg.get("canny_high", 110))
    chamfer_sigma = float(cues_cfg.get("chamfer_sigma_px", 3.0))
    nbins = int(cues_cfg.get("hog_nbins", 9))

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    real_gray = clahe.apply(cv2.cvtColor(real_work, cv2.COLOR_RGB2GRAY))
    cad_gray = clahe.apply(cv2.cvtColor(cad_aligned, cv2.COLOR_RGB2GRAY))

    mag_real, hog_real = _build_orientation_map(real_gray, nbins=nbins)
    mag_cad, hog_cad = _build_orientation_map(cad_gray, nbins=nbins)

    if fg_mask is not None and np.count_nonzero(fg_mask) > 100:
        p95 = float(np.percentile(mag_real[fg_mask], 95))
        p95_cad = float(np.percentile(mag_cad[fg_mask], 95))
    else:
        p95 = float(np.percentile(mag_real, 95)) if mag_real.size else 1.0
        p95_cad = float(np.percentile(mag_cad, 95)) if mag_cad.size else 1.0
    real_grad_norm = np.clip(mag_real / max(p95, 1e-6), 0.0, 1.0).astype(np.float32)
    cad_grad_norm = np.clip(mag_cad / max(p95_cad, 1e-6), 0.0, 1.0).astype(np.float32)

    real_blur = cv2.GaussianBlur(real_gray, (3, 3), 0)
    edges = cv2.Canny(real_blur, canny_low, canny_high)
    inv_edges = (edges == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5)
    real_chamfer = np.exp(-(dist * dist) / (2.0 * max(chamfer_sigma, 0.5) ** 2)).astype(np.float32)

    h, w = real_gray.shape
    w4 = max(1, w // 4)
    h4 = max(1, h // 4)
    hog_real_4x = _resize_multichannel_area(hog_real, w4, h4)
    hog_cad_4x = _resize_multichannel_area(hog_cad, w4, h4)

    return PrecomputedMaps(
        real_grad_norm=real_grad_norm,
        cad_grad_norm=cad_grad_norm,
        real_chamfer=real_chamfer,
        hog_map_real=hog_real,
        hog_map_cad=hog_cad,
        hog_map_real_4x=hog_real_4x,
        hog_map_cad_4x=hog_cad_4x,
    )


def _extract_part_rois(
    part_mask: np.ndarray,
    other_parts_mask: np.ndarray,
    is_large: bool,
    roi_dilation_px: int,
    band_px: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Compute cropped (roi_mask, boundary_band, bbox=(y0, y1, x0, x1)).

    For large parts, strictly use own mask pixels and outer boundary (excluding
    pixels near smaller parts on top) so smaller parts do not leak into the score.
    """
    u8 = part_mask.astype(np.uint8)
    k_band = max(3, band_px | 1)
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_band, k_band))

    if is_large:
        # Strict own-mask ROI; exclude inner boundaries shared with smaller parts on top
        roi_full = part_mask.copy()
        eroded = cv2.erode(u8, band_kernel, iterations=1)
        other_rim = cv2.dilate(other_parts_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        raw_band = (u8 > 0) & (eroded == 0)
        clean_band = raw_band & (~other_rim)
        boundary_full = clean_band if np.count_nonzero(clean_band) >= 20 else raw_band
    else:
        k_dil = max(3, (roi_dilation_px * 2 + 1) | 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
        dilated = cv2.dilate(u8, dil_kernel, iterations=1) > 0
        # Exclude pixels owned by other distinct parts while preserving this part itself
        roi_full = (dilated & (~other_parts_mask)) | part_mask

        eroded = cv2.erode(u8, band_kernel, iterations=1)
        if np.any(eroded):
            boundary_full = (u8 > 0) & (eroded == 0)
        else:
            # Tiny part: use tight 1-px outer ring + part pixels
            tight = cv2.dilate(u8, np.ones((3, 3), np.uint8), iterations=1) > 0
            boundary_full = tight

    ys, xs = np.nonzero(roi_full | boundary_full)
    h, w = part_mask.shape
    y0 = max(0, int(ys.min()))
    y1 = min(h, int(ys.max()) + 1)
    x0 = max(0, int(xs.min()))
    x1 = min(w, int(xs.max()) + 1)

    return roi_full[y0:y1, x0:x1], boundary_full[y0:y1, x0:x1], (y0, y1, x0, x1)


def _resize_multichannel_area(arr: np.ndarray, nw: int, nh: int) -> np.ndarray:
    """Resize a (H, W, C) float32 array with INTER_AREA across chunks of <=4 channels."""
    c = arr.shape[2]
    if c <= 4:
        res = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        return res[:, :, None] if res.ndim == 2 else res
    parts = []
    for start in range(0, c, 4):
        chunk = arr[:, :, start : start + 4]
        r = cv2.resize(chunk, (nw, nh), interpolation=cv2.INTER_AREA)
        if r.ndim == 2:
            r = r[:, :, None]
        parts.append(r)
    return np.concatenate(parts, axis=2)


def _compute_cell_hog_descriptor(
    hog_slice: np.ndarray,
    roi_mask: np.ndarray,
    cell_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate (h, w, nbins) orientation map into raw and zero-centered cell-HOG vectors."""
    h, w, nbins = hog_slice.shape
    if max(h, w) > 96 and not (hog_slice.shape[0] == roi_mask.shape[0] and max(h, w) <= 128):
        stride = max(1, max(h, w) // 96)
        hog_slice = hog_slice[::stride, ::stride]
        roi_mask = roi_mask[::stride, ::stride]
        h, w = hog_slice.shape[:2]

    masked = hog_slice * roi_mask[:, :, None].astype(np.float32)

    eff_cell = max(cell_size, max(h, w) // 12) if max(h, w) > 48 else cell_size
    eff_cell = max(1, min(eff_cell, max(h, w)))

    ny = max(1, int(np.ceil(h / eff_cell)))
    nx = max(1, int(np.ceil(w / eff_cell)))
    pad_h = ny * eff_cell - h
    pad_w = nx * eff_cell - w
    if pad_h > 0 or pad_w > 0:
        masked = np.pad(masked, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")

    cells = masked.reshape(ny, eff_cell, nx, eff_cell, nbins).sum(axis=(1, 3))
    cells_flat = cells.reshape(-1, nbins)
    norms = np.linalg.norm(cells_flat, axis=1, keepdims=True)
    cells_norm = np.where(norms > 1e-8, cells_flat / np.maximum(norms, 1e-8), 0.0)

    # Zero-centered per active cell to suppress non-negative baseline inflation on clutter
    active = norms[:, 0] > 1e-8
    cells_centered = np.zeros_like(cells_norm)
    if np.any(active):
        cells_centered[active] = cells_norm[active] - cells_norm[active].mean(axis=1, keepdims=True)

    vec_raw = cells_norm.reshape(-1).astype(np.float32)
    vec_cen = cells_centered.reshape(-1).astype(np.float32)
    return vec_raw, vec_cen


def _hog_similarity(
    cad_pair: tuple[np.ndarray, np.ndarray],
    real_pair: tuple[np.ndarray, np.ndarray],
) -> float:
    """Combine standard HOG cosine similarity with zero-centered directional similarity."""
    c_raw, c_cen = cad_pair
    r_raw, r_cen = real_pair
    nc = float(np.linalg.norm(c_raw))
    nr = float(np.linalg.norm(r_raw))
    cos_raw = float(np.clip(np.dot(c_raw, r_raw) / (nc * nr), 0.0, 1.0)) if (nc > 1e-8 and nr > 1e-8) else 0.0

    ncc = float(np.linalg.norm(c_cen))
    nrc = float(np.linalg.norm(r_cen))
    cos_cen = float(np.clip(np.dot(c_cen, r_cen) / (ncc * nrc), 0.0, 1.0)) if (ncc > 1e-8 and nrc > 1e-8) else 0.0
    return 0.5 * cos_raw + 0.5 * cos_cen


def _compute_dino_roi_similarity(
    cad_roi: np.ndarray,
    real_roi: np.ndarray,
) -> float:
    """Optional DINOv2 patch-feature cosine similarity using local cache only (no network)."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ScoringError(
            "--use-dino requires PyTorch (optional extra). Install torch or omit --use-dino."
        ) from exc

    hub_dir = torch.hub.get_dir()
    repo_candidates = [
        p for p in (
            f"{hub_dir}/facebookresearch_dinov2_main",
        )
    ]
    import os
    local_repo = next((p for p in repo_candidates if os.path.isdir(p)), None)
    if local_repo is None:
        raise ScoringError(
            "DINOv2 local cache not found in torch hub directory. "
            "AssemblyLens never downloads weights at runtime; pre-cache dinov2_vits14 or omit --use-dino."
        )
    model = torch.hub.load(local_repo, "dinov2_vits14", source="local")
    model.eval()

    def preprocess(rgb: np.ndarray) -> Any:
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (resized - mean) / std
        return torch.from_numpy(normed.transpose(2, 0, 1)).unsqueeze(0)

    with torch.no_grad():
        f_cad = model.forward_features(preprocess(cad_roi))["x_norm_patchtokens"].mean(dim=1)
        f_real = model.forward_features(preprocess(real_roi))["x_norm_patchtokens"].mean(dim=1)
        sim = float(F.cosine_similarity(f_cad, f_real).item())
    return float(np.clip((sim + 1.0) * 0.5, 0.0, 1.0))


def extract_part_cues(
    part: PartSpec,
    part_mask: np.ndarray,
    other_parts_mask: np.ndarray,
    maps: PrecomputedMaps,
    reg_result: RegistrationResult,
    real_work: np.ndarray,
    scale_factor: float,
    cfg: dict[str, Any],
    use_dino: bool = False,
) -> PartCueFeatures:
    """Compute all visual presence cues and 200-sample null-distribution z-score for a part."""
    parts_cfg = cfg.get("parts", {})
    cues_cfg = cfg.get("cues", {})

    min_area = int(parts_cfg.get("min_area_px", 2))
    tiny_area = int(parts_cfg.get("tiny_area_px", 25))
    large_area = int(parts_cfg.get("large_area_px", 4000))
    roi_dilation = int(parts_cfg.get("roi_dilation_px", 8))
    band_px = int(parts_cfg.get("boundary_band_px", 3))

    hog_cell_size = int(cues_cfg.get("hog_cell_size", 8))
    null_samples = int(cues_cfg.get("null_samples", 200))
    excl_radius = float(cues_cfg.get("null_exclusion_radius_px", 16))
    seed = int(cfg.get("random_seed", 42))

    area_work = int(np.count_nonzero(part_mask))
    area_full = int(round(area_work / max(scale_factor * scale_factor, 1e-8)))
    dx, dy = reg_result.part_shifts.get(part.stencil_value, (0, 0))

    if area_work < min_area:
        return PartCueFeatures(
            part=part,
            area_work_px=area_work,
            area_full_px=area_full,
            visible=False,
            is_tiny=False,
            is_large=False,
            local_shift_dx=dx,
            local_shift_dy=dy,
            grad_mean=0.0,
            chamfer_score=0.0,
            contour_score=0.0,
            structural_score=0.0,
            raw_match_score=0.0,
            null_mean=0.0,
            null_std=0.0,
            null_z=0.0,
            dino_score=None,
        )

    is_tiny = area_work < tiny_area
    is_large = area_work >= large_area

    roi_mask, boundary_band, (y0, y1, x0, x1) = _extract_part_rois(
        part_mask=part_mask,
        other_parts_mask=other_parts_mask,
        is_large=is_large,
        roi_dilation_px=roi_dilation,
        band_px=band_px,
    )

    # 1. Contour evidence along boundary band (+ interior CAD ridges for solid fasteners)
    by_rel, bx_rel = np.nonzero(boundary_band)
    if by_rel.size > 800:
        sub_idx = np.linspace(0, by_rel.size - 1, 800, dtype=int)
        by_rel = by_rel[sub_idx]
        bx_rel = bx_rel[sub_idx]
    by_abs = by_rel + y0
    bx_abs = bx_rel + x0

    grad_mean = float(maps.real_grad_norm[by_abs, bx_abs].mean())
    chamfer_score = float(maps.real_chamfer[by_abs, bx_abs].mean())
    boundary_contour = 0.4 * grad_mean + 0.6 * chamfer_score

    # Check interior CAD structure inside eroded mask (catches empty holes / altered bolt heads)
    if not is_large and area_work >= 120:
        inner = cv2.erode(part_mask[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cad_inner_grad = maps.cad_grad_norm[y0:y1, x0:x1]
        iy_rel, ix_rel = np.nonzero(inner & (cad_inner_grad > 0.20))
        if iy_rel.size >= 12:
            if iy_rel.size > 500:
                idx_i = np.linspace(0, iy_rel.size - 1, 500, dtype=int)
                iy_rel = iy_rel[idx_i]
                ix_rel = ix_rel[idx_i]
            iy_abs = iy_rel + y0
            ix_abs = ix_rel + x0
            in_grad = float(maps.real_grad_norm[iy_abs, ix_abs].mean())
            in_cham = float(maps.real_chamfer[iy_abs, ix_abs].mean())
            contour_score = 0.65 * boundary_contour + 0.35 * (0.4 * in_grad + 0.6 * in_cham)
        else:
            contour_score = boundary_contour
    else:
        contour_score = boundary_contour

    # 2. Structural similarity (colour-invariant unsigned HOG cosine + centered similarity)
    use_4x = max(y1 - y0, x1 - x0) > 128
    if use_4x:
        q_y0, q_y1 = y0 // 4, max(y0 // 4 + 1, y1 // 4)
        q_x0, q_x1 = x0 // 4, max(x0 // 4 + 1, x1 // 4)
        q_y1 = min(q_y1, maps.hog_map_cad_4x.shape[0])
        q_x1 = min(q_x1, maps.hog_map_cad_4x.shape[1])
        q_mask = cv2.resize(
            roi_mask.astype(np.float32),
            (q_x1 - q_x0, q_y1 - q_y0),
            interpolation=cv2.INTER_AREA,
        ) > 0
        q_cell = max(2, hog_cell_size // 4)
        cad_vec = _compute_cell_hog_descriptor(
            maps.hog_map_cad_4x[q_y0:q_y1, q_x0:q_x1], q_mask, q_cell
        )
        real_vec = _compute_cell_hog_descriptor(
            maps.hog_map_real_4x[q_y0:q_y1, q_x0:q_x1], q_mask, q_cell
        )
    else:
        cad_vec = _compute_cell_hog_descriptor(maps.hog_map_cad[y0:y1, x0:x1], roi_mask, hog_cell_size)
        real_vec = _compute_cell_hog_descriptor(maps.hog_map_real[y0:y1, x0:x1], roi_mask, hog_cell_size)
    structural_score = _hog_similarity(cad_vec, real_vec)

    raw_match = 0.35 * contour_score + 0.65 * structural_score

    # 3. Null-distribution z-score over 200 random shifts excluding true location +/- r
    rng = np.random.Generator(np.random.PCG64(seed + part.stencil_value * 1009))
    h_img, w_img = maps.real_chamfer.shape
    roi_h = y1 - y0
    roi_w = x1 - x0

    # Allow shifts across the image while keeping enough of the part in-bounds
    min_sx = -x0 - int(0.4 * roi_w) if roi_w > int(0.5 * w_img) else -x0
    max_sx = (w_img - x1) + int(0.4 * roi_w) if roi_w > int(0.5 * w_img) else (w_img - x1)
    min_sy = -y0 - int(0.4 * roi_h) if roi_h > int(0.5 * h_img) else -y0
    max_sy = (h_img - y1) + int(0.4 * roi_h) if roi_h > int(0.5 * h_img) else (h_img - y1)

    h4, w4 = maps.hog_map_real_4x.shape[:2]
    null_scores: list[float] = []
    attempts = 0
    max_attempts = null_samples * 15
    while len(null_scores) < null_samples and attempts < max_attempts:
        attempts += 1
        sx = int(rng.integers(min_sx, max(min_sx + 1, max_sx + 1)))
        sy = int(rng.integers(min_sy, max(min_sy + 1, max_sy + 1)))
        if (sx * sx + sy * sy) <= (excl_radius * excl_radius):
            continue

        # Boundary points inside image
        nby = by_abs + sy
        nbx = bx_abs + sx
        b_valid = (nby >= 0) & (nby < h_img) & (nbx >= 0) & (nbx < w_img)
        if np.count_nonzero(b_valid) < max(3, int(0.35 * by_abs.size)):
            continue

        c_grad = float(maps.real_grad_norm[nby[b_valid], nbx[b_valid]].mean())
        c_cham = float(maps.real_chamfer[nby[b_valid], nbx[b_valid]].mean())
        c_null = 0.4 * c_grad + 0.6 * c_cham

        # Shifted HOG ROI (clip to image bounds and keep aligned sub-mask)
        if use_4x:
            sy4, sx4 = sy // 4, sx // 4
            ny0 = max(0, q_y0 + sy4)
            ny1 = min(h4, q_y1 + sy4)
            nx0 = max(0, q_x0 + sx4)
            nx1 = min(w4, q_x1 + sx4)
            qh, qw = q_y1 - q_y0, q_x1 - q_x0
            if (ny1 - ny0) < max(1, qh // 3) or (nx1 - nx0) < max(1, qw // 3):
                continue
            my0 = ny0 - (q_y0 + sy4)
            my1 = my0 + (ny1 - ny0)
            mx0 = nx0 - (q_x0 + sx4)
            mx1 = mx0 + (nx1 - nx0)
            if ny0 == q_y0 + sy4 and ny1 == q_y1 + sy4 and nx0 == q_x0 + sx4 and nx1 == q_x1 + sx4:
                r_vec = _compute_cell_hog_descriptor(maps.hog_map_real_4x[ny0:ny1, nx0:nx1], q_mask, q_cell)
                s_null = _hog_similarity(cad_vec, r_vec)
            else:
                sub_mask = q_mask[my0:my1, mx0:mx1]
                c_sub = _compute_cell_hog_descriptor(
                    maps.hog_map_cad_4x[q_y0 + my0 : q_y0 + my1, q_x0 + mx0 : q_x0 + mx1],
                    sub_mask,
                    q_cell,
                )
                r_sub = _compute_cell_hog_descriptor(
                    maps.hog_map_real_4x[ny0:ny1, nx0:nx1],
                    sub_mask,
                    q_cell,
                )
                s_null = _hog_similarity(c_sub, r_sub)
        else:
            ny0 = max(0, y0 + sy)
            ny1 = min(h_img, y1 + sy)
            nx0 = max(0, x0 + sx)
            nx1 = min(w_img, x1 + sx)
            if (ny1 - ny0) < max(1, roi_h // 3) or (nx1 - nx0) < max(1, roi_w // 3):
                continue

            my0 = ny0 - (y0 + sy)
            my1 = my0 + (ny1 - ny0)
            mx0 = nx0 - (x0 + sx)
            mx1 = mx0 + (nx1 - nx0)

            if ny0 == y0 + sy and ny1 == y1 + sy and nx0 == x0 + sx and nx1 == x1 + sx:
                r_vec = _compute_cell_hog_descriptor(maps.hog_map_real[ny0:ny1, nx0:nx1], roi_mask, hog_cell_size)
                s_null = _hog_similarity(cad_vec, r_vec)
            else:
                sub_mask = roi_mask[my0:my1, mx0:mx1]
                c_sub = _compute_cell_hog_descriptor(
                    maps.hog_map_cad[y0 + my0 : y0 + my1, x0 + mx0 : x0 + mx1],
                    sub_mask,
                    hog_cell_size,
                )
                r_sub = _compute_cell_hog_descriptor(
                    maps.hog_map_real[ny0:ny1, nx0:nx1],
                    sub_mask,
                    hog_cell_size,
                )
                s_null = _hog_similarity(c_sub, r_sub)

        null_scores.append(0.35 * c_null + 0.65 * s_null)

    if null_scores:
        null_arr = np.asarray(null_scores, dtype=np.float32)
        null_mean = float(null_arr.mean())
        null_std = max(float(null_arr.std()), 1e-3)
        null_z = (raw_match - null_mean) / null_std
    else:
        null_mean = raw_match
        null_std = 1.0
        null_z = 0.0

    dino_score: float | None = None
    if use_dino:
        dino_score = _compute_dino_roi_similarity(
            reg_result.cad_aligned[y0:y1, x0:x1],
            real_work[y0:y1, x0:x1],
        )

    return PartCueFeatures(
        part=part,
        area_work_px=area_work,
        area_full_px=area_full,
        visible=True,
        is_tiny=is_tiny,
        is_large=is_large,
        local_shift_dx=dx,
        local_shift_dy=dy,
        grad_mean=grad_mean,
        chamfer_score=chamfer_score,
        contour_score=contour_score,
        structural_score=structural_score,
        raw_match_score=raw_match,
        null_mean=null_mean,
        null_std=null_std,
        null_z=null_z,
        dino_score=dino_score,
    )
