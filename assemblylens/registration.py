"""CAD-to-real registration: global affine ECC on edge maps and per-part local shift search."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from assemblylens.io import PartSpec

logger = logging.getLogger(__name__)


@dataclass
class RegistrationResult:
    """Outputs and diagnostics from global ECC and per-part local registration."""

    warp_matrix: np.ndarray  # 2x3 affine matrix mapping CAD -> Real at working resolution
    ecc_correlation: float
    ecc_converged: bool
    global_tx: float
    global_ty: float
    cad_aligned: np.ndarray
    mask_globally_aligned: np.ndarray
    mask_locally_aligned: np.ndarray
    part_shifts: dict[int, tuple[int, int]] = field(default_factory=dict)
    part_masks_aligned: dict[int, np.ndarray] = field(default_factory=dict)


def _compute_edge_energy_map(
    rgb: np.ndarray,
    blur_ksize: int = 5,
    canny_low: int = 35,
    canny_high: int = 110,
) -> np.ndarray:
    """Compute a smooth float32 edge-energy map in [0, 1] for ECC alignment."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    gray = clahe.apply(gray)
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    smoothed = cv2.GaussianBlur(gray, (k, k), 0)

    canny = cv2.Canny(smoothed, canny_low, canny_high).astype(np.float32) / 255.0
    canny_smooth = cv2.GaussianBlur(canny, (9, 9), 2.0)

    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    p99 = float(np.percentile(mag, 99)) if mag.size else 1.0
    mag_norm = np.clip(mag / max(p99, 1e-6), 0.0, 1.0)
    mag_smooth = cv2.GaussianBlur(mag_norm, (7, 7), 1.5)

    combined = 0.6 * canny_smooth + 0.4 * mag_smooth
    max_val = float(combined.max())
    if max_val > 1e-6:
        combined = combined / max_val
    return combined.astype(np.float32)


def register_global_ecc(
    cad_work: np.ndarray,
    real_work: np.ndarray,
    mask_work: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, float, bool]:
    """Estimate global affine transform from CAD space to Real space using ECC on edge maps."""
    reg_cfg = cfg.get("registration", {})
    blur_ksize = int(reg_cfg.get("ecc_edge_blur_ksize", 5))
    canny_low = int(reg_cfg.get("ecc_canny_low", 40))
    canny_high = int(reg_cfg.get("ecc_canny_high", 120))
    max_iter = int(reg_cfg.get("ecc_max_iter", 200))
    eps = float(reg_cfg.get("ecc_eps", 1.0e-6))
    motion_name = str(reg_cfg.get("ecc_motion_type", "affine")).lower()

    motion_map = {
        "affine": cv2.MOTION_AFFINE,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "translation": cv2.MOTION_TRANSLATION,
    }
    motion_type = motion_map.get(motion_name, cv2.MOTION_AFFINE)

    cad_edge = _compute_edge_energy_map(cad_work, blur_ksize, canny_low, canny_high)
    real_edge = _compute_edge_energy_map(real_work, blur_ksize, canny_low, canny_high)

    # Focus ECC on the assembly foreground mask (dilated) to limit background bed distraction
    fg_bin = (mask_work > 0).astype(np.uint8) * 255
    if np.any(fg_bin > 0):
        fg_mask = cv2.dilate(fg_bin, np.ones((31, 31), np.uint8), iterations=1)
    else:
        fg_mask = None

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)
    warp_matrix = np.eye(2, 3, dtype=np.float32)

    for attempt_motion in (motion_type, cv2.MOTION_EUCLIDEAN, cv2.MOTION_TRANSLATION):
        warp_try = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp_out = cv2.findTransformECC(
                templateImage=cad_edge,
                inputImage=real_edge,
                warpMatrix=warp_try,
                motionType=attempt_motion,
                criteria=criteria,
                inputMask=fg_mask,
            )
            logger.info(
                "Global ECC (%s) converged: cc=%.4f, tx=%.2f, ty=%.2f",
                attempt_motion,
                cc,
                float(warp_out[0, 2]),
                float(warp_out[1, 2]),
            )
            return warp_out.astype(np.float32), float(cc), True
        except cv2.error as exc:
            logger.warning("Global ECC attempt (%s) failed: %s", attempt_motion, exc)

    logger.warning("Global ECC did not converge; falling back to identity transform.")
    return warp_matrix, 0.0, False


def warp_to_real_frame(
    cad_img: np.ndarray,
    mask_img: np.ndarray,
    warp_matrix: np.ndarray,
    target_shape_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Warp CAD image (bilinear) and mask (nearest-neighbour) into the real image frame."""
    h, w = target_shape_hw
    # In OpenCV, findTransformECC(template=cad, input=real) finds M such that
    # template(x) ~ input(M * x), so warping template -> input uses warpAffine WITHOUT WARP_INVERSE_MAP.
    cad_aligned = cv2.warpAffine(
        cad_img,
        warp_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    mask_aligned = cv2.warpAffine(
        mask_img.astype(np.int32),
        warp_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cad_aligned, mask_aligned


def _boundary_band_coords(part_mask: np.ndarray, band_px: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return (ys, xs) of the part's boundary band, staying inside or tight around small parts."""
    u8 = part_mask.astype(np.uint8)
    k = max(3, band_px | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(u8, kernel, iterations=1)
    if np.any(eroded):
        band = (u8 > 0) & (eroded == 0)
    else:
        # Very small part: use outer 1-px rim + part itself
        dilated = cv2.dilate(u8, np.ones((3, 3), np.uint8), iterations=1)
        band = dilated > 0
    ys, xs = np.nonzero(band)
    return ys, xs


def _local_shift_for_part(
    part_mask: np.ndarray,
    real_chamfer: np.ndarray,
    real_grad_norm: np.ndarray,
    radius: int,
    step: int,
    band_px: int,
) -> tuple[int, int]:
    """Find local integer shift (dx, dy) in [-radius, +radius] maximizing edge alignment."""
    if radius <= 0 or not np.any(part_mask):
        return 0, 0

    ys, xs = _boundary_band_coords(part_mask, band_px=band_px)
    if ys.size == 0:
        return 0, 0

    # Deterministic subsampling for very large parts so shift search stays sub-millisecond
    if ys.size > 1200:
        idx = np.linspace(0, ys.size - 1, 1200, dtype=int)
        ys = ys[idx]
        xs = xs[idx]

    h, w = real_chamfer.shape
    combined_map = 0.6 * real_chamfer + 0.4 * real_grad_norm

    def eval_shift(dx: int, dy: int) -> float:
        ny = ys + dy
        nx = xs + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        if not np.any(valid):
            return -1.0
        score = float(combined_map[ny[valid], nx[valid]].mean())
        # Mild regularization prevents absent parts from drifting to spurious distant edges
        reg = 0.025 * ((dx * dx + dy * dy) / float(max(radius * radius, 1)))
        return score - reg

    best_dx, best_dy = 0, 0
    best_score = eval_shift(0, 0)

    coarse_step = max(1, step)
    for dy in range(-radius, radius + 1, coarse_step):
        for dx in range(-radius, radius + 1, coarse_step):
            s = eval_shift(dx, dy)
            if s > best_score:
                best_score = s
                best_dx, best_dy = dx, dy

    if coarse_step > 1:
        cx, cy = best_dx, best_dy
        for dy in range(max(-radius, cy - coarse_step), min(radius, cy + coarse_step) + 1):
            for dx in range(max(-radius, cx - coarse_step), min(radius, cx + coarse_step) + 1):
                s = eval_shift(dx, dy)
                if s > best_score:
                    best_score = s
                    best_dx, best_dy = dx, dy

    return best_dx, best_dy


def shift_binary_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift a boolean mask by integer (dx, dy) with zero padding."""
    if dx == 0 and dy == 0:
        return mask.copy()
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    if src_y1 <= src_y0 or src_x1 <= src_x0:
        return out
    dst_y0 = src_y0 + dy
    dst_y1 = src_y1 + dy
    dst_x0 = src_x0 + dx
    dst_x1 = src_x1 + dx
    out[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return out


def run_registration(
    cad_work: np.ndarray,
    real_work: np.ndarray,
    mask_work: np.ndarray,
    parts: list[PartSpec],
    cfg: dict[str, Any],
) -> RegistrationResult:
    """Run global ECC alignment followed by per-part local shift refinement."""
    reg_cfg = cfg.get("registration", {})
    cues_cfg = cfg.get("cues", {})
    parts_cfg = cfg.get("parts", {})

    radius = int(reg_cfg.get("local_search_radius_px", 12))
    step = int(reg_cfg.get("local_search_step_px", 2))
    min_area = int(parts_cfg.get("min_area_px", 2))
    band_px = int(parts_cfg.get("boundary_band_px", 3))
    canny_low = int(cues_cfg.get("canny_low", 50))
    canny_high = int(cues_cfg.get("canny_high", 150))
    chamfer_sigma = float(cues_cfg.get("chamfer_sigma_px", 3.0))

    warp_matrix, cc, converged = register_global_ecc(cad_work, real_work, mask_work, cfg)
    h, w = real_work.shape[:2]
    cad_aligned, mask_global = warp_to_real_frame(cad_work, mask_work, warp_matrix, (h, w))

    # Precompute real edge maps once (CLAHE-enhanced) for fast per-part local shift search
    real_gray = cv2.cvtColor(real_work, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    real_eq = clahe.apply(real_gray)
    real_blur = cv2.GaussianBlur(real_eq, (3, 3), 0)
    gx = cv2.Sobel(real_blur.astype(np.float32) / 255.0, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(real_blur.astype(np.float32) / 255.0, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    fg_pixels = mag[mask_global > 0]
    p95 = float(np.percentile(fg_pixels, 95)) if fg_pixels.size > 100 else float(np.percentile(mag, 95))
    real_grad_norm = np.clip(mag / max(p95, 1e-6), 0.0, 1.0).astype(np.float32)

    edges = cv2.Canny(real_blur, canny_low, canny_high)
    inv_edges = (edges == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5)
    real_chamfer = np.exp(-(dist * dist) / (2.0 * max(chamfer_sigma, 0.5) ** 2)).astype(np.float32)

    part_shifts: dict[int, tuple[int, int]] = {}
    part_masks_aligned: dict[int, np.ndarray] = {}
    part_areas: list[tuple[int, int]] = []

    for part in parts:
        sid = part.stencil_value
        if sid <= 0:
            continue
        pmask = mask_global == sid
        area = int(np.count_nonzero(pmask))
        if area < min_area:
            part_shifts[sid] = (0, 0)
            part_masks_aligned[sid] = pmask
            continue
        dx, dy = _local_shift_for_part(pmask, real_chamfer, real_grad_norm, radius, step, band_px)
        part_shifts[sid] = (dx, dy)
        shifted = shift_binary_mask(pmask, dx, dy)
        part_masks_aligned[sid] = shifted
        part_areas.append((area, sid))
        logger.info(
            "Local shift part='%s' (stencil=%d, area=%d): dx=%+d px, dy=%+d px",
            part.name,
            sid,
            area,
            dx,
            dy,
        )

    # Compose locally aligned label mask (draw largest parts first so small parts stay on top)
    mask_local = np.zeros_like(mask_global, dtype=np.int32)
    for _, sid in sorted(part_areas, reverse=True):
        mask_local[part_masks_aligned[sid]] = sid

    return RegistrationResult(
        warp_matrix=warp_matrix,
        ecc_correlation=cc,
        ecc_converged=converged,
        global_tx=float(warp_matrix[0, 2]),
        global_ty=float(warp_matrix[1, 2]),
        cad_aligned=cad_aligned,
        mask_globally_aligned=mask_global,
        mask_locally_aligned=mask_local,
        part_shifts=part_shifts,
        part_masks_aligned=part_masks_aligned,
    )
