"""Full-resolution visual overlays, leader-line labels, side-by-side summary, and reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from assemblylens.decision import PartDecision, PartStatus
from assemblylens.io import LoadedCase
from assemblylens.registration import RegistrationResult, shift_binary_mask

DEFAULT_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    PartStatus.PRESENT.value: (34, 197, 94),
    PartStatus.ABSENT.value: (239, 68, 68),
    PartStatus.UNCERTAIN.value: (245, 158, 11),
    PartStatus.NOT_VISIBLE.value: (148, 163, 184),
}


def _get_status_color(status: PartStatus, cfg: dict[str, Any]) -> tuple[int, int, int]:
    colors = cfg.get("viz", {}).get("colors_rgb", {})
    raw = colors.get(status.value)
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return int(raw[0]), int(raw[1]), int(raw[2])
    return DEFAULT_COLORS_RGB[status.value]


def build_fullres_aligned_masks(
    loaded: LoadedCase,
    reg: RegistrationResult,
    decisions: list[PartDecision],
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Project working-resolution global ECC and local shifts back to full resolution."""
    h_full, w_full = loaded.real_full.shape[:2]
    inv_scale = 1.0 / max(loaded.scale_factor, 1e-8)

    m_full = reg.warp_matrix.copy().astype(np.float32)
    m_full[0, 2] *= inv_scale
    m_full[1, 2] *= inv_scale

    mask_global_full = cv2.warpAffine(
        loaded.mask_full.astype(np.int32),
        m_full,
        (w_full, h_full),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    aligned_part_masks: dict[int, np.ndarray] = {}
    for dec in decisions:
        sid = dec.score.cues.part.stencil_value
        if dec.status == PartStatus.NOT_VISIBLE:
            continue
        base_mask = mask_global_full == sid
        dx_w, dy_w = reg.part_shifts.get(sid, (0, 0))
        dx_f = int(round(dx_w * inv_scale))
        dy_f = int(round(dy_w * inv_scale))
        aligned_part_masks[sid] = shift_binary_mask(base_mask, dx_f, dy_f)

    return mask_global_full, aligned_part_masks


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 8) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + pad < bx0 or bx1 + pad < ax0 or ay1 + pad < by0 or by1 + pad < ay0)


def _place_label_box(
    cx: int,
    cy: int,
    box_w: int,
    box_h: int,
    img_w: int,
    img_h: int,
    placed: list[tuple[int, int, int, int]],
    base_offset: int,
) -> tuple[int, int, int, int]:
    """Place a label box near (cx, cy) without overlapping previously placed labels."""
    img_cx, img_cy = img_w / 2.0, img_h / 2.0
    base_angle = np.arctan2(cy - img_cy, cx - img_cx)

    radii = [base_offset, base_offset * 1.6, base_offset * 2.3, base_offset * 3.1, base_offset * 4.0]
    angle_offsets = [0.0, 0.45, -0.45, 0.9, -0.9, 1.4, -1.4, 2.0, -2.0, 2.6, -2.6, np.pi]

    for r in radii:
        for da in angle_offsets:
            ang = base_angle + da
            lx_center = int(round(cx + r * np.cos(ang)))
            ly_center = int(round(cy + r * np.sin(ang)))
            x0 = max(12, min(img_w - box_w - 12, lx_center - box_w // 2))
            y0 = max(12, min(img_h - box_h - 12, ly_center - box_h // 2))
            cand = (x0, y0, x0 + box_w, y0 + box_h)
            if not any(_boxes_overlap(cand, prev) for prev in placed):
                return cand

    # Fallback clamped placement
    x0 = max(12, min(img_w - box_w - 12, cx - box_w // 2))
    y0 = max(12, min(img_h - box_h - 12, cy - box_h // 2))
    return (x0, y0, x0 + box_w, y0 + box_h)


def render_annotated_image(
    base_rgb: np.ndarray,
    part_masks: dict[int, np.ndarray],
    decisions: list[PartDecision],
    cfg: dict[str, Any],
    view_title: str | None = None,
) -> np.ndarray:
    """Render translucent fills, crisp contours, and non-overlapping leader-line ID labels."""
    viz_cfg = cfg.get("viz", {})
    alpha = float(viz_cfg.get("overlay_alpha", 0.35))
    thickness_base = int(viz_cfg.get("contour_thickness_fullres", 4))

    h, w = base_rgb.shape[:2]
    scale_vis = max(0.5, w / 4032.0)
    thickness = max(2, int(round(thickness_base * scale_vis)))
    font_scale = float(viz_cfg.get("label_font_scale", 0.9)) * scale_vis
    font_thick = max(1, int(round(2 * scale_vis)))

    canvas = base_rgb.astype(np.float32).copy()

    # Draw largest parts first with lighter alpha so small parts on top stay distinct
    visible_decisions = [
        d for d in decisions
        if d.status != PartStatus.NOT_VISIBLE and d.score.cues.part.stencil_value in part_masks
    ]
    visible_decisions.sort(key=lambda d: d.score.cues.area_full_px, reverse=True)

    for dec in visible_decisions:
        sid = dec.score.cues.part.stencil_value
        mask = part_masks[sid]
        if not np.any(mask):
            continue
        color = np.array(_get_status_color(dec.status, cfg), dtype=np.float32)
        part_alpha = alpha * 0.55 if dec.score.cues.is_large else alpha
        if dec.status in (PartStatus.ABSENT, PartStatus.UNCERTAIN):
            part_alpha = min(0.55, alpha + 0.15)
        canvas[mask] = (1.0 - part_alpha) * canvas[mask] + part_alpha * color

    out = np.clip(canvas, 0, 255).astype(np.uint8)

    # Draw contours
    for dec in visible_decisions:
        sid = dec.score.cues.part.stencil_value
        mask = part_masks[sid]
        if not np.any(mask):
            continue
        color = _get_status_color(dec.status, cfg)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c_thick = thickness + 2 if dec.status in (PartStatus.ABSENT, PartStatus.UNCERTAIN) else thickness
        cv2.drawContours(out, contours, -1, color, thickness=c_thick, lineType=cv2.LINE_AA)

    # Place labels: prioritize ABSENT and UNCERTAIN first, then small PRESENT, then large PRESENT
    priority_order = {
        PartStatus.ABSENT: 0,
        PartStatus.UNCERTAIN: 1,
        PartStatus.PRESENT: 2,
    }
    label_decisions = sorted(
        visible_decisions,
        key=lambda d: (priority_order.get(d.status, 3), d.score.cues.area_full_px),
    )

    placed_boxes: list[tuple[int, int, int, int]] = []
    base_offset = max(60, int(round(130 * scale_vis)))
    pad_x = max(8, int(round(12 * scale_vis)))
    pad_y = max(6, int(round(8 * scale_vis)))

    for dec in label_decisions:
        sid = dec.score.cues.part.stencil_value
        mask = part_masks[sid]
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        cx = int(np.mean(xs))
        cy = int(np.mean(ys))

        if dec.status in (PartStatus.ABSENT, PartStatus.UNCERTAIN):
            raw_name = dec.score.cues.part.name
            short_name = raw_name if len(raw_name) <= 22 else raw_name[:19] + "..."
            label = f"#{sid} {short_name} [{dec.status.value}]"
        else:
            label = f"#{sid}"

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick
        )
        box_w = tw + 2 * pad_x
        box_h = th + baseline + 2 * pad_y

        x0, y0, x1, y1 = _place_label_box(
            cx, cy, box_w, box_h, w, h, placed_boxes, base_offset=base_offset
        )
        placed_boxes.append((x0, y0, x1, y1))

        # Leader line from centroid to closest edge center of label box
        bx = max(x0, min(cx, x1))
        by = max(y0, min(cy, y1))
        color = _get_status_color(dec.status, cfg)

        cv2.line(out, (cx, cy), (bx, by), (15, 23, 42), thickness=max(2, thickness), lineType=cv2.LINE_AA)
        cv2.line(out, (cx, cy), (bx, by), color, thickness=max(1, thickness // 2), lineType=cv2.LINE_AA)
        cv2.circle(out, (cx, cy), max(4, int(round(6 * scale_vis))), color, -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (cx, cy), max(5, int(round(7 * scale_vis))), (15, 23, 42), max(1, thickness // 2), lineType=cv2.LINE_AA)

        # Label pill background + colored border + white text
        cv2.rectangle(out, (x0, y0), (x1, y1), (15, 23, 42), -1)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, max(2, thickness // 2))
        cv2.putText(
            out,
            label,
            (x0 + pad_x, y0 + pad_y + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    if view_title:
        (tw, th), _ = cv2.getTextSize(view_title, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.25, font_thick + 1)
        cv2.rectangle(out, (16, 16), (36 + tw, 36 + th + 12), (15, 23, 42), -1)
        cv2.putText(
            out,
            view_title,
            (26, 28 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 1.25,
            (248, 250, 252),
            font_thick + 1,
            cv2.LINE_AA,
        )

    return out


def render_summary_sidebyside(
    real_annotated: np.ndarray,
    cad_annotated: np.ndarray,
    case_name: str,
    decisions: list[PartDecision],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Create Real | CAD side-by-side summary with legend, counts, and absent parts list."""
    h_r, w_r = real_annotated.shape[:2]
    h_c, w_c = cad_annotated.shape[:2]
    if (h_c, w_c) != (h_r, w_r):
        cad_panel = cv2.resize(cad_annotated, (w_r, h_r), interpolation=cv2.INTER_AREA)
    else:
        cad_panel = cad_annotated

    gap = max(12, w_r // 200)
    total_w = w_r * 2 + gap
    scale_vis = max(0.6, total_w / 8000.0)

    counts = {s: 0 for s in PartStatus}
    absent_names: list[str] = []
    uncertain_names: list[str] = []
    not_vis_names: list[str] = []

    for d in decisions:
        counts[d.status] += 1
        p = d.score.cues.part
        if d.status == PartStatus.ABSENT:
            absent_names.append(f"#{p.stencil_value} {p.name}")
        elif d.status == PartStatus.UNCERTAIN:
            uncertain_names.append(f"#{p.stencil_value} {p.name}")
        elif d.status == PartStatus.NOT_VISIBLE:
            not_vis_names.append(f"#{p.stencil_value} {p.name}")

    header_h = max(120, int(round(160 * scale_vis)))
    footer_lines = [
        f"ABSENT ({len(absent_names)}): " + (", ".join(absent_names) if absent_names else "None"),
        f"UNCERTAIN ({len(uncertain_names)}): " + (", ".join(uncertain_names) if uncertain_names else "None"),
        f"NOT_VISIBLE ({len(not_vis_names)}): " + (", ".join(not_vis_names) if not_vis_names else "None"),
    ]
    line_h = max(44, int(round(62 * scale_vis)))
    footer_h = max(180, len(footer_lines) * line_h + int(round(80 * scale_vis)))

    canvas = np.full((header_h + h_r + footer_h, total_w, 3), 15, dtype=np.uint8)
    canvas[:, :, 1] = 23
    canvas[:, :, 2] = 42

    # Place Real and CAD panels
    canvas[header_h : header_h + h_r, 0:w_r] = real_annotated
    canvas[header_h : header_h + h_r, w_r + gap : total_w] = cad_panel

    font = cv2.FONT_HERSHEY_SIMPLEX
    f_title = 1.6 * scale_vis
    f_body = 1.15 * scale_vis
    t_title = max(2, int(round(3 * scale_vis)))
    t_body = max(1, int(round(2 * scale_vis)))

    title_text = f"AssemblyLens Inspection: {case_name}"
    cv2.putText(canvas, title_text, (40, int(round(68 * scale_vis))), font, f_title, (248, 250, 252), t_title, cv2.LINE_AA)

    # Legend and counts in header
    x_cur = 40
    y_leg = int(round(122 * scale_vis))
    box_s = max(22, int(round(32 * scale_vis)))
    for st in (PartStatus.PRESENT, PartStatus.ABSENT, PartStatus.UNCERTAIN, PartStatus.NOT_VISIBLE):
        col = _get_status_color(st, cfg)
        cv2.rectangle(canvas, (x_cur, y_leg - box_s + 4), (x_cur + box_s, y_leg + 4), col, -1)
        txt = f"{st.value}: {counts[st]}"
        cv2.putText(canvas, txt, (x_cur + box_s + 14, y_leg), font, f_body, (226, 232, 240), t_body, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(txt, font, f_body, t_body)
        x_cur += box_s + tw + int(round(80 * scale_vis))

    # Footer lines
    y_foot = header_h + h_r + int(round(65 * scale_vis))
    foot_colors = [
        _get_status_color(PartStatus.ABSENT, cfg),
        _get_status_color(PartStatus.UNCERTAIN, cfg),
        _get_status_color(PartStatus.NOT_VISIBLE, cfg),
    ]
    max_chars = max(80, int(total_w / max(18 * scale_vis, 10)))
    for line, col in zip(footer_lines, foot_colors):
        text_show = line if len(line) <= max_chars else line[: max_chars - 3] + "..."
        cv2.putText(canvas, text_show, (40, y_foot), font, f_body, col, t_body, cv2.LINE_AA)
        y_foot += line_h

    return canvas


def _save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"Failed to encode PNG for {path}")
    path.write_bytes(buf.tobytes())


def export_case_outputs(
    out_dir: Path | str,
    loaded: LoadedCase,
    reg: RegistrationResult,
    decisions: list[PartDecision],
    cfg: dict[str, Any],
) -> dict[str, Path]:
    """Write full-resolution annotated images, side-by-side summary, report.json, and report.csv."""
    case_out = Path(out_dir) / loaded.name
    case_out.mkdir(parents=True, exist_ok=True)

    _, aligned_full_masks = build_fullres_aligned_masks(loaded, reg, decisions)
    cad_native_masks = {
        d.score.cues.part.stencil_value: (loaded.mask_full == d.score.cues.part.stencil_value)
        for d in decisions
        if d.status != PartStatus.NOT_VISIBLE
    }

    real_ann = render_annotated_image(
        loaded.real_full, aligned_full_masks, decisions, cfg, view_title="REAL PHOTO"
    )
    cad_ann = render_annotated_image(
        loaded.cad_full, cad_native_masks, decisions, cfg, view_title="CAD REFERENCE"
    )
    side_by_side = render_summary_sidebyside(real_ann, cad_ann, loaded.name, decisions, cfg)

    p_real = case_out / "real_annotated.png"
    p_cad = case_out / "cad_annotated.png"
    p_side = case_out / "summary_sidebyside.png"
    p_json = case_out / "report.json"
    p_csv = case_out / "report.csv"

    _save_rgb_png(p_real, real_ann)
    _save_rgb_png(p_cad, cad_ann)
    _save_rgb_png(p_side, side_by_side)

    counts = {s.value: 0 for s in PartStatus}
    rows: list[dict[str, Any]] = []
    for d in decisions:
        counts[d.status.value] += 1
        c = d.score.cues
        rows.append(
            {
                "part_name": c.part.name,
                "stencil_value": c.part.stencil_value,
                "family_name": d.score.family_name,
                "area_px": c.area_full_px,
                "area_work_px": c.area_work_px,
                "status": d.status.value,
                "confidence": round(d.score.present_confidence, 4),
                "contour_score": round(c.contour_score, 4),
                "grad_mean": round(c.grad_mean, 4),
                "chamfer_score": round(c.chamfer_score, 4),
                "structural_score": round(c.structural_score, 4),
                "z_score": round(c.null_z, 4),
                "null_z_score": round(d.score.null_z_score, 4),
                "sibling_score": round(d.score.sibling_score, 4),
                "sibling_z": round(d.score.sibling_z, 4),
                "is_sibling_outlier": d.score.is_sibling_outlier,
                "dino_score": round(c.dino_score, 4) if c.dino_score is not None else None,
                "local_shift_dx_work": c.local_shift_dx,
                "local_shift_dy_work": c.local_shift_dy,
                "reason": d.reason,
            }
        )

    report_payload = {
        "case_name": loaded.name,
        "full_resolution": [int(loaded.real_full.shape[1]), int(loaded.real_full.shape[0])],
        "working_resolution": [int(loaded.real_work.shape[1]), int(loaded.real_work.shape[0])],
        "scale_factor": round(loaded.scale_factor, 6),
        "mask_channel_rgb": loaded.mask_channel,
        "registration": {
            "ecc_converged": reg.ecc_converged,
            "ecc_correlation": round(reg.ecc_correlation, 4),
            "global_tx_work_px": round(reg.global_tx, 3),
            "global_ty_work_px": round(reg.global_ty, 3),
        },
        "counts": counts,
        "absent_parts": [r["part_name"] for r in rows if r["status"] == PartStatus.ABSENT.value],
        "uncertain_parts": [r["part_name"] for r in rows if r["status"] == PartStatus.UNCERTAIN.value],
        "not_visible_parts": [r["part_name"] for r in rows if r["status"] == PartStatus.NOT_VISIBLE.value],
        "parts": rows,
    }
    p_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    fieldnames = list(rows[0].keys()) if rows else []
    with p_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "real_annotated": p_real,
        "cad_annotated": p_cad,
        "summary_sidebyside": p_side,
        "report_json": p_json,
        "report_csv": p_csv,
    }
