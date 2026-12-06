"""Cue normalization, sibling family MAD consistency, and confidence aggregation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from assemblylens.features import PartCueFeatures


@dataclass
class PartScore:
    """Combined per-cue scores, sibling statistics, and calibrated presence confidence."""

    cues: PartCueFeatures
    family_name: str
    null_z_score: float
    sibling_score: float
    sibling_z: float
    is_sibling_outlier: bool
    present_confidence: float


def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def normalize_family_name(name: str) -> str:
    """Lower-case a part name and strip digits and common separators."""
    cleaned = re.sub(r"[\d\s._-]+", "", name.lower())
    return cleaned if cleaned else name.lower().strip()


def assign_part_families(
    cue_list: list[PartCueFeatures],
    area_ratio_tol: float = 0.45,
) -> dict[int, str]:
    """Group visible parts into sibling families by normalized name and comparable area."""
    visible = [c for c in cue_list if c.visible]
    by_name: dict[str, list[PartCueFeatures]] = {}
    for c in visible:
        key = normalize_family_name(c.part.name)
        by_name.setdefault(key, []).append(c)

    families: dict[int, str] = {}
    singletons: list[PartCueFeatures] = []

    for key, members in by_name.items():
        if len(members) >= 2:
            # Sub-split by area so large front bolts are never compared against tiny slivers
            members_sorted = sorted(members, key=lambda c: c.area_work_px)
            sub_groups: list[list[PartCueFeatures]] = []
            for item in members_sorted:
                placed = False
                for grp in sub_groups:
                    ref_area = grp[0].area_work_px
                    ratio = min(item.area_work_px, ref_area) / float(max(item.area_work_px, ref_area, 1))
                    if ratio >= (1.0 - area_ratio_tol):
                        grp.append(item)
                        placed = True
                        break
                if not placed:
                    sub_groups.append([item])
            for idx, grp in enumerate(sub_groups):
                if len(grp) >= 2:
                    label = key if len(sub_groups) == 1 else f"{key}_{idx + 1}"
                    for m in grp:
                        families[m.part.stencil_value] = label
                else:
                    singletons.extend(grp)
        else:
            singletons.extend(members)

    # Area-based fallback grouping for singleton part names
    singletons_sorted = sorted(singletons, key=lambda c: c.area_work_px)
    area_groups: list[list[PartCueFeatures]] = []
    for item in singletons_sorted:
        placed = False
        for grp in area_groups:
            ref_area = grp[0].area_work_px
            ratio = min(item.area_work_px, ref_area) / float(max(item.area_work_px, ref_area, 1))
            if ratio >= (1.0 - area_ratio_tol):
                grp.append(item)
                placed = True
                break
        if not placed:
            area_groups.append([item])

    for idx, grp in enumerate(area_groups):
        if len(grp) >= 2:
            label = f"area_group_{idx + 1}"
            for m in grp:
                families[m.part.stencil_value] = label
        else:
            m = grp[0]
            families[m.part.stencil_value] = normalize_family_name(m.part.name)

    for c in cue_list:
        if not c.visible:
            families[c.part.stencil_value] = normalize_family_name(c.part.name)

    return families


def score_parts(
    cue_list: list[PartCueFeatures],
    cfg: dict[str, Any],
) -> list[PartScore]:
    """Compute normalized cue scores, sibling consistency, and [0, 1] presence confidence."""
    cues_cfg = cfg.get("cues", {})
    scoring_cfg = cfg.get("scoring", {})
    weights = scoring_cfg.get("weights", {})

    w_contour = float(weights.get("contour", 0.30))
    w_structural = float(weights.get("structural", 0.35))
    w_null_z = float(weights.get("null_z", 0.25))
    w_sibling = float(weights.get("sibling", 0.10))
    w_dino = float(scoring_cfg.get("dino_weight", 0.20))

    z_center = float(scoring_cfg.get("null_z_center", 1.5))
    z_scale = max(float(scoring_cfg.get("null_z_scale", 1.5)), 1e-3)
    mad_k = float(cues_cfg.get("sibling_mad_k", 2.5))
    area_tol = float(cues_cfg.get("sibling_area_ratio_tol", 0.45))

    families = assign_part_families(cue_list, area_ratio_tol=area_tol)

    # First pass: compute base local scores (without sibling cue) for each visible part
    base_weight_sum = max(w_contour + w_structural + w_null_z, 1e-6)
    base_scores: dict[int, float] = {}
    null_z_scores: dict[int, float] = {}

    for c in cue_list:
        sid = c.part.stencil_value
        if not c.visible:
            base_scores[sid] = 0.0
            null_z_scores[sid] = 0.0
            continue
        nz_s = _sigmoid((c.null_z - z_center) / z_scale)
        null_z_scores[sid] = nz_s
        base = (
            w_contour * c.contour_score
            + w_structural * c.structural_score
            + w_null_z * nz_s
        ) / base_weight_sum
        base_scores[sid] = base

    # Group base scores by family for MAD outlier detection
    family_bases: dict[str, list[float]] = {}
    for c in cue_list:
        if c.visible:
            fam = families[c.part.stencil_value]
            family_bases.setdefault(fam, []).append(base_scores[c.part.stencil_value])

    results: list[PartScore] = []
    for c in cue_list:
        sid = c.part.stencil_value
        fam = families[sid]
        if not c.visible:
            results.append(
                PartScore(
                    cues=c,
                    family_name=fam,
                    null_z_score=0.0,
                    sibling_score=0.0,
                    sibling_z=0.0,
                    is_sibling_outlier=False,
                    present_confidence=0.0,
                )
            )
            continue

        members = family_bases.get(fam, [])
        if len(members) >= 3:
            arr = np.asarray(members, dtype=np.float32)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            robust_sigma = max(1.4826 * mad, 0.04)
            sib_z = (base_scores[sid] - med) / robust_sigma
            is_outlier = sib_z < -mad_k
            sib_score = _sigmoid(sib_z + 1.0)
        else:
            sib_z = 0.0
            is_outlier = False
            sib_score = 0.50

        num = (
            w_contour * c.contour_score
            + w_structural * c.structural_score
            + w_null_z * null_z_scores[sid]
            + w_sibling * sib_score
        )
        den = w_contour + w_structural + w_null_z + w_sibling

        if c.dino_score is not None:
            num += w_dino * c.dino_score
            den += w_dino

        conf = float(np.clip(num / max(den, 1e-6), 0.0, 1.0))
        results.append(
            PartScore(
                cues=c,
                family_name=fam,
                null_z_score=null_z_scores[sid],
                sibling_score=sib_score,
                sibling_z=sib_z,
                is_sibling_outlier=is_outlier,
                present_confidence=conf,
            )
        )

    return results
