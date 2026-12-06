"""Part status decision logic: PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from assemblylens.scoring import PartScore


class PartStatus(str, Enum):
    """Inspection status assigned to each part listed in JSON."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNCERTAIN = "UNCERTAIN"
    NOT_VISIBLE = "NOT_VISIBLE"


@dataclass
class PartDecision:
    """Final decision and explanation for a single assembly part."""

    score: PartScore
    status: PartStatus
    reason: str


def decide_parts(
    scored_parts: list[PartScore],
    cfg: dict[str, Any],
) -> list[PartDecision]:
    """Assign PRESENT / ABSENT / UNCERTAIN / NOT_VISIBLE status to every part.

    Rules:
    - Parts with mask area below min_area_px (including 0 px) are NOT_VISIBLE.
    - Tiny parts (area < tiny_area_px) never receive a confident ABSENT call;
      borderline/low-scoring tiny parts are flagged UNCERTAIN for human review.
    - Sibling MAD outliers that fall below present_threshold are pulled toward
      UNCERTAIN/ABSENT cleanly.
    """
    dec_cfg = cfg.get("decision", {})
    present_thresh = float(dec_cfg.get("present_threshold", 0.56))
    absent_thresh = float(dec_cfg.get("absent_threshold", 0.40))
    tiny_guard = bool(dec_cfg.get("tiny_never_confident_absent", True))

    decisions: list[PartDecision] = []
    for ps in scored_parts:
        c = ps.cues
        if not c.visible:
            decisions.append(
                PartDecision(
                    score=ps,
                    status=PartStatus.NOT_VISIBLE,
                    reason=f"Mask area {c.area_work_px} px < min_area_px (hidden in view)",
                )
            )
            continue

        conf = ps.present_confidence
        if conf >= present_thresh and not ps.is_sibling_outlier:
            decisions.append(
                PartDecision(
                    score=ps,
                    status=PartStatus.PRESENT,
                    reason=f"confidence={conf:.3f} >= {present_thresh:.2f}",
                )
            )
        elif conf < absent_thresh:
            if c.is_tiny and tiny_guard:
                decisions.append(
                    PartDecision(
                        score=ps,
                        status=PartStatus.UNCERTAIN,
                        reason=(
                            f"Tiny part (work_area={c.area_work_px} px) with low score "
                            f"({conf:.3f}); flagged UNCERTAIN instead of confident ABSENT"
                        ),
                    )
                )
            else:
                decisions.append(
                    PartDecision(
                        score=ps,
                        status=PartStatus.ABSENT,
                        reason=f"confidence={conf:.3f} < {absent_thresh:.2f}",
                    )
                )
        else:
            extra = " (sibling MAD outlier)" if ps.is_sibling_outlier else ""
            decisions.append(
                PartDecision(
                    score=ps,
                    status=PartStatus.UNCERTAIN,
                    reason=f"Borderline confidence={conf:.3f}{extra}",
                )
            )

    return decisions
