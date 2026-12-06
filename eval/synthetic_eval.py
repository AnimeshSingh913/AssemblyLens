"""Synthetic inpainting evaluation for AssemblyLens.

For each visible part (area_work >= min_area_px) in a reference real photo,
creates a synthetic copy with that part removed via cv2.inpaint over its
aligned mask, runs the full AssemblyLens pipeline on the edited image, and
measures ABSENT-detection precision, recall, F1, and false-positive rate on
remaining parts—broken down per case and per part family.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Allow running as `python eval/synthetic_eval.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from assemblylens.cli import analyze_loaded_case
from assemblylens.decision import PartStatus
from assemblylens.io import LoadedCase, discover_cases, load_case, load_config
from assemblylens.scoring import normalize_family_name


def _metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def run_synthetic_eval(
    data_dir: Path | str = "data",
    case_names: list[str] | None = None,
    config_path: Path | str | None = None,
    out_path: Path | str = "outputs/synthetic_eval_report.json",
) -> dict[str, Any]:
    """Run leave-one-part-out inpainting evaluation and return measured metrics."""
    cfg = load_config(config_path)
    working_width = int(cfg.get("working_width", 1600))
    all_cases = discover_cases(data_dir)

    if case_names is None:
        # Default to base clean cases (BG_00 and TestCase2) if present
        preferred = {"BG_00", "TestCase2"}
        selected = [c for c in all_cases if c.name in preferred]
        if not selected:
            selected = all_cases[:1]
    else:
        wanted = set(case_names)
        selected = [c for c in all_cases if c.name in wanted]

    case_reports: dict[str, Any] = {}
    family_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "flagged_tp": 0})

    t0_all = time.perf_counter()

    for case_paths in selected:
        loaded = load_case(
            real_path=case_paths.real_path,
            cad_path=case_paths.cad_path,
            mask_path=case_paths.mask_path,
            json_path=case_paths.json_path,
            case_name=case_paths.name,
            working_width=working_width,
        )
        # First pass to obtain aligned masks at working resolution
        reg_ref, base_decisions = analyze_loaded_case(loaded, cfg)
        visible_parts = [d for d in base_decisions if d.score.cues.visible]

        tp = 0
        fp = 0
        fn = 0
        flagged_tp = 0  # counts ABSENT or UNCERTAIN for removed part
        failures: list[dict[str, Any]] = []

        for target_dec in visible_parts:
            target_part = target_dec.score.cues.part
            sid = target_part.stencil_value
            fam = normalize_family_name(target_part.name)

            # Inpaint over the aligned mask (dilated slightly so rim edges are removed)
            mask_bin = reg_ref.part_masks_aligned.get(sid, reg_ref.mask_globally_aligned == sid)
            inpaint_mask = cv2.dilate(
                mask_bin.astype(np.uint8) * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                iterations=1,
            )
            real_work_bgr = cv2.cvtColor(loaded.real_work, cv2.COLOR_RGB2BGR)
            inpainted_bgr = cv2.inpaint(real_work_bgr, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

            synth_case = LoadedCase(
                name=f"{loaded.name}_drop_{sid}",
                real_full=loaded.real_full,
                cad_full=loaded.cad_full,
                mask_full=loaded.mask_full,
                real_work=inpainted_rgb,
                cad_work=loaded.cad_work,
                mask_work=loaded.mask_work,
                scale_factor=loaded.scale_factor,
                parts=loaded.parts,
                mask_channel=loaded.mask_channel,
            )

            _, synth_decisions = analyze_loaded_case(synth_case, cfg)

            for d in synth_decisions:
                c = d.score.cues
                if not c.visible:
                    continue
                if c.part.stencil_value == sid:
                    if d.status == PartStatus.ABSENT:
                        tp += 1
                        flagged_tp += 1
                        family_stats[fam]["tp"] += 1
                        family_stats[fam]["flagged_tp"] += 1
                    else:
                        fn += 1
                        family_stats[fam]["fn"] += 1
                        if d.status == PartStatus.UNCERTAIN:
                            flagged_tp += 1
                            family_stats[fam]["flagged_tp"] += 1
                        failures.append(
                            {
                                "type": "FN_removed_part_not_absent",
                                "part_name": c.part.name,
                                "stencil_value": sid,
                                "family": fam,
                                "area_work_px": c.area_work_px,
                                "is_tiny": c.is_tiny,
                                "predicted": d.status.value,
                                "confidence": round(d.score.present_confidence, 4),
                                "z_score": round(c.null_z, 3),
                            }
                        )
                else:
                    # Expected PRESENT for non-removed parts
                    if d.status == PartStatus.ABSENT:
                        fp += 1
                        family_stats[normalize_family_name(c.part.name)]["fp"] += 1
                        failures.append(
                            {
                                "type": "FP_intact_part_marked_absent",
                                "removed_part": target_part.name,
                                "part_name": c.part.name,
                                "stencil_value": c.part.stencil_value,
                                "predicted": d.status.value,
                                "confidence": round(d.score.present_confidence, 4),
                            }
                        )

        metrics = _metrics_from_counts(tp, fp, fn)
        metrics["visible_parts_evaluated"] = len(visible_parts)
        metrics["flagged_recall_absent_or_uncertain"] = round(
            flagged_tp / max(len(visible_parts), 1), 4
        )
        metrics["failures"] = failures
        case_reports[case_paths.name] = metrics

    family_reports = {
        fam: {
            **_metrics_from_counts(st["tp"], st["fp"], st["fn"]),
            "flagged_tp": st["flagged_tp"],
        }
        for fam, st in sorted(family_stats.items())
    }

    total_tp = sum(r["tp"] for r in case_reports.values())
    total_fp = sum(r["fp"] for r in case_reports.values())
    total_fn = sum(r["fn"] for r in case_reports.values())

    report = {
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "overall": _metrics_from_counts(total_tp, total_fp, total_fn),
        "per_case": case_reports,
        "per_family": family_reports,
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n=== Synthetic Inpaint Evaluation ({report['elapsed_sec']}s) ===")
    ov = report["overall"]
    print(
        f"Overall ABSENT detection -> Precision={ov['precision']:.4f} "
        f"Recall={ov['recall']:.4f} F1={ov['f1']:.4f} "
        f"(TP={ov['tp']}, FP={ov['fp']}, FN={ov['fn']})"
    )
    print("\nPer Case:")
    for cname, m in report["per_case"].items():
        print(
            f"  {cname:15s} | n={m['visible_parts_evaluated']:2d} | "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"| Flagged(ABSENT|UNCERTAIN)={m['flagged_recall_absent_or_uncertain']:.4f} "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
        )
    print("\nPer Family:")
    for fam, m in report["per_family"].items():
        print(
            f"  {fam:35s} | P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']}, flagged={m['flagged_tp']})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run synthetic inpainting evaluation")
    parser.add_argument("--data", default="data")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="outputs/synthetic_eval_report.json")
    args = parser.parse_args()

    report = run_synthetic_eval(
        data_dir=args.data,
        case_names=args.cases,
        config_path=args.config,
        out_path=args.out,
    )
    _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
