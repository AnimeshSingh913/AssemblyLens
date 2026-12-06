"""Command-line interface and end-to-end inspection pipeline for AssemblyLens."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from assemblylens.decision import PartDecision, PartStatus, decide_parts
from assemblylens.features import PartCueFeatures, extract_part_cues, precompute_feature_maps
from assemblylens.io import LoadedCase, discover_cases, load_case, load_config
from assemblylens.registration import RegistrationResult, run_registration
from assemblylens.scoring import PartScore, score_parts
from assemblylens.viz import export_case_outputs

logger = logging.getLogger(__name__)


def analyze_loaded_case(
    loaded: LoadedCase,
    cfg: dict[str, Any],
    use_dino: bool = False,
) -> tuple[RegistrationResult, list[PartDecision]]:
    """Run registration, per-part cue extraction, scoring, and decision on a LoadedCase."""
    reg = run_registration(
        cad_work=loaded.cad_work,
        real_work=loaded.real_work,
        mask_work=loaded.mask_work,
        parts=loaded.parts,
        cfg=cfg,
    )
    maps = precompute_feature_maps(
        loaded.real_work, reg.cad_aligned, cfg, fg_mask=(reg.mask_locally_aligned > 0)
    )

    cues_list: list[PartCueFeatures] = []
    for part in loaded.parts:
        sid = part.stencil_value
        part_mask = reg.part_masks_aligned.get(sid, reg.mask_globally_aligned == sid)
        other_mask = (reg.mask_locally_aligned > 0) & (reg.mask_locally_aligned != sid)
        cues = extract_part_cues(
            part=part,
            part_mask=part_mask,
            other_parts_mask=other_mask,
            maps=maps,
            reg_result=reg,
            real_work=loaded.real_work,
            scale_factor=loaded.scale_factor,
            cfg=cfg,
            use_dino=use_dino,
        )
        cues_list.append(cues)

    scored: list[PartScore] = score_parts(cues_list, cfg)
    decisions: list[PartDecision] = decide_parts(scored, cfg)
    return reg, decisions


def run_single_case(
    real_path: Path | str,
    cad_path: Path | str,
    mask_path: Path | str,
    json_path: Path | str,
    out_dir: Path | str,
    cfg: dict[str, Any],
    case_name: str | None = None,
    use_dino: bool = False,
) -> tuple[LoadedCase, RegistrationResult, list[PartDecision], dict[str, Path]]:
    """Load, analyze, and export all outputs for one inspection case."""
    working_width = int(cfg.get("working_width", 1600))
    loaded = load_case(
        real_path=real_path,
        cad_path=cad_path,
        mask_path=mask_path,
        json_path=json_path,
        case_name=case_name,
        working_width=working_width,
    )
    reg, decisions = analyze_loaded_case(loaded, cfg, use_dino=use_dino)
    outputs = export_case_outputs(out_dir, loaded, reg, decisions, cfg)
    return loaded, reg, decisions, outputs


def _print_case_summary(case_name: str, decisions: list[PartDecision]) -> None:
    counts = {s: 0 for s in PartStatus}
    for d in decisions:
        counts[d.status] += 1
    absent = [f"#{d.score.cues.part.stencil_value} {d.score.cues.part.name}" for d in decisions if d.status == PartStatus.ABSENT]
    uncertain = [f"#{d.score.cues.part.stencil_value} {d.score.cues.part.name}" for d in decisions if d.status == PartStatus.UNCERTAIN]
    not_vis = [f"#{d.score.cues.part.stencil_value} {d.score.cues.part.name}" for d in decisions if d.status == PartStatus.NOT_VISIBLE]

    print(
        f"[{case_name}] PRESENT={counts[PartStatus.PRESENT]} "
        f"ABSENT={counts[PartStatus.ABSENT]} "
        f"UNCERTAIN={counts[PartStatus.UNCERTAIN]} "
        f"NOT_VISIBLE={counts[PartStatus.NOT_VISIBLE]}"
    )
    print(f"  ABSENT     : {', '.join(absent) if absent else 'None'}")
    print(f"  UNCERTAIN  : {', '.join(uncertain) if uncertain else 'None'}")
    print(f"  NOT_VISIBLE: {', '.join(not_vis) if not_vis else 'None'}")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--verbose", "-v", action="store_true", help="Enable debug/info logging")

    parser = argparse.ArgumentParser(
        prog="assemblylens",
        description="AssemblyLens: CAD-to-real visual assembly verification",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run inspection on explicit input files", parents=[common])
    run_p.add_argument("--real", required=True, help="Path to real photo")
    run_p.add_argument("--cad", required=True, help="Path to CAD render")
    run_p.add_argument("--mask", required=True, help="Path to CAD stencil mask")
    run_p.add_argument("--json", required=True, help="Path to part-to-stencil JSON")
    run_p.add_argument("--out", default="outputs", help="Output directory")
    run_p.add_argument("--case-name", default=None, help="Optional output case subfolder name")
    run_p.add_argument("--config", default=None, help="Optional path to config.yaml")
    run_p.add_argument("--use-dino", action="store_true", help="Enable optional local DINOv2 cue")

    demo_p = sub.add_parser("demo", help="Auto-discover and run all cases in data/", parents=[common])
    demo_p.add_argument("--data", default="data", help="Data directory to scan")
    demo_p.add_argument("--out", default="outputs", help="Output directory")
    demo_p.add_argument("--config", default=None, help="Optional path to config.yaml")
    demo_p.add_argument("--use-dino", action="store_true", help="Enable optional local DINOv2 cue")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    use_dino = bool(args.use_dino or cfg.get("cues", {}).get("use_dino", False))

    if args.command == "run":
        loaded, _, decisions, outputs = run_single_case(
            real_path=args.real,
            cad_path=args.cad,
            mask_path=args.mask,
            json_path=args.json,
            out_dir=args.out,
            cfg=cfg,
            case_name=args.case_name,
            use_dino=use_dino,
        )
        _print_case_summary(loaded.name, decisions)
        print(f"  Outputs written to: {outputs['summary_sidebyside'].parent}")
        return 0

    if args.command == "demo":
        cases = discover_cases(args.data)
        print(f"Discovered {len(cases)} case(s) under {args.data}: {[c.name for c in cases]}")
        for case in cases:
            loaded, _, decisions, outputs = run_single_case(
                real_path=case.real_path,
                cad_path=case.cad_path,
                mask_path=case.mask_path,
                json_path=case.json_path,
                out_dir=args.out,
                cfg=cfg,
                case_name=case.name,
                use_dino=use_dino,
            )
            _print_case_summary(loaded.name, decisions)
            print(f"  -> {outputs['summary_sidebyside']}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
