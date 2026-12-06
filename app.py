"""Streamlit interactive demo for AssemblyLens."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from assemblylens.cli import analyze_loaded_case
from assemblylens.decision import PartStatus, decide_parts
from assemblylens.io import discover_cases, load_case, load_config
from assemblylens.scoring import score_parts
from assemblylens.viz import (
    build_fullres_aligned_masks,
    render_annotated_image,
    render_summary_sidebyside,
)

st.set_page_config(page_title="AssemblyLens", layout="wide")
st.title("AssemblyLens — CAD vs Real Assembly Verification")

base_cfg = load_config()

with st.sidebar:
    st.header("Input Source")
    mode = st.radio("Select input mode", ["Bundled Case (data/)", "Upload 4 Files"])

    selected_case = None
    uploaded_real = uploaded_cad = uploaded_mask = uploaded_json = None
    if mode == "Bundled Case (data/)":
        data_dir = Path("data")
        if data_dir.is_dir():
            cases = discover_cases(data_dir)
            case_map = {c.name: c for c in cases}
            choice = st.selectbox("Bundled Case", list(case_map.keys()))
            selected_case = case_map[choice]
        else:
            st.error("Bundled `data/` directory not found.")
    else:
        uploaded_real = st.file_uploader("Real Photo", type=["png", "jpg", "jpeg", "bmp"])
        uploaded_cad = st.file_uploader("CAD Render", type=["png", "jpg", "jpeg", "bmp"])
        uploaded_mask = st.file_uploader("CAD Mask", type=["png", "bmp", "tif", "tiff"])
        uploaded_json = st.file_uploader("Part-to-Stencil JSON", type=["json"])

    st.header("Thresholds & Weights")
    present_thresh = st.slider(
        "PRESENT threshold",
        min_value=0.30,
        max_value=0.85,
        value=float(base_cfg["decision"]["present_threshold"]),
        step=0.01,
    )
    absent_thresh = st.slider(
        "ABSENT threshold",
        min_value=0.10,
        max_value=0.65,
        value=float(base_cfg["decision"]["absent_threshold"]),
        step=0.01,
    )
    local_radius = st.slider(
        "Local shift radius (px)",
        min_value=0,
        max_value=24,
        value=int(base_cfg["registration"]["local_search_radius_px"]),
        step=1,
    )
    w_contour = st.slider("Weight: Contour", 0.0, 1.0, float(base_cfg["scoring"]["weights"]["contour"]), 0.05)
    w_struct = st.slider("Weight: Structural (HOG)", 0.0, 1.0, float(base_cfg["scoring"]["weights"]["structural"]), 0.05)
    w_nullz = st.slider("Weight: Null Z-Score", 0.0, 1.0, float(base_cfg["scoring"]["weights"]["null_z"]), 0.05)
    w_sib = st.slider("Weight: Sibling MAD", 0.0, 1.0, float(base_cfg["scoring"]["weights"]["sibling"]), 0.05)
    use_dino = st.checkbox("Use local DINOv2 cue (optional)", value=False)

    run_btn = st.button("Run Inspection", type="primary", use_container_width=True)


def _build_runtime_cfg() -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["decision"]["present_threshold"] = present_thresh
    cfg["decision"]["absent_threshold"] = min(absent_thresh, present_thresh - 0.01)
    cfg["registration"]["local_search_radius_px"] = local_radius
    cfg["scoring"]["weights"]["contour"] = w_contour
    cfg["scoring"]["weights"]["structural"] = w_struct
    cfg["scoring"]["weights"]["null_z"] = w_nullz
    cfg["scoring"]["weights"]["sibling"] = w_sib
    return cfg


if run_btn:
    cfg = _build_runtime_cfg()
    with st.spinner("Running ECC registration, per-part shift search, and 200-sample null scoring..."):
        if mode == "Bundled Case (data/)" and selected_case is not None:
            loaded = load_case(
                selected_case.real_path,
                selected_case.cad_path,
                selected_case.mask_path,
                selected_case.json_path,
                case_name=selected_case.name,
                working_width=int(cfg.get("working_width", 1600)),
            )
        elif all(x is not None for x in (uploaded_real, uploaded_cad, uploaded_mask, uploaded_json)):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                r_p = td_p / uploaded_real.name
                c_p = td_p / uploaded_cad.name
                m_p = td_p / uploaded_mask.name
                j_p = td_p / uploaded_json.name
                r_p.write_bytes(uploaded_real.getvalue())
                c_p.write_bytes(uploaded_cad.getvalue())
                m_p.write_bytes(uploaded_mask.getvalue())
                j_p.write_bytes(uploaded_json.getvalue())
                loaded = load_case(
                    r_p,
                    c_p,
                    m_p,
                    j_p,
                    case_name=Path(uploaded_real.name).stem,
                    working_width=int(cfg.get("working_width", 1600)),
                )
        else:
            st.error("Please select a bundled case or upload all 4 files.")
            st.stop()

        reg, decisions = analyze_loaded_case(loaded, cfg, use_dino=use_dino)
        st.session_state["last_loaded"] = loaded
        st.session_state["last_reg"] = reg
        st.session_state["last_cues"] = [d.score.cues for d in decisions]

if "last_loaded" in st.session_state:
    cfg = _build_runtime_cfg()
    loaded = st.session_state["last_loaded"]
    reg = st.session_state["last_reg"]
    cues_list = st.session_state["last_cues"]

    # Instant re-scoring & re-decision whenever sliders move
    scored = score_parts(cues_list, cfg)
    decisions = decide_parts(scored, cfg)

    counts = {s: 0 for s in PartStatus}
    for d in decisions:
        counts[d.status] += 1

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("PRESENT", counts[PartStatus.PRESENT])
    c2.metric("ABSENT", counts[PartStatus.ABSENT])
    c3.metric("UNCERTAIN", counts[PartStatus.UNCERTAIN])
    c4.metric("NOT_VISIBLE", counts[PartStatus.NOT_VISIBLE])
    c5.metric("ECC Corr", f"{reg.ecc_correlation:.3f}")

    _, aligned_full_masks = build_fullres_aligned_masks(loaded, reg, decisions)
    cad_native_masks = {
        d.score.cues.part.stencil_value: (loaded.mask_full == d.score.cues.part.stencil_value)
        for d in decisions
        if d.status != PartStatus.NOT_VISIBLE
    }

    real_ann = render_annotated_image(loaded.real_full, aligned_full_masks, decisions, cfg, view_title="REAL PHOTO")
    cad_ann = render_annotated_image(loaded.cad_full, cad_native_masks, decisions, cfg, view_title="CAD REFERENCE")
    side = render_summary_sidebyside(real_ann, cad_ann, loaded.name, decisions, cfg)

    tab_side, tab_real, tab_cad, tab_table = st.tabs(
        ["Side-by-Side", "Real View", "CAD View", "Part Table"]
    )
    with tab_side:
        st.image(side, use_container_width=True)
    with tab_real:
        st.image(real_ann, use_container_width=True)
    with tab_cad:
        st.image(cad_ann, use_container_width=True)
    with tab_table:
        rows = []
        for d in decisions:
            c = d.score.cues
            rows.append(
                {
                    "Stencil": c.part.stencil_value,
                    "Part Name": c.part.name,
                    "Family": d.score.family_name,
                    "Status": d.status.value,
                    "Confidence": round(d.score.present_confidence, 4),
                    "Area (px)": c.area_full_px,
                    "Contour": round(c.contour_score, 4),
                    "Structural": round(c.structural_score, 4),
                    "Null Z": round(c.null_z, 3),
                    "Sibling Z": round(d.score.sibling_z, 3),
                    "Shift (dx, dy)": f"({c.local_shift_dx:+d}, {c.local_shift_dy:+d})",
                    "Reason": d.reason,
                }
            )
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("Choose a case in the sidebar and click **Run Inspection**.")
