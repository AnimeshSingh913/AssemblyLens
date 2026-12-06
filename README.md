# AssemblyLens

Automated visual inspection of physical assemblies against CAD renders and per-part stencil masks.

## Quickstart

```bash
make run
```

`make run` installs pinned Python 3.11 dependencies from `requirements.txt` and runs the end-to-end demo across all discovered cases under `data/`, writing full-resolution annotated images (`real_annotated.png`, `cad_annotated.png`, `summary_sidebyside.png`) and structured reports (`report.json`, `report.csv`) to `outputs/<case_name>/`.

---

## Project Layout

```text
AssemblyLens/
├── assemblylens/
│   ├── exceptions.py     # Typed error hierarchy
│   ├── io.py             # Auto-discovery loader, JSON/mask channel detection, resizing
│   ├── registration.py   # Global affine ECC on edge maps + ±12 px per-part shift search
│   ├── features.py       # Contour evidence, HOG similarity, 200-sample null z-score, optional DINOv2
│   ├── scoring.py        # Cue normalization, MAD sibling consistency, [0,1] confidence
│   ├── decision.py       # PRESENT / ABSENT / UNCERTAIN / NOT_VISIBLE classification
│   ├── viz.py            # Full-res translucent fills, contours, leader-line labels, reports
│   └── cli.py            # `run` and `demo` CLI entry points
├── eval/
│   └── synthetic_eval.py # Leave-one-part-out cv2.inpaint evaluation
├── tests/
│   ├── test_io.py        # Dual naming, channel auto-detection, resize, error handling
│   └── test_pipeline.py  # ECC alignment, NOT_VISIBLE, tiny-part guard, determinism, large parts
├── docs/
│   ├── ARCHITECTURE.md   # Problem 2: 6-DoF location & dimension verification architecture
│   └── architecture.png  # System architecture diagram
├── app.py                # Interactive Streamlit dashboard with live threshold tuning
├── config.yaml           # All tunable thresholds, weights, and visualization settings
├── Makefile
└── requirements.txt      # Pinned dependencies (==)
```

---

## Usage

### CLI
```bash
# Auto-discover and run all cases in data/
python -m assemblylens demo --data data --out outputs

# Run a single explicit case (supports both naming styles and flat/nested JSON)
python -m assemblylens run \
  --real data/BG_00_TestImage.png \
  --cad data/FG_00.png \
  --mask data/Mask_00_00.bmp \
  --json data/0000.json \
  --out outputs \
  --case-name BG_00_TestImage
```
Add `--use-dino` to include locally cached DINOv2 patch cosine similarity (offline only; never makes network calls at runtime).

### Streamlit Interactive Demo
```bash
streamlit run app.py
```
Pick a bundled case or upload 4 files (`Real`, `CAD`, `Mask`, `JSON`), adjust decision thresholds and cue weights live with sliders, and inspect the `Side-by-Side`, `Real View`, `CAD View`, and sortable `Part Table` tabs.

### Tests & Synthetic Evaluation
```bash
make test
make eval
```

---

## Algorithm & Engineering Notes

1. **Resolution & Auto-Discovery**: Supports both `BG_/FG_/Mask_/0000.json` and `<>_Real/CAD/Mask/PartNamesToPixelMap.json`, nested or flat `{name: pixel_value}` JSON, and automatic RGB stencil channel detection. Masks are resized with nearest-neighbour if needed, and computation runs at `working_width: 1600` px before projecting overlays back to full native resolution (`4032x3024` / `2902x2176`).
2. **Two-Stage Registration**: Global affine `cv2.findTransformECC` on CLAHE-enhanced edge energy maps (focused on the assembly foreground mask, with Euclidean/Translation/Identity fallback), followed by a per-part `±12 px` local shift search.
3. **Colour-Invariant Per-Part Cues (`config.yaml` weights)**:
   - **Contour Evidence (`0.30`)**: Foreground-normalized gradient magnitude and exponential Canny chamfer proximity along the part's boundary band (plus CAD interior ridges for solid fasteners).
   - **Structural Similarity (`0.35`)**: Unsigned orientation HOG cosine + zero-centered directional correlation between aligned CAD ROI and real ROI.
   - **Null-Distribution Z-Score (`0.25`)**: Evaluates the combined match score at 200 deterministically sampled random shifts outside `r = 16 px` using a 4x HOG pyramid for fast large-ROI scoring.
   - **Sibling Consistency (`0.10`)**: Groups parts by lower-cased digit/separator-stripped name sub-split by comparable mask area (falling back to area similarity for singletons) and flags MAD outliers (`k = 2.5`).
4. **Edge-Case Safeguards**:
   - Zero-pixel / sub-`min_area_px` parts are labeled `NOT_VISIBLE` and never counted as `ABSENT`.
   - Tiny parts (`< 25 px` at working resolution) never receive a confident `ABSENT` verdict (flagged `UNCERTAIN` for human review).
   - Large parts (`>= 15000 px`, e.g., `box`, `Side cover-1`) are scored strictly on their own mask pixels and outer rim excluding adjacent small parts, preventing fastener leakage.

### Decisions Made During Implementation
- Renamed the unpacked dataset folder `drive-download-20261206T094739Z-1-001/` to `data/` to match standard workspace layout.
- JSON top-level key is not required to match the mask filename on disk (e.g., `data/TestCase2/0000.json` uses `"0000_00.bmp"` while the mask file is `Mask_00_00.bmp`).
- Applied CLAHE (`clipLimit=2.5`) and foreground-scoped gradient normalization so high-contrast patterned backgrounds (bedsheet/cushion) do not suppress subtle grey-metal fastener edges.
- Sub-split stripped-name sibling families by area tolerance (`0.45`) so `M8` vs `M10` bolts and `4 px` fragments vs `4000 px` front bolt heads are compared only against like-sized siblings.

---

## Validation Results (Measured)

### Bundled Cases (`python -m assemblylens demo`)
- **`BG_00`** (unedited): `26 PRESENT, 0 ABSENT, 3 UNCERTAIN, 3 NOT_VISIBLE` (0 false `ABSENT` on large parts or visible fasteners).
- **`BG_00_TestImage`** (top-right assembly removed): flags `#10 large_washer_1` and `#24 hex nut ...1.021` as `ABSENT` (plus scattered overlap `#13 M10_nuts_3`).
- **`BG_00_TestImage2`** (top-right assembly present but altered): `26 PRESENT, 0 ABSENT, 3 UNCERTAIN, 3 NOT_VISIBLE`; confidence on `#10` (`0.694 -> 0.587`) and `#24` (`0.620 -> 0.569`) drops, illustrating why pose/location checks (Problem 2) are needed beyond presence.
- **`BG_00_TestImage3`** (top-left bolt scribbled/altered): flags `#25 hex nut ...1.017` as `UNCERTAIN (sibling MAD outlier, sib_z=-3.44)` while keeping its intact washer `#7` `PRESENT`.
- **`TestCase2`** (top two M8 bolts missing): flags `#30 Bolts_M8_2` (`0.538`) and `#31 Bolts_M8_1` (`0.442`) as `UNCERTAIN`, while intact bottom bolts `#28`, `#29` are `PRESENT` (`0.742`, `0.674`) and 10 hidden parts are `NOT_VISIBLE`.

### Synthetic Inpainting Evaluation (`python eval/synthetic_eval.py`)
Leave-one-part-out `cv2.inpaint` across `BG_00` (`n=29`) and `TestCase2` (`n=22`):
- **Overall strict `ABSENT` detection**: Precision = `0.4000`, Recall = `0.2353`, F1 = `0.2963` (`TP=12, FP=18, FN=39`).
- **Per case**:
  - `BG_00`: `P=0.2917, R=0.2414, F1=0.2642`, `Flagged(ABSENT|UNCERTAIN)=0.4828` (`TP=7, FP=17, FN=22`). Note: 13 of the 17 FPs occurred in the single synthetic run where the entire `box` (`431k px`) was inpainted out, causing global ECC to lose assembly alignment; 3 FPs were `#32` (`0.401 -> 0.39`).
  - `TestCase2`: `P=0.8333, R=0.2273, F1=0.3571`, `Flagged(ABSENT|UNCERTAIN)=0.3636` (`TP=5, FP=1, FN=17`).
- **Honest failure analysis**: Single-part inpainting of concentric washers (`large_washer`, `0/8` strict `ABSENT`, `6/8` flagged) leaves the intact central hex bolt head whose rim keeps `chamfer_score` elevated; 1-px slivers (`M10_nuts`, `small_washer`) get smeared with adjacent metal edges by `INPAINT_TELEA`. On discrete fasteners (`hexnutstyle...`: `R=0.75`, `F1=0.60`; `box`: `F1=1.00`; `boltsm`: `P=0.75`), detection is clean.

---

## Problem 2: Location & Dimension Verification
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/architecture.png](docs/architecture.png).
