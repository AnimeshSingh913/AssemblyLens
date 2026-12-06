# AssemblyLens — Problem 2 Architecture: 3D Location & Dimension Verification

> **Scope**: Extending AssemblyLens from 2D part presence/absence (Problem 1) to metric **3D location, orientation, and dimensional tolerance verification** against the CAD assembly.  
> **Motivating example from data**: In `BG_00_TestImage2.png`, the top-right bolt/washer assembly is physically present (so a presence-only detector can score it `PRESENT` or `UNCERTAIN`), yet visually altered/displaced relative to `BG_00.png` and `FG_00.png`. Detecting whether a present fastener is rotated, cross-threaded, offset, or swapped for the wrong diameter/pitch requires 6-DoF pose alignment and metric geometry fitting.

---

## System Overview

![Architecture Diagram](architecture.png)

```mermaid
flowchart LR
    A["Multi-View Real Images<br/>+ Depth / Calibrated Rig"] --> B["1. Whole-Assembly 6-DoF Pose<br/>(FoundationPose / PnP + Render-and-Compare)"]
    C["3D CAD Assembly<br/>(B-Rep / Mesh + Nominal Specs)"] --> B
    B --> D["2. Pose-Aligned CAD Re-Rendering<br/>(Per-Part Stencil Masks & Expected Primitives)"]
    D --> E["3. Location & Orientation Check<br/>(Centroid/SE(3) Residual vs CAD Tolerance)"]
    A --> F["4. Part Instance Segmentation<br/>(Mask-Prompted SAM2 / Fine-Tuned Seg)"]
    D --> F
    F --> G["Geometry Fitting + Scale Calibration<br/>(Ellipse OD/ID, Hex Across-Flats, ArUco / Stereo mm/px)"]
    G --> H["Dimension Check vs CAD Spec ± Tol"]
    E --> I["5. Uncertainty Propagation &<br/>6. Multi-View Bayesian Fusion"]
    H --> I
    I --> J{"Pass / Out-of-Tol /<br/>Human Review"}
    C --> K["7. Domain-Randomized Synthetic Data<br/>(BlenderProc / Isaac Sim PBR)"]
    K --> B
    K --> F
```

---

## Core Pipeline Stages

### 1. Whole-Assembly 6-DoF Pose Estimation
Rather than assuming a fixed camera pose and relying on 2D affine ECC, estimate the rigid transform $T_{\text{cam}\leftarrow\text{CAD}} \in SE(3)$:
- **Coarse initialization**: Match local keypoint/edge descriptors (e.g., SuperPoint/LightGlue or CAD silhouette templates across sampled viewpoints) to establish 2D–3D correspondences and solve EPnP + RANSAC against known camera intrinsics $K$.
- **Refinement (Render-and-Compare)**: Run differentiable or iterative render-and-compare (e.g., MegaPose / FoundationPose) optimizing $T_{\text{cam}\leftarrow\text{CAD}}$ over edge alignment, depth/normal consistency (if RGB-D), and contour chamfer distance on the dominant rigid body (`box`, `side_cover`) so missing small fasteners do not bias pose.

### 2. Pose-Aligned CAD Re-Rendering
Using intrinsics $K$ and estimated pose $\hat{T}_{\text{cam}\leftarrow\text{CAD}}$, rasterize the 3D CAD assembly via a lightweight GPU offscreen renderer (PyRender / nvdiffrast):
- Produces pixel-exact **expected per-part stencil masks**, visible depth buffers (handling self-occlusion cleanly), projected 3D centroids, surface normals, and expected 2D geometric primitives (projected circles $\to$ ellipses, hex prisms $\to$ 6-vertex polygons).

### 3. Location & Orientation Verification
For each visible part $i$:
- **2D/3D Positional Residual**: Compare the detected part center in the real image (from segmented mask centroid or fitted primitive center) against the re-rendered CAD projection $\hat{u}_i = \pi(K \hat{T} p_i^{\text{CAD}})$, back-projected onto the local mounting plane using the known part normal to obtain metric offset $(\Delta x, \Delta y)$ in mm.
- **Orientation Residual**: For non-axisymmetric parts (`slanted_plate`, `side_cover`, hex nuts/bolts), compare fitted major-axis or hex-edge angle $\hat{\theta}_i$ against $\theta_i^{\text{CAD}}$.
- **Decision**: Flag `OUT_OF_POSITION` when $\|\Delta p_i\| > \tau_{\text{pos}}$ or $|\Delta \theta_i| > \tau_{\theta}$ (with angular symmetries mod $60^\circ$ for hex fasteners).

### 4. Part Segmentation, Geometry Fitting & Metric Dimension Check
- **Prompted Segmentation**: Prompt **SAM / SAM2** (fine-tuned on CAD-synthetic data) using each re-rendered CAD bounding box / center point as a geometric prompt to extract sub-pixel real part boundaries independent of color/lighting.
- **Primitive Geometry Fitting**:
  - **Washers / Cylindrical Bolts**: Fit RANSAC conic ellipses to inner/outer edges to measure major/minor axes $(a, b)$ and correct foreshortening via the mounting plane normal from $\hat{T}$ to recover true outer/inner diameter ($D_{\text{OD}}, D_{\text{ID}}$).
  - **Hex Nuts / Bolt Heads**: Fit a 6-line polygon / minimum-enclosing hexagon to extract across-flats distance $S$ (e.g., distinguishing M8 = 13 mm vs M10 = 16–17 mm) and circumdiameter.
  - **Plates / Brackets**: Fit minimum-area bounding rectangles / line segments to verify edge lengths and hole-to-edge distances.
- **Pixel-to-mm Calibration**: Convert pixel measurements using (a) calibrated stereo/RGB-D depth at the part plane, (b) known fiducials (ArUco/ChArUco board on the inspection bed), or (c) known rigid reference feature from the CAD (e.g., `box` width in mm + intrinsics $K$). Compare $\hat{d}_i \pm 2\sigma_d$ against CAD nominal $d_i^{\text{CAD}} \pm \text{tol}_i$.

### 5. Uncertainty Propagation & Human-in-the-Loop Gating
Propagate pose covariance $\Sigma_T$ (from render-and-compare Hessian / PnP residuals), edge-fit residual $\sigma_{\text{fit}}$, and scale calibration uncertainty $\sigma_s$ via first-order Jacobian / Monte Carlo sampling to obtain a metric measurement distribution $\mathcal{N}(\hat{d}_i, \sigma_{d,i}^2)$:
- Compute $P(|d_i - d_i^{\text{CAD}}| \le \text{tol}_i)$.
- Only issue autonomous `PASS` or `FAIL` when posterior probability exceeds $1 - \alpha$ (e.g., 98%); borderline or high-uncertainty parts (grazing angles, partial occlusion, motion blur) route to `UNCERTAIN` for operator sign-off.

### 6. Multi-View Fusion
Single-view inspection suffers from perspective foreshortening and occlusion (e.g., `hex nut ...1.001/.002/.027` hidden in view 1). Using calibrated multi-camera views (or a turntable/cobot sweep):
- Triangulate 3D part centers across views and fuse per-view geometric estimates using **inverse-variance weighting** ($\hat{d}_i = \sum_v w_v \hat{d}_{i,v} / \sum_v w_v$, where $w_v = 1/\sigma_{d,i,v}^2$ down-weights oblique views via $\cos(\text{viewing angle})$).
- Combine per-view presence log-odds so occluded parts in view 1 are verified cleanly in view 2.

### 7. Closing the CAD-to-Real Gap with Synthetic Training Data
Generate large-scale labeled training sets directly from the 3D CAD (BlenderProc / Isaac Sim):
- **Domain Randomization**: Randomize metallic PBR roughness/anisotropy, specular highlights, patterned workbenches, camera pose jitter, sensor noise, motion blur, and **deliberate defect injection** (missing fasteners, swapped M8/M10 parts, shifted/tilted bolts, loose washers).
- Train/fine-tune both the pose refiner and a lightweight domain-adapted segmentation head without manual real-world labeling.

### 8. Scalability & Latency Budget (Target < 1.5 s / Assembly)
| Stage | Typical Runtime (GPU) | Scaling Strategy |
|---|---|---|
| 6-DoF Pose (Coarse + Render-Compare) | ~180–300 ms | Run once per assembly on downscaled input |
| Offscreen CAD Re-Rendering | ~10 ms | Batched OpenGL/nvdiffrast shader |
| Batched Prompted Segmentation (SAM2-Tiny) | ~150–250 ms | Single image embedding + batched mask decoder for all $N$ part prompts |
| Geometry Fitting & Uncertainty | ~30 ms | Vectorized NumPy / C++ RANSAC per ROI |
| **Total (2–3 views)** | **~0.6–1.1 s** | Asynchronous multi-view GPU queue; TensorRT FP16 for edge deployment |

### 9. Key Risks & Mitigations
- **Perspective & Foreshortening**: Fitting raw 2D pixel diameters biases circular parts into ellipses. *Mitigation*: De-project edges onto the CAD-predicted mounting plane using $\hat{T}_{\text{cam}\leftarrow\text{CAD}}$ and normal $n_i$.
- **Scale Ambiguity (Monocular)**: Unknown camera-to-part distance scales all dimensions linearly. *Mitigation*: Require intrinsics + bed fiducial (ChArUco) or multi-view/RGB-D baseline; fall back to relative ratios (bolt-to-box) with explicit uncertainty penalty.
- **Occlusion & Concentric Stacking**: Bolts sit inside washers and nuts; adjacent parts occlude edges. *Mitigation*: Depth-aware CAD re-rendering masks out occluded arcs before conic/hex fitting, and multi-view fusion recovers hidden surfaces.
- **Specular Metal & Patterned Backgrounds**: Glare creates false edges on brushed steel/aluminum. *Mitigation*: Polarized ring illumination + multi-directional dome lighting, HDR exposure bracketing, and domain-randomized synthetic training.
