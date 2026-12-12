# 3D Vision Intelligence Studio — Architecture & Phase Plan

**Dataset:** ModelNet10 (10-class 3D CAD meshes in `.off` format: `bathtub`, `bed`, `chair`, `desk`, `dresser`, `monitor`, `night_stand`, `sofa`, `table`, `toilet`)  
**Framework:** Modular Python (`src/`) + Multi-Page Streamlit Application (`pages/`) + Kaggle GPU Pipeline (Multi-View Rendering & ResNet18 Classification)

---

## 1. Notebook-to-Module & Streamlit Page Mapping

> **Filename Note:** The 7 course notebooks inside `notebooks/` use clean filenames (`Sec1.ipynb`, `Sec_2.ipynb`, `o3d_Sec3 .ipynb`, `Sec4_Lab (1).ipynb`, `SEC_6.ipynb`, `sec7.ipynb`, `sec9.ipynb`), corresponding directly to the 7 sections specified in Phase 1.

| # | Course Notebook (`notebooks/`) | Topic | Exact `src/` Module | Streamlit Page (`pages/`) | Execution Target |
|---|---|---|---|---|---|
| 1 | `Sec1.ipynb` (`Sec1 (1).ipynb`) | Basic 2D Morphology (Dilation & Erosion) | `src/morphology_basic.py` | `pages/01_basic_morphology.py` | **Local (CPU)** |
| 2 | `Sec_2.ipynb` (`Sec_2 (1).ipynb`) | Advanced Morphology (Hit-or-Miss, Top-Hat, Black-Hat, Thinning, Thickening) | `src/morphology_advanced.py` | `pages/02_advanced_morphology.py` | **Local (CPU)** |
| 3 | `o3d_Sec3 .ipynb` (`o3d_Sec3 (1).ipynb`) | Open3D Point Clouds, Meshes, Uniform Sampling & Voxel Downsampling | `src/pointcloud_o3d.py` | `pages/03_open3d_pointcloud_studio.py` | **Local (CPU)** |
| 4 | `Sec4_Lab (1).ipynb` (`Sec4_Lab (1) (1).ipynb`) | Explicit Mesh Representation (V/E/F), Face Chaining, Area & Regular *n*-gon | `src/mesh_geometry.py` | `pages/04_shape_geometry_lab.py` | **Local (CPU)** |
| 5 | `SEC_6.ipynb` (`SEC_6 (1).ipynb`) | Phong Illumination Model (PyVista Off-Screen Rendering & Analytical NumPy) | `src/phong_renderer.py` | `pages/05_phong_lighting_studio.py` | **Local (CPU)** for interactive single-object preview; **Kaggle GPU** for full ModelNet10 batch multi-view rendering |
| 6 | `sec7.ipynb` (`sec7.ipynb`) | Discrete-Time Markov Chain State Modeling & Forecasting | `src/markov_chain.py` | `pages/06_markov_view_planner.py` | **Local (CPU)** |
| 7 | `sec9.ipynb` (`sec9 (1).ipynb`) | Local Feature Detection & Descriptors (SIFT & SURF) | `src/feature_descriptors.py` | `pages/07_sift_surf_features.py` | **Local (CPU)** |

### Supporting Platform & Deep Learning Modules (Planned in Later Phases)

| Purpose | Target Module / File | Streamlit Page | Execution Target |
|---|---|---|---|
| ModelNet10 `.off` ingestion, train/test indexing, normalization, caching | `src/dataset_pipeline.py` | Shared across all pages | **Local (CPU)** (sample/local subset) & **Kaggle** (full dataset) |
| Multi-view 2D silhouette / shaded rendering from ModelNet10 meshes | `src/multiview_renderer.py` (extends `src/phong_renderer.py`) | Used by Pages 01, 02, 05, 07, 08 | **Kaggle GPU** (full dataset batch) + **Local (CPU)** (single-mesh on-demand) |
| ResNet18 Multi-View 3D Object Classifier architecture & inference | `models/resnet18_multiview.py` + `src/inference.py` | `pages/08_resnet18_classifier.py` | **Kaggle GPU** (training) → **Local (CPU)** (checkpoint inference) |
| Central paths, ModelNet10 class names, Phong & training hyperparameters | `config/settings.yaml` + `src/config_loader.py` | Shared | **Local & Kaggle** |
| Studio landing dashboard & navigation | `app.py` (project root) | Home page | **Local (CPU)** |

---

## 2. Detailed Notebook Extraction & Implementation Notes

### Notebook 1 — `Sec1.ipynb` → `src/morphology_basic.py`
- **Algorithms:** 2D Morphological Dilation and Erosion using a configurable structuring element (notebook uses `5x5` ones kernel).
- **Libraries:** `cv2`, `numpy`, `matplotlib.pyplot`.
- **Key Functions:** `cv2.imread`, `np.ones((5, 5))`, `cv2.dilate`, `cv2.erode`.
- **Studio Integration:** Applied directly to rendered 2D projections / depth silhouettes of ModelNet10 objects (or user-uploaded images) with interactive kernel size, shape (`RECT`, `ELLIPSE`, `CROSS`), and iteration controls.

### Notebook 2 — `Sec_2.ipynb` → `src/morphology_advanced.py`
- **Algorithms:**
  - Manual **Hit-or-Miss Transform** splitting a ternary `{-1, 0, 1}` structuring element into foreground `B1` and background `B2`, computing `cv2.erode(A, B1) & cv2.erode(1 - A, B2)`.
  - **White Top-Hat** (`cv2.MORPH_TOPHAT`) and **Black Top-Hat** (`cv2.MORPH_BLACKHAT`) with a `15x15` rectangular kernel.
  - **Morphological Thinning / Skeletonization** (`skimage.morphology.thin`) on binary thresholded images.
  - **Morphological Thickening** via dual inverse thinning (`1 - thin(1 - binary01)`).
- **Libraries:** `cv2`, `numpy`, `matplotlib.pyplot`, `skimage.morphology`.
- **Key Functions:** `cv2.erode(..., borderType=cv2.BORDER_CONSTANT, borderValue=0)`, `cv2.bitwise_and`, `matrix_to_img(mat)`, `cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))`, `cv2.morphologyEx`, `cv2.cvtColor`, `cv2.threshold`, `thin`.
- **Fixes Required:** Correct Cell 0 typo (`i0mport cv2`) and parameterize binary thresholds, kernel sizes, and custom Hit-or-Miss kernels cleanly for ModelNet10 silhouettes.

### Notebook 3 — `o3d_Sec3 .ipynb` → `src/pointcloud_o3d.py`
- **Algorithms:**
  - Point cloud I/O (`.pcd` / `.ply` read & write) and triangle mesh loading (`.ply` / `.off`).
  - Uniform point cloud sampling from triangle meshes (`sample_points_uniformly`).
  - Uniform mesh painting (`paint_uniform_color`).
  - Voxel Grid Downsampling (`voxel_down_sample`) for point count reduction and faster downstream processing.
- **Libraries:** `open3d`, `numpy`, `PIL.Image`, `tarfile`, `wget`.
- **Key Functions:** `o3d.io.read_point_cloud`, `o3d.io.write_point_cloud`, `o3d.io.read_triangle_mesh`, `mesh.sample_points_uniformly(number_of_points=...)`, `mesh.paint_uniform_color([r, g, b])`, `pcd.voxel_down_sample(voxel_size=...)`.
- **Fixes & Adaptation:**
  - Fix undefined `pcd_dragon` in Cell 26 by explicitly sampling points from the loaded mesh prior to voxel downsampling.
  - Replace blocking desktop `o3d.visualization.draw_geometries` inside Streamlit with headless Plotly/PyVista 3D rendering while retaining Open3D as the geometry processing backend.

### Notebook 4 — `Sec4_Lab (1).ipynb` → `src/mesh_geometry.py`
- **Algorithms:**
  - Explicit 3-table mesh topology representation (`Vertices`, `Edges`, `Faces` DataFrames).
  - Edge-chaining algorithm (`face_vertices`) reconstructing ordered closed vertex loops from unordered face edges.
  - Euclidean edge length calculation (`np.linalg.norm`).
  - Triangle area via 3D cross product ($\text{area} = \frac{1}{2} \| (B - A) \times (C - A) \|$) and total mesh surface area.
  - Vectorized parametric regular *n*-gon generation ($\theta_i = 2\pi i / n$, $x_i = r\cos\theta_i$, $y_i = r\sin\theta_i$) with translation, scaling, and rotation.
- **Libraries:** `numpy`, `pandas`, `matplotlib.pyplot`, `mpl_toolkits.mplot3d.art3d.Poly3DCollection`.
- **Key Functions:** `face_vertices`, `plot_mesh`, `edge_length`, `triangle_area`, `np.cross`, `np.linalg.norm`.
- **Studio Integration:** Support both the educational synthetic mesh / regular *n*-gon lab AND extracting V/E/F tables, edge-length distributions, and total surface area from real ModelNet10 meshes.

### Notebook 5 — `SEC_6.ipynb` → `src/phong_renderer.py`
- **Algorithms:**
  - Complete Phong illumination model: $I = I_E + K_A I_{AL} + K_D (N \cdot L) I_L + K_S (V \cdot R)^n I_L$.
  - Component isolation (Ambient, Diffuse, Specular, Combined).
  - Specular shininess exponent sweep ($n \in [1, 128]$).
  - Camera orbiting and custom scene lighting (`remove_all_lights()` + `pv.Light(light_type='scene light')`).
  - Off-screen RGB image capture (`pl.screenshot(return_img=True)`).
  - Exact per-point NumPy analytical Phong solver (`normalize`, `phong_point`) verified against the lecture triangle example.
- **Libraries:** `pyvista`, `numpy`, `matplotlib.pyplot`.
- **Key Functions:** `make_plotter`, `pv.Plotter(off_screen=True)`, `pv.Sphere`, `pv.PolyData`, `pv.Light`, `render_sphere`, `render_with_cam`, `normalize`, `phong_point`.
- **Fixes Required:** Fix syntax error on `SEC_6.ipynb` Cell 17 (`max( .dot(V, R), 0)` → `max(np.dot(V, R), 0)`). Extend `render_sphere`/`render_with_cam` to render any normalized ModelNet10 mesh from arbitrary azimuth/elevation viewpoints.

### Notebook 6 — `sec7.ipynb` → `src/markov_chain.py`
- **Algorithms:**
  - Finite-state discrete-time Markov Chain with state list and row-stochastic transition matrix $P$.
  - Stochastic matrix validation (each row sums to `1.0`).
  - Monte Carlo state-sequence forecasting over $N$ steps with exact trajectory probability computation.
- **Libraries:** `numpy`, `random`.
- **Key Functions:** `activity_forecast(days)`, `np.random.choice(..., p=...)`.
- **Fixes & Adaptation:**
  - Fix the two bugs in `sec7.ipynb`: (1) Cell 2 validation summed `transitionMatrix[1]` twice instead of checking every row against `1.0`, and (2) the `"Run"` transition branch hardcoded `0.5`/`0.2` probabilities that mismatched `transitionMatrix[1] = [0.1, 0.6, 0.3]`.
  - Generalize into a reusable `MarkovChain` class supporting both the course activity example and **3D Active Viewpoint / Inspection State Transitions** (e.g., modeling sequential camera viewpoints or multi-view classification confidence state transitions on ModelNet10 objects).

### Notebook 7 — `sec9.ipynb` → `src/feature_descriptors.py`
- **Algorithms:**
  - **SIFT** keypoint detection and 128-D descriptor extraction (`cv2.SIFT_create`), with `contrastThreshold` filtering (default `0.04` vs. stronger features e.g. `0.15`) and rich keypoint visualization (`DRAW_RICH_KEYPOINTS`).
  - **SURF** keypoint detection via `mahotas.features.surf.surf` with RGBA-to-RGB alpha channel stripping and `mahotas.colors.rgb2grey` conversion.
- **Libraries:** `cv2`, `mahotas` (`mahotas.features.surf`, `mahotas.colors.rgb2grey`), `matplotlib.pyplot`.
- **Key Functions:** `cv2.SIFT_create`, `detectAndCompute`, `cv2.drawKeypoints`, `mahotas.imread`, `mahotas.colors.rgb2grey`, `surf.surf`.
- **Studio Integration:** Extract SIFT/SURF keypoints on rendered multi-view ModelNet10 projections, compare viewpoint invariance across camera angles, and provide graceful fallback/status messaging if `mahotas` is unavailable on a given OS build.

---

## 3. Compute Split: Local Machine vs. Kaggle GPU

| Workload | Environment | Reason & Artifact Flow |
|---|---|---|
| **Dataset inspection & sample ModelNet10 `.off` loading** | **Local (CPU)** | Fast parsing of individual meshes in `data/raw/ModelNet10/` for interactive exploration and unit tests. |
| **Full ModelNet10 Multi-View Rendering** (all 4,899 meshes × $V$ camera views with Phong shading) | **Kaggle GPU (P100 / T4)** | Rendering ~40,000–60,000 views takes minutes on Kaggle headless rendering vs. hours locally. Export rendered dataset archive / metadata manifest to `data/rendered/` (or keep full rendered cache on Kaggle Dataset). |
| **ResNet18 Multi-View Classifier Training** (PyTorch + torchvision pretrained ResNet18 fine-tuning, validation, metrics, confusion matrix) | **Kaggle GPU (P100 / T4)** | Requires CUDA acceleration for multi-epoch CNN training. Save best weights (`best_resnet18_modelnet10.pt`), training history JSON, and evaluation plots, then download into local `checkpoints/` and `outputs/metrics/`. |
| **All 7 Course Algorithm Modules** (Sec1, Sec2, Open3D Sec3, Geometry Sec4, Interactive Phong Sec6, Markov Sec7, SIFT/SURF Sec9) | **Local (CPU)** | Lightweight per-object / per-image operations run in milliseconds to seconds locally. |
| **Single-Object Multi-View Inference with Trained ResNet18** | **Local (CPU)** | Loads downloaded `checkpoints/best_resnet18_modelnet10.pt` in `torch.no_grad()` eval mode; fast CPU inference for a single 3D mesh's rendered views inside Streamlit. |
| **Streamlit Multi-Page Studio UI & Pytest Suite** | **Local (CPU)** | Interactive frontend (`streamlit run app.py`) and automated unit tests (`pytest tests/`). |

---

## 4. Folder Structure Created (Phase 1)

```text
AI_Projects/
├── PLAN.md                   # This architecture & phase plan
├── requirements.txt          # Initial Python 3.11 dependency specification
├── notebooks/                # Original 7 course notebooks (read-only reference)
├── config/                   # YAML configuration files (paths, ModelNet10 classes, hyperparams)
├── data/
│   ├── raw/                  # ModelNet10 raw .off meshes (git-ignored)
│   ├── rendered/             # Multi-view rendered PNGs + manifests (from Kaggle / local renderer)
│   └── processed/            # Cached point clouds, feature descriptors, split tables
├── src/                      # Modular core Python package (one module per notebook + pipeline)
├── pages/                    # Streamlit multipage UI screens (01–08)
├── models/                   # PyTorch model definitions (ResNet18 multi-view architecture)
├── checkpoints/              # Trained model weights downloaded from Kaggle GPU (.pt)
├── outputs/
│   ├── figures/              # Exported plots, confusion matrices, Phong grids
│   ├── metrics/              # Training curves, accuracy/F1 JSON reports
│   └── exports/              # Exported point clouds (.pcd/.ply) and processed images
└── tests/                    # Automated pytest unit tests for every src/ module
```

---

## 5. Strict Phase Roadmap

- **Phase 1 — Discovery, Architecture & Scaffolding** *(Complete)*
  - Inspect all 7 notebooks, extract algorithms/libraries/functions, create folder structure, `requirements.txt`, and `PLAN.md`.
- **Phase 2 — Dataset Pipeline (`ModelNet10`)** *(Next)*
  - Implement `config/settings.yaml` and `src/dataset_pipeline.py` (ModelNet10 `.off` parser, mesh normalization, class/split indexing, sample data utilities, and unit tests).
- **Phase 3 — Core Course Modules (`src/`) & Unit Tests**
  - Implement all 7 modules cleanly with type hints, docstrings, bug fixes from source notebooks, and `pytest` coverage.
- **Phase 4 — Kaggle GPU Pipeline (Multi-View Rendering & ResNet18 Training)**
  - Create Kaggle-ready rendering & training script/notebook, train ResNet18 on rendered ModelNet10 views, and import checkpoints + evaluation reports into `checkpoints/` and `outputs/metrics/`.
- **Phase 5 — Streamlit Studio (`app.py` + `pages/01..08`)**
  - Build the interactive multi-page 3D Vision Intelligence Studio connecting all 7 modules + ResNet18 3D classifier.
- **Phase 6 — End-to-End Verification & Documentation**
  - Run full `pytest` suite, smoke-test all Streamlit pages, and finalize `README.md`.
