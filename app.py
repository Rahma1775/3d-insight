"""3D INSIGHT — Multi-View 3D Vision Intelligence Studio (Streamlit Application).

Production-grade dark-theme interface covering all 8 proposal sections:
  1. 3D Object Explorer (Interactive Plotly Mesh / Wireframe / Point Cloud)
  2. Geometry Analysis (KPIs + Interactive Voxel Downsampling Comparison)
  3. Image Processing Studio (All 7 Morphological Operations + Kernel Slider)
  4. Lighting Analysis (Live Pure NumPy/OpenCV Phong Illumination & Decomposition)
  5. Feature Extraction (SIFT Keypoints + Cross-Viewpoint Matching)
  6. Object Recognition (4 Trained Models, Default MobileNetV3_Small, Dual-Level Eval)
  7. Viewpoint Intelligence (Markov Transition Heatmap + Predictor + Simulator)
  8. Analysis Dashboard (Live Model Benchmark Table, Per-Class Metrics & All 6 Plots)
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

import backend as bk

# =============================================================================
# PAGE CONFIGURATION & DARK STUDIO THEME CSS
# =============================================================================

st.set_page_config(
    page_title="3D INSIGHT — 3D Vision Intelligence Studio",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #14213d 0%, #0b1020 55%, #070b14 100%);
        color: #f1f5f9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f1629;
        border-right: 1px solid rgba(56, 189, 248, 0.16);
    }
    .hero-banner {
        background: linear-gradient(125deg, rgba(14, 165, 233, 0.18), rgba(99, 102, 241, 0.16));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: rgba(19, 26, 46, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.6rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #a5b4fc;
        margin-top: 0.15rem;
    }
    .winner-box {
        background: linear-gradient(125deg, rgba(16, 185, 129, 0.16), rgba(56, 189, 248, 0.14));
        border: 1px solid rgba(52, 211, 153, 0.42);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.18);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    div[data-testid="stMetric"] {
        background: rgba(19, 26, 46, 0.86);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.7)",
    font=dict(color="#E2E8F0"),
    margin=dict(l=16, r=16, t=42, b=16),
)

NAV_SECTIONS = [
    "1. 3D Object Explorer",
    "2. Geometry Analysis",
    "3. Image Processing Studio",
    "4. Lighting Analysis",
    "5. Feature Extraction",
    "6. Object Recognition",
    "7. Viewpoint Intelligence",
    "8. Analysis Dashboard",
]

MORPH_DESCRIPTIONS = {
    "Dilation": "Expands bright foreground regions using the structuring element — bridges gaps and thickens silhouettes.",
    "Erosion": "Shrinks bright foreground boundaries — suppresses thin noise spikes and separates touching components.",
    "Hit-or-Miss": "Template-matching binary morphology detecting exact local foreground/background structural patterns.",
    "Top-Hat": "Original grayscale minus Opening — isolates bright fine protrusions and specular ridges smaller than the kernel.",
    "Black-Hat": "Closing minus original grayscale — highlights dark crevices, cavities, and recessed geometric seams.",
    "Thinning": "Iteratively peels boundary pixels while preserving topology to extract the medial-axis skeleton.",
    "Thickening": "Dual of thinning — grows object silhouettes outward without merging distinct connected components.",
}


# =============================================================================
# CACHED LOADERS (@st.cache_resource & @st.cache_data)
# =============================================================================

@st.cache_data(show_spinner=False)
def cached_discover_samples() -> dict[str, str]:
    catalog = bk.discover_sample_off_meshes()
    return {k: str(v) for k, v in catalog.items()}


def _build_o3d_mesh(verts: np.ndarray, faces: np.ndarray) -> Any:
    return bk.build_triangle_mesh(verts, faces)


def decode_uploaded_2d_image(uploaded_file: Any, max_side: int = 768) -> np.ndarray:
    """Safely decode an uploaded .png/.jpg/.jpeg image into an RGB uint8 NumPy array."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        if max(pil_img.size) > max_side:
            pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(pil_img, dtype=np.uint8)
    except Exception:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode uploaded image as a valid PNG or JPEG.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return rgb


@st.cache_data(show_spinner=False)
def cached_load_mesh_payload(
    source_mode: str,
    file_path: str | None = None,
    uploaded_bytes: bytes | None = None,
    uploaded_name: str = "uploaded.off",
) -> dict[str, Any]:
    """Load, validate, and compute base geometric stats once per mesh selection."""
    if source_mode == "upload":
        assert uploaded_bytes is not None
        mesh = bk.load_off_from_bytes(uploaded_bytes, filename=uploaded_name)
        display_name = uploaded_name
        mesh_id = hashlib.md5(uploaded_bytes).hexdigest()[:12]
    else:
        assert file_path is not None
        mesh = bk.load_off_mesh(file_path)
        display_name = Path(file_path).name
        mesh_id = hashlib.md5(file_path.encode("utf-8")).hexdigest()[:12]

    norm_mesh = bk.normalize_mesh(mesh, center_method="centroid", target_scale=1.0)
    raw_data = bk.extract_mesh_data(mesh)
    norm_data = bk.extract_mesh_data(norm_mesh)
    stats = bk.get_mesh_stats(mesh)
    geom = bk.analyze_mesh_geometry(mesh)

    return {
        "mesh_id": mesh_id,
        "display_name": display_name,
        "raw_vertices": raw_data["vertices"],
        "raw_faces": raw_data["faces"],
        "raw_edges": raw_data["edges"],
        "norm_vertices": norm_data["vertices"],
        "norm_faces": norm_data["faces"],
        "stats": stats,
        "geom": geom,
    }


@st.cache_data(show_spinner=False)
def cached_render_six_views(mesh_id: str, norm_verts: np.ndarray, norm_faces: np.ndarray, image_size: int = 224) -> dict[str, dict[str, Any]]:
    views: dict[str, dict[str, Any]] = {}
    for vp in bk.CANONICAL_VIEWPOINT_NAMES:
        views[vp] = bk.render_mesh_view_phong_np(
            norm_verts,
            faces=norm_faces,
            viewpoint=vp,
            image_size=image_size,
            normalize=False,
        )
    return views


@st.cache_resource(show_spinner=False)
def cached_load_model(model_name: str) -> dict[str, Any]:
    return bk.load_model_checkpoint(model_name=model_name, checkpoints_dir="checkpoints", device="cpu")


@st.cache_data(show_spinner=False)
def cached_markov_model(num_sequences: int, seq_length: int, seed: int, smoothing: float) -> dict[str, Any]:
    return bk.build_viewpoint_markov_model(
        num_sequences=num_sequences,
        seq_length=seq_length,
        seed=seed,
        laplace_smoothing=smoothing,
    )


@st.cache_data(show_spinner=False)
def cached_load_dashboard_metrics(metrics_dir: str = "outputs/metrics") -> dict[str, Any]:
    base = Path(metrics_dir)
    out: dict[str, Any] = {"available": False, "plots": {}}
    comp_csv = base / "model_comparison.csv"
    per_cls_csv = base / "per_class_metrics.csv"
    best_json = base / "best_model_info.json"
    metrics_json = base / "metrics.json"

    if comp_csv.exists():
        out["comparison_df"] = pd.read_csv(comp_csv)
        out["available"] = True
    if per_cls_csv.exists():
        out["per_class_df"] = pd.read_csv(per_cls_csv)
    if best_json.exists():
        out["best_info"] = json.loads(best_json.read_text(encoding="utf-8"))
    if metrics_json.exists():
        out["metrics_json"] = json.loads(metrics_json.read_text(encoding="utf-8"))

    plot_names = [
        ("Model Benchmark Comparison", "model_benchmark_comparison.png"),
        ("Training & Validation Curves", "training_curves.png"),
        ("Normalized Confusion Matrix", "confusion_matrix.png"),
        ("Per-Class Precision / Recall / F1", "per_class_f1.png"),
        ("Sample Phong 6-View Renders", "sample_rendered_views.png"),
        ("Misclassified Test Objects", "misclassified_examples.png"),
    ]
    for title, fname in plot_names:
        p = base / fname
        if p.exists():
            out["plots"][title] = str(p)
    return out


# =============================================================================
# PLOTLY 3D HELPERS
# =============================================================================

def build_plotly_3d_figure(
    verts: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray | None = None,
    mode: str = "Shaded 3D Mesh",
    pcd_points: np.ndarray | None = None,
    height: int = 540,
) -> go.Figure:
    fig = go.Figure()

    if mode == "Shaded 3D Mesh":
        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color="#60A5FA",
                opacity=1.0,
                flatshading=False,
                lighting=dict(ambient=0.35, diffuse=0.75, specular=0.45, roughness=0.4, fresnel=0.2),
                lightposition=dict(x=120, y=-180, z=200),
                name="3D Mesh",
            )
        )
    elif mode == "Wireframe":
        edge_arr = edges if edges is not None else bk.extract_unique_edges(faces)
        # Cap wireframe segments at 12,000 for smooth interactive frame rates on ultra-dense meshes
        if len(edge_arr) > 12000:
            step = max(1, len(edge_arr) // 12000)
            edge_arr = edge_arr[::step]
        p0 = verts[edge_arr[:, 0]]
        p1 = verts[edge_arr[:, 1]]
        n_e = len(edge_arr)
        xs = np.empty(n_e * 3, dtype=np.float64)
        ys = np.empty(n_e * 3, dtype=np.float64)
        zs = np.empty(n_e * 3, dtype=np.float64)
        xs[0::3], xs[1::3], xs[2::3] = p0[:, 0], p1[:, 0], np.nan
        ys[0::3], ys[1::3], ys[2::3] = p0[:, 1], p1[:, 1], np.nan
        zs[0::3], zs[1::3], zs[2::3] = p0[:, 2], p1[:, 2], np.nan

        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=dict(color="#38BDF8", width=1.6),
                name="Wireframe",
            )
        )
    else:
        pts = pcd_points if pcd_points is not None else verts
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(
                    size=2.4,
                    color=pts[:, 2],
                    colorscale="Turbo",
                    opacity=0.92,
                ),
                name="Point Cloud",
            )
        )

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            bgcolor="#0B1020",
            aspectmode="data",
            xaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", showbackground=False),
            yaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", showbackground=False),
            zaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", showbackground=False),
            camera=dict(eye=dict(x=1.55, y=-1.65, z=1.15)),
        ),
    )
    return fig


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <p class="hero-title">{title}</p>
            <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# GLOBAL SIDEBAR: 3D MESH SELECTOR & 8-SECTION NAVIGATION
# =============================================================================

with st.sidebar:
    st.markdown("## 🧊 3D INSIGHT")
    st.caption("ModelNet10 Multi-View Vision Intelligence Studio")
    st.divider()

    st.markdown("### Active 3D Object")
    samples = cached_discover_samples()
    source_choice = st.radio(
        "Mesh Source",
        options=["Sample ModelNet10 Object", "Upload Custom .off File"],
        index=0,
        label_visibility="collapsed",
    )

    mesh_payload: dict[str, Any] | None = None
    load_error: str | None = None

    if source_choice == "Sample ModelNet10 Object":
        if not samples:
            load_error = "No sample `.off` files found under `data/raw/ModelNet10/`."
        else:
            sample_labels = list(samples.keys())
            default_idx = next((i for i, k in enumerate(sample_labels) if "chair" in k.lower()), 0)
            chosen_label = st.selectbox("Select ModelNet10 Mesh", sample_labels, index=default_idx)
            try:
                mesh_payload = cached_load_mesh_payload("sample", file_path=samples[chosen_label])
            except Exception as exc:
                load_error = f"Failed to load `{chosen_label}`: {exc}"
    else:
        uploaded = st.file_uploader("Upload `.off` 3D Mesh", type=["off"])
        if uploaded is not None:
            try:
                mesh_payload = cached_load_mesh_payload(
                    "upload",
                    uploaded_bytes=uploaded.getvalue(),
                    uploaded_name=uploaded.name,
                )
            except Exception as exc:
                load_error = f"Invalid `.off` file: {exc}"
        elif samples:
            st.info("Upload a `.off` file above, or switch to Sample ModelNet10 Object.")

    if load_error:
        st.error(load_error)

    if mesh_payload is not None:
        s = mesh_payload["stats"]
        st.markdown(
            f'<span class="badge-pill">{mesh_payload["display_name"]}</span><br>'
            f'<small style="color:#94a3b8;">{s["num_vertices"]:,} verts · {s["num_faces"]:,} faces · {s["num_edges"]:,} edges</small>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### Studio Modules")
    active_section = st.radio(
        "Navigate",
        options=NAV_SECTIONS,
        index=0,
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("Pure PyTorch · OpenCV Phong · Zero Hugging Face")


def require_mesh() -> dict[str, Any]:
    if mesh_payload is None:
        st.warning("Select a sample ModelNet10 mesh or upload a `.off` file in the sidebar to run this module.")
        st.stop()
    return mesh_payload


# =============================================================================
# SECTION 1: 3D OBJECT EXPLORER
# =============================================================================

if active_section == NAV_SECTIONS[0]:
    mp = require_mesh()
    render_hero(
        "1. 3D Object Explorer",
        f"Interactive 3D inspection of **{mp['display_name']}** across Shaded Mesh, Wireframe, and Uniformly Sampled Point Cloud modes.",
    )

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1.5, 1.5])
    with c_ctrl1:
        view_mode = st.radio(
            "Rendering Mode",
            options=["Shaded 3D Mesh", "Wireframe", "Point Cloud"],
            horizontal=True,
        )
    with c_ctrl2:
        use_normalized = st.toggle("Normalize to Unit Sphere", value=True)
    with c_ctrl3:
        pcd_n = st.slider("Point Cloud Samples", 500, 6000, 2048, step=256, disabled=(view_mode != "Point Cloud"))

    verts_vis = mp["norm_vertices"] if use_normalized else mp["raw_vertices"]
    faces_vis = mp["norm_faces"] if use_normalized else mp["raw_faces"]
    pcd_pts = None
    if view_mode == "Point Cloud":
        o3d_tmp = _build_o3d_mesh(verts_vis, faces_vis)
        pcd_obj = bk.sample_point_cloud_uniform(o3d_tmp, number_of_points=pcd_n, seed=42)
        pcd_pts = np.asarray(pcd_obj.points)

    fig3d = build_plotly_3d_figure(
        verts_vis,
        faces_vis,
        edges=mp["raw_edges"],
        mode=view_mode,
        pcd_points=pcd_pts,
        height=540,
    )
    st.plotly_chart(fig3d, width="stretch")

    st.markdown("#### Canonical 6-View Phong Projections (Domain-Matched to Trained Models)")
    six_views = cached_render_six_views(mp["mesh_id"], mp["norm_vertices"], mp["norm_faces"], image_size=224)
    cols6 = st.columns(6)
    for col, vp in zip(cols6, bk.CANONICAL_VIEWPOINT_NAMES):
        with col:
            st.image(six_views[vp]["rgb"], caption=f"{vp} ({six_views[vp]['render_ms']:.1f} ms)", width="stretch")


# =============================================================================
# SECTION 2: GEOMETRY ANALYSIS
# =============================================================================

elif active_section == NAV_SECTIONS[1]:
    mp = require_mesh()
    s = mp["stats"]
    geom = mp["geom"]
    render_hero(
        "2. Geometry Analysis",
        f"Quantitative mesh topology, surface area, bounding box, triangle/edge distributions, and interactive voxel downsampling for **{mp['display_name']}**.",
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Vertices (V)", f"{s['num_vertices']:,}")
    with k2:
        render_kpi_card("Faces (F)", f"{s['num_faces']:,}")
    with k3:
        render_kpi_card("Unique Edges (E)", f"{s['num_edges']:,}")
    with k4:
        render_kpi_card("Surface Area", f"{s['surface_area']:.3f}")
    with k5:
        ext = s["bbox_extent"]
        render_kpi_card("Bounding Box", f"{ext[0]:.2f}×{ext[1]:.2f}×{ext[2]:.2f}", "W × D × H")
    with k6:
        wt = "Watertight" if s["is_watertight"] else "Open Manifold"
        render_kpi_card("Euler χ (V-E+F)", f"{s['euler_characteristic']}", wt)

    # Distributions of Triangle Areas & Edge Lengths
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        fig_area = go.Figure(
            go.Histogram(x=geom["triangle_areas"], nbinsx=35, marker_color="#38BDF8", opacity=0.88)
        )
        fig_area.update_layout(
            title="Triangle Area Distribution",
            xaxis_title="Triangle Area",
            yaxis_title="Count",
            height=320,
            **PLOTLY_DARK_LAYOUT,
        )
        st.plotly_chart(fig_area, width="stretch")
    with col_h2:
        fig_edge = go.Figure(
            go.Histogram(x=geom["edge_lengths"], nbinsx=35, marker_color="#818CF8", opacity=0.88)
        )
        fig_edge.update_layout(
            title="Edge Length Distribution",
            xaxis_title="Edge Length",
            yaxis_title="Count",
            height=320,
            **PLOTLY_DARK_LAYOUT,
        )
        st.plotly_chart(fig_edge, width="stretch")

    st.divider()
    st.markdown("### Interactive Point Cloud Sampling & Voxel Downsampling Comparison")
    vcol1, vcol2 = st.columns(2)
    with vcol1:
        n_sample_pts = st.slider("Uniform Sample Points", 512, 8192, 3072, step=256)
    with vcol2:
        voxel_size = st.slider("Voxel Grid Size (Normalized Unit Sphere)", 0.02, 0.25, 0.08, step=0.01)

    o3d_norm = _build_o3d_mesh(mp["norm_vertices"], mp["norm_faces"])
    orig_pcd = bk.sample_point_cloud_uniform(o3d_norm, number_of_points=n_sample_pts, seed=42)
    down_pcd, vstats = bk.voxel_downsample_point_cloud(orig_pcd, voxel_size=voxel_size)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Points", f"{vstats['before_points']:,}")
    m2.metric("Downsampled Points", f"{vstats['after_points']:,}")
    m3.metric("Point Reduction", f"{vstats['reduction_percent']:.1f}%")
    m4.metric("Voxel Size", f"{vstats['voxel_size']:.2f}")

    pcol1, pcol2 = st.columns(2)
    with pcol1:
        st.caption(f"Original Uniform Point Cloud ({vstats['before_points']:,} pts)")
        st.plotly_chart(
            build_plotly_3d_figure(
                mp["norm_vertices"], mp["norm_faces"], mode="Point Cloud",
                pcd_points=np.asarray(orig_pcd.points), height=420,
            ),
            width="stretch",
        )
    with pcol2:
        st.caption(f"Voxel-Downsampled Point Cloud ({vstats['after_points']:,} pts, voxel={voxel_size:.2f})")
        st.plotly_chart(
            build_plotly_3d_figure(
                mp["norm_vertices"], mp["norm_faces"], mode="Point Cloud",
                pcd_points=np.asarray(down_pcd.points), height=420,
            ),
            width="stretch",
        )


# =============================================================================
# SECTION 3: IMAGE PROCESSING STUDIO (ALL 7 MORPHOLOGY OPERATIONS)
# =============================================================================

elif active_section == NAV_SECTIONS[2]:
    render_hero(
        "3. Image Processing Studio — Mathematical Morphology",
        "Interactive morphological analysis across all 7 operations (Dilation, Erosion, Hit-or-Miss, Top-Hat, Black-Hat, Thinning, Thickening) on 3D mesh renders or custom 2D images.",
    )

    img_source_morph = st.radio(
        "2D Input Source",
        options=["Active 3D Mesh Render", "Upload Custom 2D Image (.png/.jpg/.jpeg)"],
        index=0,
        horizontal=True,
        key="morph_input_source",
    )

    source_rgb: np.ndarray | None = None
    source_caption = ""
    default_thresh = 25

    if img_source_morph == "Active 3D Mesh Render":
        mp = require_mesh()
        c1, c2, c3, c4 = st.columns([1.2, 1.5, 1.3, 1.2])
        with c1:
            vp_morph = st.selectbox("Viewpoint", list(bk.CANONICAL_VIEWPOINT_NAMES), index=0)
        with c2:
            op_name = st.selectbox("Morphological Operation", list(bk.MORPHOLOGY_OPERATIONS), index=0)
        with c3:
            k_size = st.slider("Kernel Size (odd)", min_value=3, max_value=21, value=7, step=2)
        with c4:
            k_shape = st.selectbox("Kernel Shape", ["rect", "ellipse", "cross"], index=0)

        view_res = bk.render_mesh_view_phong_np(
            mp["norm_vertices"], faces=mp["norm_faces"], viewpoint=vp_morph, image_size=320, normalize=False
        )
        source_rgb = view_res["rgb"]
        source_caption = f"Rendered 2D View ({vp_morph})"
        default_thresh = 25
    else:
        up_img = st.file_uploader(
            "Upload 2D Image (.png, .jpg, .jpeg)",
            type=["png", "jpg", "jpeg"],
            key="morph_custom_2d_uploader",
        )
        c2, c3, c4 = st.columns([1.5, 1.3, 1.2])
        with c2:
            op_name = st.selectbox("Morphological Operation", list(bk.MORPHOLOGY_OPERATIONS), index=0)
        with c3:
            k_size = st.slider("Kernel Size (odd)", min_value=3, max_value=21, value=7, step=2)
        with c4:
            k_shape = st.selectbox("Kernel Shape", ["rect", "ellipse", "cross"], index=0)
        default_thresh = 127

        if up_img is None:
            st.info("Upload a `.png`, `.jpg`, or `.jpeg` image above to test all 7 morphological operations directly.")
            st.stop()
        try:
            source_rgb = decode_uploaded_2d_image(up_img)
            source_caption = f"Uploaded Image ({up_img.name} · {source_rgb.shape[1]}×{source_rgb.shape[0]})"
        except Exception as exc:
            st.error(f"Failed to decode uploaded image: {exc}")
            st.stop()

    thresh_val = st.slider("Binary Silhouette Threshold", min_value=5, max_value=245, value=default_thresh, step=5)

    morph_res = bk.apply_morphology_operation(
        source_rgb,
        operation=op_name,
        kernel_size=k_size,
        kernel_shape=k_shape,
        threshold=thresh_val,
    )

    st.info(f"**{op_name}** (`{morph_res['mode'].title()}` mode, kernel `{k_size}×{k_size}` {k_shape}): {MORPH_DESCRIPTIONS[op_name]}")

    mk1, mk2, mk3, mk4 = st.columns(4)
    mk1.metric("Operation Mode", morph_res["mode"].capitalize())
    mk2.metric("Active Pixels (Before)", f"{morph_res['foreground_before']:,}")
    mk3.metric("Active Pixels (After)", f"{morph_res['foreground_after']:,}", delta=f"{morph_res['delta_pixels']:+,}")
    extra_txt = (
        f"{morph_res['extra']['num_matches']} matches"
        if "num_matches" in morph_res["extra"]
        else str(morph_res["extra"].get("max_iter", f"{k_size}×{k_size}"))
    )
    mk4.metric("Kernel / Matches", extra_txt)

    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.image(source_rgb, caption=source_caption, width="stretch")
    with ic2:
        inp_lbl = "Binary Silhouette Input" if morph_res["mode"] == "binary" else "Grayscale Intensity Input"
        st.image(morph_res["input_display"], caption=inp_lbl, width="stretch")
    with ic3:
        st.image(morph_res["output"], caption=f"{op_name} Output (k={k_size})", width="stretch")


# =============================================================================
# SECTION 4: LIGHTING ANALYSIS (LIVE PHONG ILLUMINATION)
# =============================================================================

elif active_section == NAV_SECTIONS[3]:
    mp = require_mesh()
    render_hero(
        "4. Lighting Analysis — Interactive Phong Illumination",
        "Pure NumPy + OpenCV Painter's Algorithm Phong software renderer with real-time Ambient (ka), Diffuse (kd), Specular (ks), Shininess, and Light Direction controls.",
    )

    l_left, l_right = st.columns([1.05, 1.95])
    with l_left:
        vp_light = st.selectbox("Camera Viewpoint", list(bk.CANONICAL_VIEWPOINT_NAMES), index=0)
        preset = st.selectbox(
            "Lighting Preset",
            ["Custom Sliders", "Studio Key (Balanced)", "High-Gloss Metallic", "Matte Clay", "Dramatic Rim"],
            index=0,
        )
        preset_vals = {
            "Custom Sliders": (0.25, 0.75, 0.45, 28, 0.7, -0.8, 0.8),
            "Studio Key (Balanced)": (0.25, 0.70, 0.35, 25, 0.6, -1.0, 0.7),
            "High-Gloss Metallic": (0.15, 0.55, 1.15, 90, 0.9, -0.7, 0.9),
            "Matte Clay": (0.35, 0.85, 0.05, 8, 0.5, -0.9, 0.9),
            "Dramatic Rim": (0.08, 0.65, 0.95, 48, -1.2, 0.4, 0.9),
        }[preset]

        ka = st.slider("Ambient (ka)", 0.0, 1.0, float(preset_vals[0]), 0.02)
        kd = st.slider("Diffuse (kd)", 0.0, 1.5, float(preset_vals[1]), 0.05)
        ks = st.slider("Specular (ks)", 0.0, 1.5, float(preset_vals[2]), 0.05)
        shininess = st.slider("Shininess Exponent (α)", 1, 128, int(preset_vals[3]), 1)

        st.markdown("**Light Direction Vector (Lx, Ly, Lz)**")
        lx = st.slider("Light X", -1.5, 1.5, float(preset_vals[4]), 0.1)
        ly = st.slider("Light Y", -1.5, 1.5, float(preset_vals[5]), 0.1)
        lz = st.slider("Light Z", -1.5, 1.5, float(preset_vals[6]), 0.1)

    phong_res = bk.render_mesh_view_phong_np(
        mp["norm_vertices"],
        faces=mp["norm_faces"],
        viewpoint=vp_light,
        image_size=360,
        ka=ka,
        kd=kd,
        ks=ks,
        shininess=shininess,
        light_dir=(lx, ly, lz),
        normalize=False,
        return_components=True,
    )

    with l_right:
        st.image(
            phong_res["rgb"],
            caption=f"Live Phong Render ({vp_light}) — ka={ka:.2f}, kd={kd:.2f}, ks={ks:.2f}, α={shininess} | {phong_res['render_ms']:.1f} ms",
            width="stretch",
        )
        st.markdown("#### Analytical Component Decomposition")
        dc1, dc2, dc3 = st.columns(3)
        with dc1:
            st.image(phong_res["ambient_rgb"], caption=f"Ambient Only (ka={ka:.2f})", width="stretch")
        with dc2:
            st.image(phong_res["diffuse_rgb"], caption=f"Diffuse Lambertian (kd={kd:.2f})", width="stretch")
        with dc3:
            st.image(phong_res["specular_rgb"], caption=f"Blinn-Phong Specular (ks={ks:.2f}, α={shininess})", width="stretch")


# =============================================================================
# SECTION 5: FEATURE EXTRACTION (SIFT + 2-VIEWPOINT MATCHING)
# =============================================================================

elif active_section == NAV_SECTIONS[4]:
    render_hero(
        "5. Feature Extraction — SIFT Keypoints & Cross-Viewpoint Matching",
        "Scale-Invariant Feature Transform (SIFT / ORB fallback) keypoint detection and Lowe's ratio-test correspondence matching on 3D viewpoints or custom 2D images.",
    )

    img_source_feat = st.radio(
        "2D Input Source",
        options=["Active 3D Mesh Render", "Upload Custom 2D Image (.png/.jpg/.jpeg)"],
        index=0,
        horizontal=True,
        key="feat_input_source",
    )

    if img_source_feat == "Active 3D Mesh Render":
        mp = require_mesh()
        fc1, fc2, fc3, fc4, fc5 = st.columns([1.1, 1.1, 1.1, 1.1, 1.0])
        with fc1:
            view_a = st.selectbox("Viewpoint A", list(bk.CANONICAL_VIEWPOINT_NAMES), index=0)
        with fc2:
            view_b = st.selectbox("Viewpoint B", list(bk.CANONICAL_VIEWPOINT_NAMES), index=3)
        with fc3:
            contrast_t = st.slider("SIFT Contrast Thresh", 0.01, 0.10, 0.025, 0.005)
        with fc4:
            ratio_t = st.slider("Lowe's Ratio Thresh", 0.50, 0.95, 0.78, 0.02)
        with fc5:
            max_draw = st.slider("Max Drawn Matches", 10, 80, 35, 5)

        img_a = bk.render_mesh_view_phong_np(mp["norm_vertices"], faces=mp["norm_faces"], viewpoint=view_a, image_size=320, normalize=False)["rgb"]
        img_b = bk.render_mesh_view_phong_np(mp["norm_vertices"], faces=mp["norm_faces"], viewpoint=view_b, image_size=320, normalize=False)["rgb"]
        label_a, label_b = view_a, view_b
        run_pair_match = True
    else:
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            up_feat_a = st.file_uploader(
                "Upload Primary 2D Image — Image A (.png/.jpg/.jpeg)",
                type=["png", "jpg", "jpeg"],
                key="feat_custom_2d_a",
            )
        with up_col2:
            up_feat_b = st.file_uploader(
                "Optional Second Image — Image B (for Cross-Image Matching)",
                type=["png", "jpg", "jpeg"],
                key="feat_custom_2d_b",
            )

        fc3, fc4, fc5 = st.columns([1.2, 1.2, 1.0])
        with fc3:
            contrast_t = st.slider("SIFT Contrast Thresh", 0.01, 0.10, 0.03, 0.005)
        with fc4:
            ratio_t = st.slider("Lowe's Ratio Thresh", 0.50, 0.95, 0.75, 0.02)
        with fc5:
            max_draw = st.slider("Max Drawn Matches", 10, 80, 35, 5)

        if up_feat_a is None:
            st.info("Upload at least one `.png`, `.jpg`, or `.jpeg` image above to extract SIFT/ORB keypoints (and optionally upload Image B for cross-image matching).")
            st.stop()

        try:
            img_a = decode_uploaded_2d_image(up_feat_a)
            label_a = up_feat_a.name
        except Exception as exc:
            st.error(f"Failed to decode Image A: {exc}")
            st.stop()

        if up_feat_b is not None:
            try:
                img_b = decode_uploaded_2d_image(up_feat_b)
                label_b = up_feat_b.name
                run_pair_match = True
            except Exception as exc:
                st.error(f"Failed to decode Image B: {exc}")
                st.stop()
        else:
            img_b = None
            label_b = ""
            run_pair_match = False

    if run_pair_match and img_b is not None:
        match_res = bk.extract_and_match_viewpoints(
            img_a,
            img_b,
            view1_name=label_a,
            view2_name=label_b,
            contrast_threshold=contrast_t,
            ratio_thresh=ratio_t,
            max_draw=max_draw,
        )

        fk1, fk2, fk3, fk4, fk5 = st.columns(5)
        fk1.metric("Detector", match_res["algorithm"])
        fk2.metric(f"{label_a} KPs", f"{match_res['num_kp1']}")
        fk3.metric(f"{label_b} KPs", f"{match_res['num_kp2']}")
        fk4.metric("Good Matches", f"{match_res['num_good_matches']}")
        fk5.metric("Match Ratio", f"{match_res['match_ratio'] * 100:.1f}%", delta=f"Avg dist {match_res['mean_match_distance']:.1f}")

        st.markdown("#### Cross-Viewpoint / Cross-Image Correspondence Matching")
        st.image(
            match_res["matches_rgb"],
            caption=f"{match_res['algorithm']} Matches ({label_a} ↔ {label_b}) — Showing top {min(max_draw, match_res['num_good_matches'])} of {match_res['num_good_matches']} Lowe-filtered matches",
            width="stretch",
        )

        st.markdown("#### Rich Keypoints (Scale & Orientation)")
        kv1, kv2 = st.columns(2)
        with kv1:
            st.image(match_res["vis1_rgb"], caption=f"{label_a}: {match_res['num_kp1']} keypoints ({match_res['descriptor_dim']}-D descriptors)", width="stretch")
        with kv2:
            st.image(match_res["vis2_rgb"], caption=f"{label_b}: {match_res['num_kp2']} keypoints ({match_res['descriptor_dim']}-D descriptors)", width="stretch")
    else:
        # Single custom 2D image mode: run SIFT (with safe ORB fallback)
        try:
            single_res = bk.detect_sift_features(img_a, contrast_threshold=contrast_t)
            algo_name = single_res["algorithm"]
            n_kp = single_res["num_keypoints"]
            desc_shape = single_res["descriptor_shape"]
            mean_resp = single_res["mean_response"]
            mean_sz = single_res["mean_size"]
            annotated_rgb = single_res["annotated_image"]
        except Exception:
            gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
            orb = cv2.ORB_create(nfeatures=500)
            kps, des = orb.detectAndCompute(gray_a, None)
            algo_name = "ORB (Fallback)"
            n_kp = len(kps)
            desc_shape = tuple(des.shape) if des is not None else (0, 32)
            mean_resp = float(np.mean([k.response for k in kps])) if kps else 0.0
            mean_sz = float(np.mean([k.size for k in kps])) if kps else 0.0
            annotated_rgb = cv2.cvtColor(
                cv2.drawKeypoints(gray_a, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS),
                cv2.COLOR_BGR2RGB,
            )

        fk1, fk2, fk3, fk4 = st.columns(4)
        fk1.metric("Detector", algo_name)
        fk2.metric("Detected Keypoints", f"{n_kp:,}")
        fk3.metric("Descriptor Matrix", f"{desc_shape[0]} × {desc_shape[1]}")
        fk4.metric("Mean Keypoint Size", f"{mean_sz:.2f} px", delta=f"Response {mean_resp:.4f}")

        kv1, kv2 = st.columns(2)
        with kv1:
            st.image(img_a, caption=f"Uploaded Original ({label_a} · {img_a.shape[1]}×{img_a.shape[0]})", width="stretch")
        with kv2:
            st.image(annotated_rgb, caption=f"{algo_name} Rich Keypoints ({n_kp:,} detected)", width="stretch")
        st.caption("Tip: Upload an optional **Image B** above to run live cross-image SIFT correspondence matching.")


# =============================================================================
# SECTION 6: OBJECT RECOGNITION (4-MODEL MULTI-VIEW DEEP LEARNING)
# =============================================================================

elif active_section == NAV_SECTIONS[5]:
    mp = require_mesh()
    render_hero(
        "6. Object Recognition — Multi-View Deep Learning Inference",
        "Live 6-view Phong rendering + dual-level (View-Level & Object-Level Soft Voting) inference across all 4 trained ModelNet10 architectures.",
    )

    model_keys = list(bk.MODEL_SPECS.keys())  # MobileNetV3_Small is index 0 (default best)
    selected_model = st.selectbox(
        "Select Trained Model Architecture",
        options=model_keys,
        index=0,
        format_func=lambda k: bk.MODEL_SPECS[k]["display_name"],
    )

    model_bundle = cached_load_model(selected_model)
    if not model_bundle["loaded"]:
        st.error(model_bundle["status"])
        st.stop()

    o3d_mesh = _build_o3d_mesh(mp["raw_vertices"], mp["raw_faces"])
    pred = bk.predict_3d_object_multimodel(o3d_mesh, model_bundle, device="cpu", image_size=224)
    obj_p = pred["object_prediction"]
    timing = pred["timing"]

    # Winning Object-Level Banner
    st.markdown(
        f"""
        <div class="winner-box">
            <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:0.08em; color:#6ee7b7;">
                Object-Level Multi-View Soft Voting Prediction · {selected_model}
            </div>
            <div style="font-size:2.0rem; font-weight:800; color:#f8fafc; margin-top:0.15rem;">
                {obj_p['predicted_label'].upper()}
                <span style="font-size:1.15rem; font-weight:600; color:#38bdf8; margin-left:0.6rem;">
                    {obj_p['confidence'] * 100:.2f}% confidence
                </span>
            </div>
            <div style="font-size:0.88rem; color:#cbd5e1; margin-top:0.2rem;">
                Consensus: <b>{obj_p['consensus']}</b> · Model Size: <b>{model_bundle['checkpoint_mb']:.2f} MB</b>
                ({model_bundle['total_params'] / 1e6:.2f}M params) · Inference: <b>{timing['inference_total_ms']:.1f} ms</b>
                ({timing['inference_per_view_ms']:.1f} ms/view) · 6-View Render: <b>{timing['render_6views_ms']:.1f} ms</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 6-View Grid with Individual View-Level Predictions
    st.markdown("#### 6 Canonical Views — View-Level Predictions")
    cols6 = st.columns(6)
    for col, row in zip(cols6, pred["view_level_predictions"]):
        vp = row["viewpoint"]
        mark = "✅" if row["agrees_with_object"] else "⚠️"
        with col:
            st.image(pred["rendered_views"][vp]["rgb"], width="stretch")
            st.markdown(
                f"**{vp}** {mark}<br>`{row['predicted_label']}` ({row['confidence'] * 100:.1f}%)",
                unsafe_allow_html=True,
            )

    st.divider()
    rc1, rc2 = st.columns([1.25, 1.0])
    with rc1:
        probs_dict = obj_p["all_probabilities"]
        probs_df = pd.DataFrame(
            {"Category": list(probs_dict.keys()), "Probability (%)": [v * 100.0 for v in probs_dict.values()]}
        ).sort_values("Probability (%)", ascending=True)
        bar_colors = [
            "#34D399" if cat == obj_p["predicted_label"] else "#38BDF8"
            for cat in probs_df["Category"]
        ]
        fig_prob = go.Figure(
            go.Bar(
                x=probs_df["Probability (%)"],
                y=probs_df["Category"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.1f}%" for v in probs_df["Probability (%)"]],
                textposition="outside",
            )
        )
        fig_prob.update_layout(
            title="Object-Level Soft-Voting Class Probabilities (%)",
            xaxis=dict(range=[0, 108], title="Probability (%)"),
            yaxis_title="",
            height=380,
            **PLOTLY_DARK_LAYOUT,
        )
        st.plotly_chart(fig_prob, width="stretch")

    with rc2:
        st.markdown("#### View-Level vs. Object-Level Breakdown")
        vl_df = pd.DataFrame(pred["view_level_predictions"]).rename(
            columns={
                "viewpoint": "Viewpoint",
                "predicted_label": "View Pred",
                "confidence": "Confidence",
                "runner_up": "Runner-Up",
                "agrees_with_object": "Agrees",
            }
        )[["Viewpoint", "View Pred", "Confidence", "Runner-Up", "Agrees"]]
        vl_df["Confidence"] = vl_df["Confidence"].map(lambda x: f"{x * 100:.1f}%")
        st.dataframe(vl_df, width="stretch", hide_index=True)


# =============================================================================
# SECTION 7: VIEWPOINT INTELLIGENCE (MARKOV MODEL)
# =============================================================================

elif active_section == NAV_SECTIONS[6]:
    mp = require_mesh()
    render_hero(
        "7. Viewpoint Intelligence — Markov Camera-Orbit Analysis",
        "First-order Markov chain modeling canonical 3D inspection trajectories, transition probabilities, next-viewpoint prediction, and sequence simulation.",
    )

    with st.expander("Markov Chain Configuration & State Definitions", expanded=False):
        mc1, mc2, mc3, mc4 = st.columns(4)
        n_seq = mc1.slider("Synthetic Trajectories", 10, 60, 25, 5)
        seq_len = mc2.slider("Steps / Trajectory", 15, 60, 30, 5)
        smooth = mc3.slider("Laplace Smoothing", 0.0, 1.0, 0.05, 0.05)
        m_seed = mc4.number_input("Random Seed", min_value=1, max_value=9999, value=42)
        state_df = pd.DataFrame(
            [{"State": k, "Inspection Role": v} for k, v in bk.VIEWPOINT_STATE_DESCRIPTIONS.items()]
        )
        st.dataframe(state_df, width="stretch", hide_index=True)

    markov = cached_markov_model(int(n_seq), int(seq_len), int(m_seed), float(smooth))
    hm_df: pd.DataFrame = markov["heatmap_df"]
    P = markov["transition_matrix"]
    states = markov["states"]

    left_m, right_m = st.columns([1.25, 1.0])
    with left_m:
        fig_hm = go.Figure(
            go.Heatmap(
                z=hm_df.values * 100.0,
                x=list(hm_df.columns),
                y=list(hm_df.index),
                colorscale="Blues",
                text=np.round(hm_df.values * 100.0, 1),
                texttemplate="%{text}%",
                colorbar=dict(title="P (%)"),
            )
        )
        fig_hm.update_layout(
            title=f"Viewpoint Transition Probability Matrix ({markov['total_transitions']:,} transitions)",
            xaxis_title="Next Viewpoint (t+1)",
            yaxis_title="Current Viewpoint (t)",
            yaxis=dict(autorange="reversed"),
            height=430,
            **PLOTLY_DARK_LAYOUT,
        )
        st.plotly_chart(fig_hm, width="stretch")

    with right_m:
        st.markdown("#### Interactive Next-Viewpoint Predictor")
        curr_vp = st.selectbox("Current Camera State", states, index=0)
        nxt = bk.predict_next_viewpoint(curr_vp, P, states=states)

        st.markdown(
            f"""
            <div class="winner-box">
                <div style="font-size:0.78rem; color:#6ee7b7; text-transform:uppercase;">Recommended Next Viewpoint</div>
                <div style="font-size:1.55rem; font-weight:800; color:#f8fafc;">
                    {curr_vp} → {nxt['most_probable_next']}
                    <span style="color:#38bdf8; font-size:1.05rem;">({nxt['top_probability'] * 100:.1f}%)</span>
                </div>
                <div style="font-size:0.86rem; color:#cbd5e1; margin-top:0.25rem;">{nxt['explanation']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dist_df = pd.DataFrame(nxt["distribution"])
        dist_df["Probability (%)"] = dist_df["probability"] * 100.0
        fig_nxt = go.Figure(
            go.Bar(
                x=dist_df["viewpoint"],
                y=dist_df["Probability (%)"],
                marker_color=["#34D399" if i == 0 else "#38BDF8" for i in range(len(dist_df))],
                text=[f"{v:.1f}%" for v in dist_df["Probability (%)"]],
                textposition="outside",
            )
        )
        fig_nxt.update_layout(
            title=f"Transition Distribution from '{curr_vp}'",
            yaxis=dict(range=[0, max(float(dist_df["Probability (%)"].max()) + 15, 45)], title="Probability (%)"),
            height=265,
            **PLOTLY_DARK_LAYOUT,
        )
        st.plotly_chart(fig_nxt, width="stretch")

    st.divider()
    st.markdown("### Multi-Step Camera Orbit Simulator")
    sc1, sc2, sc3 = st.columns(3)
    start_s = sc1.selectbox("Start Viewpoint", states, index=0, key="sim_start")
    sim_steps = sc2.slider("Simulation Steps", 2, 10, 5)
    sim_seed = sc3.number_input("Simulation Seed", min_value=1, max_value=9999, value=101, key="sim_seed")

    sim = bk.forecast_viewpoint_sequence(start_s, int(sim_steps), P, states=states, seed=int(sim_seed))
    st.success(
        f"**Simulated Path:** `{' → '.join(sim['sequence'])}`  |  "
        f"**Exact Path Probability:** `{sim['sequence_probability']:.5f}` (log P = `{sim['log_probability']:.2f}`)"
    )

    six_views = cached_render_six_views(mp["mesh_id"], mp["norm_vertices"], mp["norm_faces"], image_size=224)
    vis_seq = sim["sequence"][:6]
    scols = st.columns(len(vis_seq))
    for i, (col, vp_step) in enumerate(zip(scols, vis_seq)):
        with col:
            st.image(six_views[vp_step]["rgb"], caption=f"t={i}: {vp_step}", width="stretch")

    st.caption(markov["disclaimer"])


# =============================================================================
# SECTION 8: ANALYSIS DASHBOARD (LIVE KAGGLE BENCHMARK RESULTS & PLOTS)
# =============================================================================

elif active_section == NAV_SECTIONS[7]:
    render_hero(
        "8. Analysis Dashboard — 4-Architecture ModelNet10 Benchmark",
        "Live evaluation results loaded directly from `outputs/metrics/` covering View-Level & 6-View Object-Level performance, efficiency trade-offs, per-class metrics, and publication plots.",
    )

    dash = cached_load_dashboard_metrics("outputs/metrics")
    if not dash["available"]:
        st.error("Benchmark metrics not found in `outputs/metrics/model_comparison.csv`.")
        st.stop()

    best_info = dash.get("best_info", {})
    if best_info:
        tm = best_info.get("test_metrics", {})
        st.markdown(
            f"""
            <div class="winner-box">
                <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:0.08em; color:#6ee7b7;">
                    Auto-Selected Champion Model ({best_info.get('selection_metric', 'Object-Level Macro F1')})
                </div>
                <div style="font-size:1.75rem; font-weight:800; color:#f8fafc; margin-top:0.1rem;">
                    🏆 {best_info.get('best_model_name', 'MobileNetV3_Small')}
                </div>
                <div style="font-size:0.9rem; color:#cbd5e1; margin-top:0.2rem;">
                    Object Accuracy: <b>{tm.get('object_accuracy', 0) * 100:.2f}%</b> ·
                    Macro F1: <b>{tm.get('macro_f1', 0) * 100:.2f}%</b> ·
                    View Accuracy: <b>{tm.get('view_accuracy', 0) * 100:.2f}%</b> ·
                    Params: <b>{tm.get('params_m', 0):.2f}M</b> ·
                    Size: <b>{tm.get('checkpoint_mb', 0):.2f} MB</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 4-Model Benchmark Table (`outputs/metrics/model_comparison.csv`)")
    comp_df: pd.DataFrame = dash["comparison_df"].copy()
    display_df = comp_df.copy()
    for pct_col in ["View_Accuracy", "Object_Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "Weighted_F1", "Best_Val_Macro_F1"]:
        if pct_col in display_df.columns:
            display_df[pct_col] = display_df[pct_col].map(lambda x: f"{x * 100:.2f}%")
    st.dataframe(display_df, width="stretch", hide_index=True)

    # Interactive Per-Class Metrics Section
    if "per_class_df" in dash:
        st.markdown("### Per-Class Test Performance (Winner Model)")
        pc_df: pd.DataFrame = dash["per_class_df"].copy()
        pc1, pc2 = st.columns([1.3, 1.0])
        with pc1:
            pc_sorted = pc_df.sort_values("F1_Score", ascending=True)
            fig_pc = go.Figure()
            fig_pc.add_trace(go.Bar(name="Precision (%)", y=pc_sorted["Category"], x=pc_sorted["Precision"] * 100, orientation="h", marker_color="#38BDF8"))
            fig_pc.add_trace(go.Bar(name="Recall (%)", y=pc_sorted["Category"], x=pc_sorted["Recall"] * 100, orientation="h", marker_color="#34D399"))
            fig_pc.add_trace(go.Bar(name="F1 Score (%)", y=pc_sorted["Category"], x=pc_sorted["F1_Score"] * 100, orientation="h", marker_color="#FBBF24"))
            fig_pc.update_layout(
                barmode="group",
                xaxis=dict(range=[0, 108], title="Score (%)"),
                height=390,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                **PLOTLY_DARK_LAYOUT,
            )
            st.plotly_chart(fig_pc, width="stretch")
        with pc2:
            pc_show = pc_df.copy()
            for col in ["Precision", "Recall", "F1_Score"]:
                pc_show[col] = pc_show[col].map(lambda x: f"{x * 100:.2f}%")
            st.dataframe(pc_show, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### Publication-Ready Visual Artifacts (`outputs/metrics/`)")
    plots_map: dict[str, str] = dash.get("plots", {})
    if plots_map:
        tabs = st.tabs(list(plots_map.keys()))
        for tab, (p_title, p_path) in zip(tabs, plots_map.items()):
            with tab:
                st.image(Image.open(p_path), caption=f"{p_title} — `{p_path}`", width="stretch")
    else:
        st.warning("No plot PNG files found in `outputs/metrics/`.")
