# 3D INSIGHT

An interactive **3D Computer Vision & Deep Learning** platform built with **Streamlit** for analyzing, visualizing, and classifying 3D meshes (`.off` format, ModelNet10).

## Features

- **3D Mesh Inspection & Preprocessing:** Load `.off` 3D meshes, inspect vertex/face topology, compute bounding boxes, perform uniform point-cloud sampling, and apply voxel grid downsampling.
- **Interactive Phong Lighting & Rendering:** Render 3D models from customizable viewpoints with real-time control over Ambient, Diffuse, and Specular lighting parameters.
- **Image Processing Studio (Morphology):** Apply and visually compare 7 classical morphological operations (Erosion, Dilation, Opening, Closing, Morphological Gradient, Top-Hat, and Black-Hat) on rendered 3D views.
- **Feature Extraction & Matching:** Detect and visualize local invariant keypoints and descriptors using **SIFT** across different mesh viewpoints.
- **Markov Chain Viewpoint Intelligence:** Model viewpoint transitions and analyze optimal camera trajectories for 3D object understanding.
- **Multi-View Deep Learning Recognition:** Classify 3D objects across ModelNet10 categories using customized PyTorch models (including ResNet18) with confidence scores and evaluation metrics.

## Tech Stack

- **Frontend / Web App:** Streamlit, Plotly
- **Deep Learning:** PyTorch (`torch==2.5.1+cpu`), Torchvision
- **Computer Vision & Image Processing:** OpenCV (`opencv-python-headless`), scikit-image, Pillow
- **Data & Scientific Computing:** NumPy (`numpy==1.26.4`), PyArrow (`pyarrow==19.0.1`), Pandas, SciPy

## Project Structure

```text
3d-insight/
├── app.py                  # Main Streamlit application
├── backend.py              # 3D mesh processing, CV pipelines, and model inference
├── checkpoints/            # Trained PyTorch model weights
├── outputs/
│   └── metrics/            # Evaluation metrics and experiment logs
├── requirements.txt        # Pinned dependencies for cloud and local execution
└── README.md               # Project documentation
