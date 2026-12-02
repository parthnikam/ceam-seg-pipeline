# CamGauss: stereo and temporal Gaussian reconstruction plan

## Goal

Build a viewable 3D Gaussian Splatting reconstruction from the extracted ZED left/right images, using DrivingForward as the methodological reference. Use the Livox point clouds, camera calibration, IMU, and odometry to improve metric scale, camera poses, and depth where they are reliable.

## Feasibility

**Yes, it is theoretically possible to make a Gaussian splat from the two image streams alone**, provided the images cover the scene from enough viewpoints and camera intrinsics/poses can be recovered. A calibrated, synchronized stereo pair adds metric depth from disparity; a moving sequence adds coverage and multi-view constraints. With only two views of a static scene, the representation is possible but will have weak coverage, occlusions, and uncertain unseen surfaces. Moving objects can produce ghosts unless they are masked or modeled separately.

The current extraction needs synchronization work before relying on stereo depth. `images/left` and `images/right` each have 1,530 images; nearest timestamp differences have a 100 ms median and 450 ms 90th percentile, and only 464 left images have a right image within 50 ms. Pair by embedded filename time and establish a justified tolerance; do not assume list indices correspond. If pairs are too far apart, treat the streams as separate temporal views and use camera motion / LiDAR depth instead of stereo disparity for those frames.

DrivingForward is a useful algorithmic reference, but its public implementation is NuScenes-specific: the checked-in loader expects NuScenes metadata, the config names six NuScenes cameras, and its camera relation lookup uses NuScenes camera IDs. Its paper describes flexible multi-frame surround-view inputs and independent per-image Gaussian prediction, but that does not make this checkout a drop-in two-camera ZED pipeline. A ZED dataset adapter and camera/model changes are required; pretrained NuScenes weights should be treated as an initialization/baseline, not assumed compatible. The paper's scale-aware localization is central to consistent geometry; its ablation reports a large quality drop when that component is replaced with monocular depth.

## Data in this workspace

- Images: `public/gocart_extract/allnew/images/left/` and `images/right/` (rectified color images; 1,530 each).
- Calibration: per-camera `camera_info/data.csv`; static transforms in `tf_static/data.csv`. Confirm the image optical-frame convention and the left-right baseline transform before projecting points or rectifying again.
- Motion: `/odom` has 2,733 poses but ends around 07:24:27; point clouds continue to 07:31:00. `/livox/imu` spans the point-cloud interval, but IMU alone does not give a dependable global translation over the missing odometry segment.
- LiDAR: 16,779 timestamped Livox PCD scans. `seg2pointcloud/merge_livox_scans.py` currently supports an odometry-covered partial map only. Its generated map may need regeneration; output is ignored/untracked. Do not register the post-odometry tail as if it had a known global pose.
- Existing image SfM work: `seg2pointcloud/sfm.py` reads these camera folders and uses odometry priors when requested; reuse its timestamp parsing, calibration and pose utilities where appropriate.

## Recommended approach

Start with **offline scene-optimized 3DGS using COLMAP/SfM camera poses**, then use LiDAR as metric depth / geometry support. This is the shortest path to a first inspectable splat and tests whether image coverage is sufficient. In parallel, build a small DrivingForward-style feed-forward adapter only if fast per-frame reconstruction is a real requirement. Do not begin by retraining the full DrivingForward model.

## Work plan

### 1. Establish the usable sequence

- Inventory image timestamp ranges, image dimensions, duplicates, and gaps for both cameras.
- Generate nearest-time pairs and report pair error distribution at candidate limits (e.g. 20, 50, 100 ms); retain timestamps in every manifest row.
- Inspect representative pairs for exposure consistency, rectification, motion, and scene overlap.
- Audit camera intrinsics and static TF. Derive the optical camera transforms and baseline; verify signs/conventions by projecting a few LiDAR points onto images.
- Plot odometry and IMU coverage on the same epoch timeline. Mark where odometry ends and avoid silently extrapolating its trajectory.

### 2. Make a trustworthy pose/depth scaffold

- Run incremental SfM on a selected, temporally spread subset of left/right images. Supply known intrinsics and fixed stereo extrinsics only for validated synchronized pairs; otherwise let each camera stream contribute independent frames with its correct camera pose.
- Use odometry as a pose prior / trajectory initialization where timestamps overlap; compare against visual pose estimates and inspect loop or drift errors.
- Decode Livox per-point timestamps and transform scans into camera coordinates only where the transform chain and pose are valid. Project sparse LiDAR depth into corresponding images for metric scale checks and optional depth supervision.
- Keep a frame manifest that records image path, camera, timestamp, paired frame (if any), pose source/confidence, and depth source.

### 3. Produce a first Gaussian scene

- Optimize a standard 3DGS scene from selected images and SfM poses; first use a static, textured region and mask moving cart/people if present.
- Evaluate held-out images and novel views, check scale against the registered point cloud, and inspect where LiDAR and Gaussian geometry disagree.
- Save the trained Gaussian scene plus camera trajectory and a short render/video for review.

### 4. Adapt the DrivingForward method (optional follow-up)

- Implement a ZED dataset class that emits the tensors expected by `DrivingForward/dataset/base_dataset.py` and the model: RGB, intrinsics, camera-to-camera/ego transforms, frame contexts, optional masks and depth.
- Replace NuScenes camera indexing/relative-camera topology with a left-right stereo relation and handle non-synchronous pairs explicitly.
- Add inference that exports Gaussians/renderings for this dataset without requiring NuScenes validation tokens or ground-truth reconstruction metrics.
- Compare SF and MF behavior. Start from pretrained depth/Gaussian components only after checking tensor shapes and camera assumptions; fine-tune or retrain on this two-camera capture if the scene and sensor domain differ materially.

## Acceptance checks

- Matched pair timing and camera calibration are documented and visualized.
- Reprojected LiDAR points align with image edges/road surfaces on several frames.
- The estimated camera path is continuous and is not claimed beyond measured odometry support unless another validated trajectory is supplied.
- A Gaussian render reproduces held-out input views and gives plausible nearby novel views; static and moving content limitations are documented.
- LiDAR/image coordinates, units, and output scene frame are recorded with the artifact.

## First milestone

Create a timestamp-pairing/calibration audit and preview a short, synchronized segment before training or processing the full recording. Choose that segment from the interval where images, LiDAR, and odometry overlap. If no segment has enough tightly synchronized pairs, pivot the first milestone to temporal SfM plus LiDAR projection rather than stereo matching.

## References

- [DrivingForward paper (arXiv:2409.12753)](https://arxiv.org/abs/2409.12753)
- [Official DrivingForward repository](https://github.com/fangzhou2000/DrivingForward)
- Local reference implementation: `DrivingForward/README.md`, `DrivingForward/configs/nuscenes/main.yaml`, `DrivingForward/dataset/nuscenes_dataset.py`, and `DrivingForward/utils/misc.py`.
