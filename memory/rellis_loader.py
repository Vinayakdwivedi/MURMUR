"""RELLIS-3D sequence -> (files, poses) in the format step1 expects.
Expected layout (one sequence, e.g. 00000):
  <root>/00000/pylon_camera_node/frame000000-1581624652_750.png ...
  <root>/00000/poses.txt          # KITTI style, one row of 12 numbers (3x4 [R|t]) per row, LiDAR frame
"""
import glob, os, re
import numpy as np

def load_rellis(seq_dir, poses_path=None, cam_hz=2.0):
    files = sorted(glob.glob(os.path.join(seq_dir, "pylon_camera_node", "*.png")) +
                   glob.glob(os.path.join(seq_dir, "pylon_camera_node", "*.jpg")))
    assert files, f"no png/jpg in {seq_dir}/pylon_camera_node"
    T = np.loadtxt(poses_path or os.path.join(seq_dir, "poses.txt")).reshape(-1, 3, 4)
    n_img, n_pose = len(files), len(T)
    print(f"RELLIS: {n_img} images, {n_pose} poses")

    # Poses come from LiDAR scans; if counts differ, map each image to the nearest pose by relative position
    # in the sequence (approximation - replace with timestamp matching if you have lidar timestamps).
    if n_img != n_pose:
        print("WARNING: counts differ, using proportional index matching")
        pidx = np.round(np.linspace(0, n_pose - 1, n_img)).astype(int)
    else:
        pidx = np.arange(n_img)

    # time: parse unix time from filename (frame000000-1581624652_750.jpg), else index / cam_hz
    ts = []
    for i, f in enumerate(files):
        m = re.search(r"-(\d+)_(\d+)\.(?:png|jpg)$", os.path.basename(f))
        ts.append(float(f"{m.group(1)}.{m.group(2)}") if m else i / cam_hz)
    ts = np.array(ts); ts -= ts[0]

    poses = []
    for i, pi in enumerate(pidx):
        R, t = T[pi][:, :3], T[pi][:, 3]
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))            # LiDAR x-axis = forward
        yaw = float(np.angle(np.exp(1j * (yaw + np.pi))))    # flip 180°, wrapped to (-π, π]
        poses.append((float(ts[i]), [float(t[0]), float(t[1]), float(t[2])], yaw))
    return files, poses