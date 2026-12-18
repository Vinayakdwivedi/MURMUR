import argparse
from pathlib import Path

import numpy as np
from memory.rellis_loader import load_rellis
""" 
Run this
/home/vinayak/miniconda3/envs/rover-map/bin/python /home/vinayak/furnace/temporal-memory/test-pose.py
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="00000")
    args = parser.parse_args()

    data_root = Path(__file__).resolve().parent / "memory" / "rellis-data"
    seq_dir = data_root / "rellis" / "Rellis-3D" / args.sequence
    poses_path = (
        data_root
        / "Rellis_3D_lidar_poses_20210614"
        / "Rellis-3D"
        / args.sequence
        / "poses.txt"
    )
    _, poses = load_rellis(seq_dir, poses_path)
    P = np.array([p[1][:2] for p in poses])
    yaw = np.array([p[2] for p in poses]) + np.pi
    t = np.array([p[0] for p in poses])

    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    print("frames", len(poses), "| path length", step.sum().round(1), "m | max step", step.max().round(2))
    print("t range", t[0], t[-1], "| median dt", np.median(np.diff(t)))

    # does yaw point along the direction of travel? (should be near 0 where the rover moves)
    mv = step > 0.05
    heading = np.arctan2(*np.diff(P, axis=0)[mv].T[::-1])
    err = np.angle(np.exp(1j * (yaw[1:][mv] - heading)))
    print("yaw error vs travel direction: median", np.degrees(np.median(np.abs(err))).round(1), "deg")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.plot(P[:, 0], P[:, 1])
    plt.axis("equal")
    plt.savefig("full_path.png")
    plt.close()
    print("saved full_path.png")
    # circular mean and spread of the yaw-vs-travel error
    c = np.exp(1j * err)
    mean_off = np.degrees(np.angle(c.mean()))
    R = np.abs(c.mean())                       # 1.0 = perfectly constant offset
    print(f"mean offset {mean_off:.1f} deg | consistency R={R:.3f} | "
        f"std ~{np.degrees(np.sqrt(-2*np.log(R))):.1f} deg")


if __name__ == "__main__":
    main()