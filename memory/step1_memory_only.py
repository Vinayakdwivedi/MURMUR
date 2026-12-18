"""
Step 1: gated memory write + one on-demand recall (no learning).
Usage:
  /home/vinayak/miniconda3/envs/rover-map/bin/python -m memory.step1_memory_only   --dataset rellis
        --seq memory/rellis-data/rellis/Rellis-3D/00000   
        --poses memory/rellis-data/Rellis_3D_lidar_poses_20210614/Rellis-3D/00000/poses.txt
        --encoder siglip   --query-frame 2000
"""
import argparse, csv, glob, os
from importlib_metadata import files
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from memory.encoder import FrameEncoder
from memory.memory import EpisodicMemory
from memory.rellis_loader import load_rellis

PROTOS = ["deep water", "mud", "cliff edge", "fire", "loose sand", "large rock"]
SAFE   = ["flat dry ground", "short grass", "dirt road", "gravel path"]
Batch_size = 512

def l2(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)

def load_seq(seq):
    files = sorted(glob.glob(os.path.join(seq, "frames", "*.png")))
    rows = list(csv.DictReader(open(os.path.join(seq, "poses.csv"))))
    assert len(files) == len(rows), f"{len(files)} frames vs {len(rows)} poses"
    return files, [(float(r["t"]), [float(r["x"]), float(r["y"]), float(r["z"])], float(r["yaw"])) for r in rows]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--poses", default=None)
    ap.add_argument("--dataset", default="isaac", choices=["isaac", "rellis"]); ap.add_argument("--encoder", default="siglip")
    ap.add_argument("--query-frame", type=int, default=100); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--lookahead", type=float, default=5.0)
    ap.add_argument("--tau-nov", type=float, default=0.12); ap.add_argument("--tau-haz", type=float, default=0.02)
    ap.add_argument("--min-dist", type=float, default=1.0)
    a = ap.parse_args()

    files, poses = load_rellis(a.seq, a.poses) if a.dataset == "rellis" else load_seq(a.seq)
    enc = FrameEncoder(a.encoder)
    D = enc.encode_images([Image.open(files[0])]).shape[1]
    encoded_count = 1  # Dimension probe.

    P_haz = P_safe = None
    if a.encoder == "siglip":                      # hazard bypass needs a text tower
        P_haz, P_safe = l2(enc.encode_text(PROTOS)), l2(enc.encode_text(SAFE))
    mem = EpisodicMemory(D, tau_nov=a.tau_nov, tau_haz=a.tau_haz, min_dist=a.min_dist,
                         P_haz=P_haz, P_safe=P_safe)

    # ---- WRITE: every frame goes through the gate; nothing is read back here ----
    q = a.query_frame
    idxs = list(range(0, q, a.stride))
    stored_ids = []
    for s in range(0, len(idxs), Batch_size):
        b = idxs[s:s + Batch_size]
        E = l2(enc.encode_images([Image.open(files[i]).convert("RGB") for i in b]))
        encoded_count += len(b)
        for e, i in zip(E, b):
            t, xyz, yaw = poses[i]
            if mem.add(e, xyz, yaw, t, frame_id=i):
                stored_ids.append(i)
        # Visualize every frame stored in episodic memory
        fig, axes = plt.subplots(
            len(stored_ids), 1,
            figsize=(8, 3 * len(stored_ids)),
            squeeze=False
        )

        for j, fid in enumerate(stored_ids):
            axes[j, 0].imshow(Image.open(files[fid]))
            axes[j, 0].set_title(
                f"Frame {fid} | Time: {mem.t[j]:.2f} | "
                f"Position: {mem.xyz[j]}"
            )
            axes[j, 0].axis("off")

        plt.tight_layout()
        plt.savefig("stored_memory_frames.png", dpi=150)
    print(f"stored {mem.stats['stored']} / {mem.stats['seen']} frames, dim {D}")
    
    # img = Image.open(files[frame_id])
    # img.show()
    # ---- READ: one on-demand recall, as the rover would do when it needs it ----
    t_q, xyz_q, yaw_q = poses[q]
    e_q = l2(enc.encode_images([Image.open(files[q]).convert("RGB")]))[0]
    encoded_count += 1
    hits = mem.recall(xyz=xyz_q, yaw=yaw_q, lookahead=a.lookahead, emb=e_q, k=a.k, before_t=t_q - 3.0)
    target = np.asarray(xyz_q[:2]) + a.lookahead * np.array([np.cos(yaw_q), np.sin(yaw_q)])
    print("recall:", [(h["frame_id"], f"{h['score']:.2f}") for h in hits], "target", target.round(1))

    # ---- plots ----
    n = max(len(hits), 1)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8), squeeze=False)
    for ax in axes.ravel(): ax.axis("off")
    axes[0, 0].imshow(Image.open(files[q]).resize((224, 224))); axes[0, 0].set_title(f"QUERY #{q}", fontsize=7)
    for c, h in enumerate(hits):
        axes[1, c].imshow(Image.open(files[h["frame_id"]]).resize((224, 224)))
        axes[1, c].set_title(f"#{h['frame_id']}  {h['score']:.2f}", fontsize=7)
    plt.tight_layout(); plt.savefig(f"recall_q{q}.png", dpi=130)

    P = np.array([p[1][:2] for p in poses[:q + 1]])
    S = np.array([x[:2] for x in mem.xyz]) if len(mem) else np.zeros((0, 2))
    plt.figure(figsize=(5, 5)); plt.plot(P[:, 0], P[:, 1], "-", c="gray", lw=1, label="path")
    if len(S): plt.scatter(S[:, 0], S[:, 1], s=8, c="orange", label=f"stored ({len(S)})")
    plt.scatter(*xyz_q[:2], c="k", s=60, label="rover"); plt.scatter(*target, marker="x", c="r", s=80, label="lookahead")
    if hits:
        H = np.array([h["xyz"][:2] for h in hits]); plt.scatter(H[:, 0], H[:, 1], c="g", marker="s", label="recalled")
    plt.axis("equal"); plt.legend(fontsize=7); plt.savefig(f"traj_q{q}.png", dpi=130)
    hits = mem.recall(emb=e_q, k=a.k, before_t=t_q - 3.0)       # no position filter
    print("recall (emb only):", [(h["frame_id"], f"{h['score']:.2f}") for h in hits])
    print(f"Images encoded: {encoded_count}")
    print(f"Images added to memory: {mem.stats['stored']}")

if __name__ == "__main__":
    main()