"""rellis_labels.py: (rgb, label_id) pairs for step 2.
Layout expected (RELLIS-3D camera annotations unzipped under rellis-data):
  <ROOT>/rellis/Rellis-3D/<seq>/pylon_camera_node/frame000104-1581624663_170.png
  <ROOT>/Rellis_3D_pylon_camera_node_label_id/Rellis-3D/<seq>/
      pylon_camera_node_label_id/frame000104-1581624663_170.png
Only a subset of camera frames is annotated, so pairs are matched by frame number.
"""
import glob, os, re
from pathlib import Path
import numpy as np
from PIL import Image

from .labels_config import GROUP_IDS

ROOT = Path(__file__).resolve().parent / "rellis-data"
IMG_ROOT = ROOT / "rellis" / "Rellis-3D"
LBL_ROOT = ROOT / "Rellis_3D_pylon_camera_node_label_id" / "Rellis-3D"

_fid = lambda p: int(re.search(r"frame(\d+)", os.path.basename(p)).group(1))

def pairs(seq):
    img_dir = IMG_ROOT / seq / "pylon_camera_node"
    lbl_dir = LBL_ROOT / seq / "pylon_camera_node_label_id"
    imgs = {_fid(f): f for f in glob.glob(str(img_dir / "*"))
            if f.lower().endswith((".png", ".jpg"))}
    lbls = {_fid(f): f for f in glob.glob(str(lbl_dir / "*.png"))}
    ids = sorted(set(imgs) & set(lbls))
    assert ids, f"no matching image/label pairs for {seq} (images: {img_dir}, labels: {lbl_dir})"
    return [(imgs[i], lbls[i]) for i in ids]

def iter_frames(seq, stride=1):
    for ip, lp in pairs(seq)[::stride]:
        rgb = np.asarray(Image.open(ip).convert("RGB"))
        lbl = np.asarray(Image.open(lp))
        if lbl.ndim == 3:                       # in case a color/RGB mask was saved
            lbl = lbl[..., 0]
        assert rgb.shape[:2] == lbl.shape, f"size mismatch {rgb.shape} vs {lbl.shape}"
        yield rgb, lbl.astype(np.uint8)

if __name__ == "__main__":
    # Sanity check + split planning: which classes exist in which sequence.
    for seq_dir in sorted(LBL_ROOT.iterdir()):
        if not seq_dir.is_dir(): continue
        seq = seq_dir.name
        ps = pairs(seq); tot = {g: 0 for g in GROUP_IDS}; void = 0; n = 0; seen = set()
        for _, lbl in iter_frames(seq, stride=10):
            n += 1; seen |= set(np.unique(lbl).tolist()); void += (lbl == 0).sum()
            for g, ids in GROUP_IDS.items(): tot[g] += np.isin(lbl, ids).sum()
        s = sum(tot.values()) or 1
        print(f"{seq}: {len(ps)} labeled frames | ids seen {sorted(seen)}")
        print("   " + "  ".join(f"{g}={100 * v / s:.1f}%" for g, v in tot.items()))