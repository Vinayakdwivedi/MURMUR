"""
Frozen vision encoder.

kinds:
    siglip   : SigLIP base 224 (legacy, squashed to 224x224, 14x14 grid)
    siglip2  : SigLIP 2 NaFlex (aspect-preserving, variable grid, text-aligned global embedding)
    dinov2   : DINOv2 (no center-crop, arbitrary multiple-of-14 resolution)

Outputs:
    encode_images: global emb (N, D) [, patches (N, P, D)]      (old API, unchanged)
    encode_dense : global emb (N, D), patches (N, h*w, D), (h, w)  (use this for step 2)
    Patch tokens are row-major: token index = row * w + col.

NOTE: siglip and siglip2 live in different embedding spaces. Pick one for the
memory store and do not mix them.
"""

import inspect
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from transformers import AutoModel, AutoProcessor, AutoImageProcessor

MODELS = {
    "siglip":  "google/siglip-base-patch16-224",
    "siglip2": "google/siglip2-base-patch16-naflex",
    "dinov2":  "facebook/dinov2-base",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_pil(im):
    if isinstance(im, Image.Image):
        return im.convert("RGB")
    return Image.fromarray(np.asarray(im)).convert("RGB")


class FrameEncoder:

    def __init__(self, kind="siglip", device=None,
                 max_num_patches=576,      # siglip2 NaFlex patch budget
                 dino_size=(448, 280)):    # (W, H), both multiples of 14 -> 32x20 grid

        assert kind in MODELS, f"kind must be one of {list(MODELS)}"
        self.kind = kind
        self.max_num_patches = max_num_patches
        self.dino_size = dino_size

        if kind == "dinov2":
            assert dino_size[0] % 14 == 0 and dino_size[1] % 14 == 0, \
                "DINOv2 size must be a multiple of 14"

        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        name = MODELS[kind]

        print(f"Loading {kind} ({name}) on {self.dev}...")

        self.model = AutoModel.from_pretrained(name).to(self.dev)
        if self.dev == "cuda":
            self.model = self.model.half()
        self.model.eval()

        if kind == "dinov2":
            self.proc = AutoImageProcessor.from_pretrained(name)
        else:
            self.proc = AutoProcessor.from_pretrained(name)

        self.dtype = next(self.model.parameters()).dtype

        # Argument name for the NaFlex padding mask differs between versions.
        if kind == "siglip2":
            params = inspect.signature(self.model.vision_model.forward).parameters
            self._mask_key = ("attention_mask" if "attention_mask" in params
                              else "pixel_attention_mask")

        print("Encoder loaded successfully.")
        print(f"Model dtype: {self.dtype}")

    # ------------------------------------------------------------------ #
    # preprocessing
    # ------------------------------------------------------------------ #
    def _dino_pixels(self, imgs):
        """Aspect-preserving resize to dino_size, no crop, ImageNet normalization."""
        W, H = self.dino_size
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        out = []
        for im in imgs:
            im = _to_pil(im).resize((W, H), Image.BICUBIC)
            t = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0
            out.append((t - mean) / std)
        return torch.stack(out).to(self.dev, self.dtype)

    # ------------------------------------------------------------------ #
    # encoding
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def encode_dense(self, imgs, return_patches=True):
        """
        Returns (emb, patches, (h, w)).
          emb:     (N, D) L2-normalized float32
          patches: (N, h*w, D) float32, row-major (None if return_patches=False)
          (h, w):  patch grid shape; all images in a call share it
        """
        if not isinstance(imgs, (list, tuple)):
            imgs = [imgs]

        if self.dev == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()

        if self.kind == "dinov2":
            px = self._dino_pixels(imgs)
            out = self.model(pixel_values=px)
            emb = out.last_hidden_state[:, 0]
            patches = out.last_hidden_state[:, 1:]
            grid = (self.dino_size[1] // 14, self.dino_size[0] // 14)

        elif self.kind == "siglip":
            px = self.proc(images=[_to_pil(i) for i in imgs],
                           return_tensors="pt")["pixel_values"].to(self.dev, self.dtype)
            vo = self.model.vision_model(pixel_values=px)
            emb = vo.pooler_output
            patches = vo.last_hidden_state          # (N, 196, D)
            grid = (14, 14)

        else:  # siglip2 NaFlex
            inp = self.proc(images=[_to_pil(i) for i in imgs],
                            return_tensors="pt",
                            max_num_patches=self.max_num_patches)
            kw = {
                "pixel_values": inp["pixel_values"].to(self.dev, self.dtype),
                self._mask_key: inp["pixel_attention_mask"].to(self.dev),
                "spatial_shapes": inp["spatial_shapes"].to(self.dev),
            }
            vo = self.model.vision_model(**kw)
            emb = vo.pooler_output

            shapes = [tuple(int(v) for v in s) for s in inp["spatial_shapes"]]
            assert len(set(shapes)) == 1, \
                f"images produced different grids {set(shapes)}; use same-size frames"
            grid = shapes[0]
            n = grid[0] * grid[1]
            patches = vo.last_hidden_state[:, :n]   # drop padding tokens

        emb = F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()
        if self.dev == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        print(f"Encoder time: {elapsed * 1000 / len(imgs):.2f} ms/image ({len(imgs)} images)")

        if not return_patches:
            return emb, None, grid
        return emb, patches.float().cpu().numpy(), grid

    @torch.no_grad()
    def encode_images(self, imgs, return_patches=False):
        """Old API: (emb) or (emb, patches). Use encode_dense for the grid shape."""
        emb, patches, _ = self.encode_dense(imgs, return_patches=return_patches)
        return (emb, patches) if return_patches else emb

    @torch.no_grad()
    def encode_text(self, prompts):
        """Encode text into the shared SigLIP / SigLIP 2 embedding space."""
        assert self.kind in ("siglip", "siglip2")

        inputs = self.proc(
            text=prompts,
            padding="max_length",
            max_length=64,          # required by SigLIP 2; harmless for SigLIP
            truncation=True,
            return_tensors="pt",
        )
        # SigLIP text towers are trained on padded sequences without an
        # attention mask, so only input_ids is passed.
        out = self.model.text_model(input_ids=inputs["input_ids"].to(self.dev))
        emb = F.normalize(out.pooler_output.float(), p=2, dim=-1)
        return emb.cpu().numpy()