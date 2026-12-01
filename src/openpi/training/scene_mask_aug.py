"""Train-time scene augmentation from per-frame clothes / robot-arm masks.

The masks come from a sidecar written by scene_mask/scripts/export_class_masks_video.py:

    <mask_root>/<dataset name>/clothes.npy    uint8 (N, V, H*W/8), np.packbits of HxW masks
    <mask_root>/<dataset name>/robot_arm.npy  same layout
    <mask_root>/<dataset name>/index.json     {"episodes": {"<ep>": [first_row, n]}, "views": [...], ...}

Everything outside the dilated clothes + arm mask is background. Per camera the background is blurred,
recoloured, re-exposed, noised or swapped with a foreground-free frame from ``bg_bank``; the clothes get
new colour (shared across the cameras of one sample, since it is the same garment) and lighting; the arm
only gets a small exposure change. With probability ``1 - p_apply`` a camera keeps its original image.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import SupportsIndex

import numpy as np
import torch


@dataclasses.dataclass(frozen=True)
class SceneMaskAugConfig:
    mask_root: str
    # Directory with bank.npy (V, K, H, W, 3) and bank.json ({"views": [...]}); None disables swapping.
    bg_bank: str | None = None
    p_apply: float = 0.8
    dilate: int = 3
    feather_sigma: float = 1.2

    p_bg_swap: float = 0.25
    p_bg_color: float = 0.7
    bg_hue_shift: float = 40.0  # OpenCV hue units (0..180)
    bg_sat: tuple[float, float] = (0.3, 1.6)
    bg_gain: tuple[float, float] = (0.45, 1.5)
    bg_gamma: tuple[float, float] = (0.7, 1.5)
    bg_contrast: tuple[float, float] = (0.6, 1.3)
    p_bg_blur: float = 0.6
    bg_blur_sigma: tuple[float, float] = (2.0, 9.0)
    p_bg_noise: float = 0.3
    bg_noise_std: tuple[float, float] = (2.0, 10.0)

    p_cloth_color: float = 0.5
    cloth_hue_shift: float = 90.0
    cloth_sat: tuple[float, float] = (0.6, 1.4)
    p_cloth_light: float = 0.7
    cloth_gain: tuple[float, float] = (0.7, 1.3)
    cloth_gamma: tuple[float, float] = (0.8, 1.25)
    p_cloth_gradient: float = 0.4
    cloth_gradient: float = 0.35

    p_arm_light: float = 0.5
    arm_gain: tuple[float, float] = (0.85, 1.15)


class _Sidecar:
    def __init__(self, root: Path):
        self.index = json.loads((root / "index.json").read_text())
        self.views = self.index["views"]
        self.h, self.w = self.index["image_size"]
        self.clothes = np.load(root / "clothes.npy", mmap_mode="r")
        self.arm = np.load(root / "robot_arm.npy", mmap_mode="r")

    def masks(self, episode: int, frame: int, view: int) -> tuple[np.ndarray, np.ndarray] | None:
        entry = self.index["episodes"].get(str(episode))
        if entry is None or not 0 <= frame < entry[1]:
            return None
        row = entry[0] + frame
        unpack = lambda a: np.unpackbits(a[row, view]).reshape(self.h, self.w).astype(bool)  # noqa: E731
        return unpack(self.clothes), unpack(self.arm)


def _u(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    return float(rng.uniform(*lo_hi))


def _hsv_adjust(img: np.ndarray, hue: float, sat: float) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = np.mod(hsv[..., 0] + hue, 180.0)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _exposure(img: np.ndarray, gain: float, gamma: float, contrast: float = 1.0) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = np.clip(x * gain, 0, 1) ** gamma
    if contrast != 1.0:
        x = (x - x.mean()) * contrast + x.mean()
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


class SceneMaskAugDataset(torch.utils.data.Dataset):
    """Wraps one LeRobot dataset; augments its camera images in place using the mask sidecar."""

    def __init__(self, dataset, repo_id: str, cfg: SceneMaskAugConfig):
        self._dataset = dataset
        self._cfg = cfg
        self._root = Path(cfg.mask_root) / Path(repo_id).name
        if not (self._root / "index.json").exists():
            raise FileNotFoundError(f"scene mask sidecar not found: {self._root}/index.json")
        self._views = json.loads((self._root / "index.json").read_text())["views"]
        self.sample_weights = getattr(dataset, "sample_weights", None)
        self._sidecar = None
        self._bank = None
        self._bank_views = None
        self._rng = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sidecar"] = state["_bank"] = state["_rng"] = None
        return state

    def __len__(self) -> int:
        return len(self._dataset)

    def _lazy_init(self) -> None:
        self._sidecar = _Sidecar(self._root)
        if self._cfg.bg_bank:
            bank_dir = Path(self._cfg.bg_bank)
            self._bank = np.load(bank_dir / "bank.npy", mmap_mode="r")
            self._bank_views = json.loads((bank_dir / "bank.json").read_text())["views"]
        self._rng = np.random.default_rng()

    def __getitem__(self, index: SupportsIndex):
        item = self._dataset[index]
        if self._sidecar is None:
            self._lazy_init()
        rng = self._rng
        episode = int(item["episode_index"])
        frame = int(item["frame_index"])
        cloth_hue = float(rng.uniform(-self._cfg.cloth_hue_shift, self._cfg.cloth_hue_shift))
        cloth_sat = _u(rng, self._cfg.cloth_sat)
        recolor_cloth = rng.random() < self._cfg.p_cloth_color
        for vi, view in enumerate(self._views):
            if view not in item or rng.random() >= self._cfg.p_apply:
                continue
            masks = self._sidecar.masks(episode, frame, vi)
            if masks is None:
                continue
            img_t = item[view]
            img = (img_t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            out = self._augment(img, masks[0], masks[1], view, rng, recolor_cloth, cloth_hue, cloth_sat)
            item[view] = torch.from_numpy(out.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous().to(img_t.dtype)
        return item

    def _augment(self, img, clothes, arm, view, rng, recolor_cloth, cloth_hue, cloth_sat) -> np.ndarray:
        import cv2

        cfg = self._cfg
        keep = clothes | arm
        if cfg.dilate > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.dilate + 1, 2 * cfg.dilate + 1))
            keep = cv2.dilate(keep.astype(np.uint8), k) > 0
        alpha = keep.astype(np.float32)
        if cfg.feather_sigma > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), cfg.feather_sigma)
        alpha = alpha[..., None]

        # Background.
        bg = img
        if self._bank is not None and view in self._bank_views and rng.random() < cfg.p_bg_swap:
            bank = self._bank[self._bank_views.index(view)]
            bg = np.asarray(bank[int(rng.integers(len(bank)))])
        if rng.random() < cfg.p_bg_color:
            bg = _hsv_adjust(bg, float(rng.uniform(-cfg.bg_hue_shift, cfg.bg_hue_shift)), _u(rng, cfg.bg_sat))
            bg = _exposure(bg, _u(rng, cfg.bg_gain), _u(rng, cfg.bg_gamma), _u(rng, cfg.bg_contrast))
        if rng.random() < cfg.p_bg_blur:
            s = _u(rng, cfg.bg_blur_sigma)
            bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=s, sigmaY=s)
        if rng.random() < cfg.p_bg_noise:
            noise = rng.normal(0, _u(rng, cfg.bg_noise_std), bg.shape)
            bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Foreground: clothes recolour / relight, arm mild exposure. Each is blended over a slightly grown,
        # feathered region so no ring of the original colour is left at the mask border.
        fg = img.astype(np.float32)
        if clothes.any():
            cloth = img
            if recolor_cloth:
                cloth = _hsv_adjust(cloth, cloth_hue, cloth_sat)
            if rng.random() < cfg.p_cloth_light:
                cloth = _exposure(cloth, _u(rng, cfg.cloth_gain), _u(rng, cfg.cloth_gamma))
            cloth = cloth.astype(np.float32)
            if rng.random() < cfg.p_cloth_gradient:
                h, w = img.shape[:2]
                ang = rng.uniform(0, 2 * np.pi)
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                ramp = (np.cos(ang) * (xx / w - 0.5) + np.sin(ang) * (yy / h - 0.5)) * 2 * cfg.cloth_gradient
                cloth = np.clip(cloth * (1.0 + ramp[..., None]), 0, 255)
            a = self._region_alpha(clothes & ~arm, cfg.dilate) * (~arm)[..., None]
            fg = a * cloth + (1.0 - a) * fg
        if arm.any() and rng.random() < cfg.p_arm_light:
            lit = _exposure(img, _u(rng, cfg.arm_gain), 1.0).astype(np.float32)
            a = self._region_alpha(arm, cfg.dilate)
            fg = a * lit + (1.0 - a) * fg

        out = alpha * fg + (1.0 - alpha) * bg.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _region_alpha(self, mask: np.ndarray, dilate: int) -> np.ndarray:
        import cv2

        m = mask.astype(np.uint8)
        if dilate > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
            m = cv2.dilate(m, k)
        a = m.astype(np.float32)
        if self._cfg.feather_sigma > 0:
            a = cv2.GaussianBlur(a, (0, 0), self._cfg.feather_sigma)
        return a[..., None]
