"""Inference-time RGB rewrite using a YOLO-seg clothes / robot_arm model.

Keeps a soft foreground (clothes ∪ arm) and replaces the background with a
deterministic fill (blur or solid gray). This is *not* the train-time random
scene augmentation; enable only when you intentionally want that preprocess.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

BgMode = Literal["blur", "gray"]

CAMERA_KEYS = ("top_head", "hand_left", "hand_right")
# Match data/scene_mask_fold/*/data.yaml
CLASS_CLOTHES = 0
CLASS_ARM = 1


def _to_hwc_uint8(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return HWC uint8 RGB plus enough info to restore the original layout."""
    x = np.asarray(img)
    meta: dict[str, Any] = {"orig_dtype": x.dtype, "orig_shape": x.shape, "chw": False, "float01": False}
    if x.ndim != 3:
        raise ValueError(f"Expected 3D image, got shape {x.shape}")
    if x.shape[0] in (1, 3) and x.shape[0] < x.shape[-1]:
        x = np.transpose(x, (1, 2, 0))
        meta["chw"] = True
    if np.issubdtype(x.dtype, np.floating):
        if float(np.nanmax(x)) <= 1.5:
            meta["float01"] = True
            x = (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            x = np.clip(x, 0.0, 255.0).round().astype(np.uint8)
    else:
        x = x.astype(np.uint8, copy=False)
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return np.ascontiguousarray(x), meta


def _from_hwc_uint8(img: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
    x = img
    if meta["float01"]:
        x = x.astype(np.float32) / 255.0
    elif np.issubdtype(meta["orig_dtype"], np.floating):
        x = x.astype(meta["orig_dtype"])
    else:
        x = x.astype(meta["orig_dtype"], copy=False)
    if meta["chw"]:
        x = np.transpose(x, (2, 0, 1))
    return np.ascontiguousarray(x)


def _soft_fg_alpha(binary: np.ndarray, *, dilate: int, feather_sigma: float) -> np.ndarray:
    import cv2

    m = binary.astype(np.uint8)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        m = cv2.dilate(m, k)
    a = m.astype(np.float32)
    if feather_sigma > 0:
        a = cv2.GaussianBlur(a, (0, 0), feather_sigma)
    return np.clip(a, 0.0, 1.0)[..., None]


class SceneMaskRgbPreprocessor:
    """Run YOLO-seg and composite a rewritten RGB image."""

    def __init__(
        self,
        weights: str,
        *,
        device: str | int = 0,
        imgsz: int = 448,
        conf: float = 0.25,
        bg_mode: BgMode = "blur",
        blur_sigma: float = 12.0,
        gray: tuple[int, int, int] = (128, 128, 128),
        dilate: int = 3,
        feather_sigma: float = 1.2,
    ):
        from ultralytics import YOLO

        self._model = YOLO(weights)
        self._device = device
        self._imgsz = imgsz
        self._conf = conf
        self._bg_mode = bg_mode
        self._blur_sigma = blur_sigma
        self._gray = np.asarray(gray, dtype=np.uint8).reshape(1, 1, 3)
        self._dilate = dilate
        self._feather_sigma = feather_sigma
        logging.info(
            "SceneMaskRgbPreprocessor weights=%s device=%s bg_mode=%s imgsz=%s conf=%s",
            weights,
            device,
            bg_mode,
            imgsz,
            conf,
        )

    def _predict_keep_mask(self, rgb: np.ndarray) -> np.ndarray:
        """Boolean HxW keep mask for clothes ∪ robot_arm; empty if no detections."""
        # Ultralytics accepts RGB numpy; results masks are at model stride resolution.
        result = self._model.predict(
            source=rgb,
            imgsz=self._imgsz,
            conf=self._conf,
            device=self._device,
            verbose=False,
        )[0]
        h, w = rgb.shape[:2]
        keep = np.zeros((h, w), dtype=bool)
        if result.masks is None or result.boxes is None or len(result.boxes) == 0:
            return keep
        cls = result.boxes.cls.detach().cpu().numpy().astype(int)
        masks = result.masks.data.detach().cpu().numpy()  # (N, mh, mw)
        import cv2

        for i, c in enumerate(cls):
            if c not in (CLASS_CLOTHES, CLASS_ARM):
                continue
            m = masks[i]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            keep |= m > 0.5
        return keep

    def rewrite_rgb(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        keep = self._predict_keep_mask(rgb)
        if not keep.any():
            # Fail open: do not invent a background when YOLO misses everything.
            return rgb
        alpha = _soft_fg_alpha(keep, dilate=self._dilate, feather_sigma=self._feather_sigma)
        if self._bg_mode == "gray":
            bg = np.broadcast_to(self._gray, rgb.shape).copy()
        else:
            bg = cv2.GaussianBlur(rgb, (0, 0), sigmaX=self._blur_sigma, sigmaY=self._blur_sigma)
        out = alpha * rgb.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def rewrite_image_array(self, img: np.ndarray) -> np.ndarray:
        rgb, meta = _to_hwc_uint8(img)
        out = self.rewrite_rgb(rgb)
        return _from_hwc_uint8(out, meta)


def _iter_camera_slots(obs: dict) -> list[tuple[dict, str]]:
    """Return (parent_dict, key) pairs for camera images in either payload layout."""
    slots: list[tuple[dict, str]] = []
    images = obs.get("images")
    if isinstance(images, dict):
        for k in CAMERA_KEYS:
            if k in images:
                slots.append((images, k))
    nested = obs.get("observation")
    if isinstance(nested, dict):
        n_images = nested.get("images")
        if isinstance(n_images, dict):
            for k in CAMERA_KEYS:
                if k in n_images:
                    slots.append((n_images, k))
    return slots


class SceneMaskRgbPolicy(_base_policy.BasePolicy):
    """Wrap a policy: rewrite camera RGBs with YOLO masks, then forward."""

    def __init__(self, policy: _base_policy.BasePolicy, preprocessor: SceneMaskRgbPreprocessor):
        self._policy = policy
        self._preprocessor = preprocessor

    @override
    def infer(self, obs: dict, **kwargs) -> dict:  # type: ignore[misc]
        # Shallow copy containers so we do not mutate the caller's dict leaves layout.
        obs = dict(obs)
        if "images" in obs and isinstance(obs["images"], dict):
            obs["images"] = dict(obs["images"])
        if "observation" in obs and isinstance(obs["observation"], dict):
            obs["observation"] = dict(obs["observation"])
            if "images" in obs["observation"] and isinstance(obs["observation"]["images"], dict):
                obs["observation"]["images"] = dict(obs["observation"]["images"])

        for parent, key in _iter_camera_slots(obs):
            parent[key] = self._preprocessor.rewrite_image_array(np.asarray(parent[key]))
        return self._policy.infer(obs, **kwargs)

    @property
    def metadata(self) -> dict:
        meta = dict(getattr(self._policy, "metadata", {}) or {})
        meta["scene_mask_rgb"] = {
            "bg_mode": self._preprocessor._bg_mode,
            "dilate": self._preprocessor._dilate,
            "feather_sigma": self._preprocessor._feather_sigma,
        }
        return meta
