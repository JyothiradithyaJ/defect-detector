"""Multi-layer DINOv2 feature extraction and pose-aware augmentation."""

from __future__ import annotations

import hashlib
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import yaml

from v3.core.bank import CachedDINOFeatures, IMAGENET_MEAN, IMAGENET_STD, l2_normalize_np

DEFAULT_ML_CACHE_DIR = Path("D:/defect_cache/dino_features_ml")
DEFAULT_POSE_CONFIG = Path(__file__).resolve().parent.parent / "config" / "pose_classes.yaml"


def load_pose_classes(config_path: Path | None = None) -> dict[str, str]:
    """Load object pose mapping: class_name -> 'free_pose' | 'fixed_pose'."""
    p = config_path or DEFAULT_POSE_CONFIG
    if not p.is_file():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    mapping: dict[str, str] = {}
    for cat in data.get("free_pose", {}):
        mapping[cat] = "free_pose"
    for cat in data.get("fixed_pose", {}):
        mapping[cat] = "fixed_pose"
    return mapping


def is_free_pose(category: str, mapping: dict[str, str] | None = None) -> bool:
    """Return True if category is designated as free-pose (eligible for rotation)."""
    m = mapping if mapping is not None else load_pose_classes()
    cat_clean = category.lower().strip()
    return m.get(cat_clean, "fixed_pose") == "free_pose"


def generate_rotated_views(
    image: Image.Image,
    category: str,
    ref_rot: str = "off",
    mapping: dict[str, str] | None = None,
) -> list[tuple[Image.Image, int]]:
    """Generate rotated views (image, angle) strictly adhering to pose constraints."""
    base = image.convert("RGB")
    if not is_free_pose(category, mapping) or ref_rot == "off":
        return [(base, 0)]

    angles = [0, 90, 180, 270] if ref_rot == "90" else [0, 45, 90, 135, 180, 225, 270, 315] if ref_rot == "45" else [0]
    views: list[tuple[Image.Image, int]] = []
    for ang in angles:
        rot_img = base if ang == 0 else base.rotate(ang, resample=Image.Resampling.BICUBIC, expand=False)
        views.append((rot_img, ang))
    return views


def default_synthetic_ml_feature_fn(
    image: Image.Image,
    layers: tuple[int, ...],
    grid_size: int = 40,
    embed_dim: int = 1024,
) -> dict[int, CachedDINOFeatures]:
    """Generate reproducible deterministic synthetic features for multi-layer unit tests."""
    w, h = image.size
    seed_base = int((w * 31 + h * 17) % (2**31 - 1))
    out: dict[int, CachedDINOFeatures] = {}
    for layer in layers:
        rng = np.random.RandomState(seed_base + int(layer) * 1000)
        p = rng.randn(grid_size, grid_size, embed_dim).astype(np.float32)
        c = rng.randn(embed_dim).astype(np.float32)
        out[layer] = CachedDINOFeatures(patch_tokens=l2_normalize_np(p), cls_token=l2_normalize_np(c))
    return out

class MultiLayerDINOExtractor:
    """Extract intermediate block features from DINOv2 ViT backbone in a single forward pass."""

    def __init__(
        self, backbone_id: str = "dinov2_vitl14_reg", layers: tuple[int, ...] = (24,),
        short_side: int = 560, patch_size: int = 14, embed_dim: int = 1024,
        precision: str = "fp16", device: str = "cuda",
        cache_dir: Path | str = DEFAULT_ML_CACHE_DIR, torch_home: Path | str = Path("D:/ml_cache/torch"),
        lazy_load: bool = True, feature_fn: Callable[..., dict[int, CachedDINOFeatures]] | None = None,
    ) -> None:
        self.backbone_id = backbone_id
        self.layers = tuple(sorted(int(l) for l in layers))
        if not self.layers:
            raise ValueError("Must specify at least one layer in layers tuple.")
        self.short_side = int(short_side)
        self.patch_size = int(patch_size)
        self.grid_size = self.short_side // self.patch_size
        self.embed_dim = int(embed_dim)
        self.precision = precision
        self.device_name = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.torch_home = Path(torch_home)
        self.feature_fn = feature_fn
        self.model: Any = None

        if not lazy_load and self.feature_fn is None:
            self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> None:
        """Load DINOv2 backbone from local cache on D:\\ml_cache\\torch."""
        if self.model is not None or self.feature_fn is not None:
            return

        import torch

        os.environ["TORCH_HOME"] = str(self.torch_home)
        torch.hub.set_dir(str(self.torch_home))
        dev = torch.device(self.device_name if torch.cuda.is_available() else "cpu")

        hub_dir = self.torch_home / "facebookresearch_dinov2_main"
        if not hub_dir.is_dir():
            hub_dir = self.torch_home / "hub" / "facebookresearch_dinov2_main"

        if hub_dir.is_dir():
            model = torch.hub.load(str(hub_dir), self.backbone_id, source="local", pretrained=True)
        else:
            model = torch.hub.load("facebookresearch/dinov2", self.backbone_id, pretrained=True)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        if self.precision == "fp16" and dev.type == "cuda":
            model = model.half().to(dev)
        else:
            model = model.to(dev)
        self.model = model

    def unload_model(self) -> None:
        """Release GPU memory explicitly."""
        import torch

        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_cache_key_from_bytes(self, image_bytes: bytes) -> str:
        """Construct deterministic cache key including layers: sha256(backbone:side:prec:layers:target:sha)."""
        img_sha = hashlib.sha256(image_bytes).hexdigest()
        layers_str = "_".join(str(l) for l in self.layers)
        target = self.grid_size * self.patch_size
        raw = f"{self.backbone_id}:{self.short_side}:{self.precision}:{layers_str}:{target}:{img_sha}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cache_key(self, image_path: Path) -> str:
        """Construct cache key for image path."""
        return self.get_cache_key_from_bytes(image_path.read_bytes())

    def extract_pil(self, image: Image.Image) -> dict[int, CachedDINOFeatures]:
        """Extract multi-layer features in a single forward pass."""
        if self.feature_fn is not None:
            return self.feature_fn(image, self.layers)

        import torch
        from torch.nn import functional

        self._ensure_model_loaded()
        assert self.model is not None
        dev = next(self.model.parameters()).device

        target = self.grid_size * self.patch_size
        rgb = image.convert("RGB").resize((target, target), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
        batch = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(dev)
        if self.precision == "fp16" and dev.type == "cuda":
            batch = batch.half()

        # DINOv2 blocks are 0-indexed: layer 24 corresponds to block 23
        blocks_to_take = [l - 1 for l in self.layers]
        with torch.inference_mode():
            outputs = self.model.get_intermediate_layers(
                batch,
                n=blocks_to_take,
                reshape=False,
                return_class_token=True,
                norm=True,
            )

        g = self.grid_size
        result: dict[int, CachedDINOFeatures] = {}
        for layer, (patch_out, cls_out) in zip(self.layers, outputs):
            patch_norm = functional.normalize(patch_out.float(), dim=-1)
            cls_norm = functional.normalize(cls_out.float(), dim=-1)
            patch_np = patch_norm.squeeze(0).reshape(g, g, -1).cpu().numpy().astype(np.float32)
            cls_np = cls_norm.squeeze(0).cpu().numpy().astype(np.float32)
            result[layer] = CachedDINOFeatures(patch_tokens=patch_np, cls_token=cls_np)

        return result

    def get_features(self, image_path: Path) -> dict[int, CachedDINOFeatures]:
        """Load cached multi-layer features or compute and persist."""
        key = self.get_cache_key(image_path)
        cfile = self.cache_dir / f"{key}.npz"

        if cfile.is_file():
            try:
                with np.load(cfile) as data:
                    res: dict[int, CachedDINOFeatures] = {}
                    for layer in self.layers:
                        res[layer] = CachedDINOFeatures(
                            patch_tokens=l2_normalize_np(np.array(data[f"patch_{layer}"], dtype=np.float32)),
                            cls_token=l2_normalize_np(np.array(data[f"cls_{layer}"], dtype=np.float32)),
                        )
                    return res
            except (OSError, zipfile.BadZipFile, ValueError, KeyError):
                cfile.unlink(missing_ok=True)

        with Image.open(image_path) as img:
            feats = self.extract_pil(img)

        save_dtype = np.float16 if self.precision == "fp16" else np.float32
        save_dict = {}
        for layer, feat in feats.items():
            save_dict[f"patch_{layer}"] = feat.patch_tokens.astype(save_dtype)
            save_dict[f"cls_{layer}"] = feat.cls_token.astype(save_dtype)
        np.savez(cfile, **save_dict)
        return feats


class MultiLayerKNNScorer:
    """Scorer-protocol adapter wrapping GlobalKNNScorer across multiple DINOv2 layers."""

    def __init__(
        self,
        layers: tuple[int, ...] = (20, 24),
        agg_radius: int = 1,
        topk_frac: float = 0.003,
        extractor: MultiLayerDINOExtractor | None = None,
    ) -> None:
        from v3.core.defect.knn import GlobalKNNScorer

        self.layers = tuple(sorted(int(l) for l in layers))
        self.extractor = extractor or MultiLayerDINOExtractor(layers=self.layers)
        self.scorers = {l: GlobalKNNScorer(agg_radius=agg_radius, topk_frac=topk_frac) for l in self.layers}
        self.layer_stats: dict[int, tuple[float, float]] = {l: (0.0, 1.0) for l in self.layers}

    def fit(self, normals: list[Image.Image], recipe: Any) -> None:
        """Fit per-layer GlobalKNNScorer banks from normal reference images."""
        feats_list = [self.extractor.extract_pil(im) for im in normals]
        for l in self.layers:
            self.scorers[l].fit_features([f[l] for f in feats_list], symmetry=getattr(recipe, "symmetry", "none"))

    def fit_calibration(self, calib_images: list[Image.Image]) -> None:
        """Fit per-layer robust median/MAD normalization from calibration normal images."""
        if not calib_images:
            return
        per_layer_raw: dict[int, list[float]] = {l: [] for l in self.layers}
        for im in calib_images:
            feats = self.extractor.extract_pil(im)
            for l in self.layers:
                s, _ = self.scorers[l].score_patch_grid(feats[l].patch_tokens)
                per_layer_raw[l].append(float(s))
        for l, vals in per_layer_raw.items():
            arr = np.asarray(vals, dtype=np.float32)
            med = float(np.median(arr))
            mad = max(float(np.median(np.abs(arr - med))), 1e-6)
            self.layer_stats[l] = (med, mad)

    def score(self, image: Image.Image) -> Any:
        """Score a PIL image in a single forward pass and return v3.core.contracts.Result."""
        from v3.core.contracts import Result
        from v3.core.defect.aggregate import upsample_patch_map

        feats = self.extractor.extract_pil(image)
        z_scores, maps = [], []
        for l in self.layers:
            s_l, m_l = self.scorers[l].score_patch_grid(feats[l].patch_tokens)
            med, mad = self.layer_stats[l]
            z_scores.append((float(s_l) - med) / mad)
            maps.append(m_l)
        w, h = image.size
        mean_map = np.mean(np.stack(maps, axis=0), axis=0)
        return Result(
            verdict="PASS",
            mismatches=[],
            image_score=float(np.mean(z_scores)),
            anomaly_map=upsample_patch_map(mean_map, (h, w)),
            meta={"scorer": "knn_global_ml", "layers": list(self.layers)},
        )
