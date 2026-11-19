"""Pluggable view embedders.

Every embedder maps RGB uint8 views (H x W x 3) to L2-normalised float32
vectors. Embedders with ``supports_text`` also embed text prompts into the
same space, which is what enables prompt-guided journeys.

| name            | kind     | text | notes                                         |
|-----------------|----------|------|-----------------------------------------------|
| dinov2          | learned  |  no  | facebook/dinov2-base CLS token                |
| dinov2-small    | learned  |  no  | facebook/dinov2-small (fast)                  |
| siglip2         | learned  | yes  | google/siglip2-base-patch16-224               |
| clip            | learned  | yes  | openai/clip-vit-base-patch32                  |
| embeddinggemma2 | learned  | yes  | google/embeddinggemma-2 (multimodal, 768-d)   |
| gist            | classic  |  no  | Oliva & Torralba GIST (as in Kaneva et al.)   |
| colorhist       | classic  |  no  | HSV histogram, Hellinger-normalised           |
| tiny            | classic  |  no  | 16x16 Lab thumbnail (Torralba et al.)         |
"""

from __future__ import annotations

from importlib import import_module

import numpy as np

REGISTRY: dict[str, tuple[str, str, dict]] = {
    "dinov2": ("worldwalk.embed.hf", "DinoV2", {"repo": "facebook/dinov2-base"}),
    "dinov2-small": ("worldwalk.embed.hf", "DinoV2", {"repo": "facebook/dinov2-small"}),
    "siglip2": ("worldwalk.embed.hf", "SigLIP2", {"repo": "google/siglip2-base-patch16-224"}),
    "clip": ("worldwalk.embed.hf", "CLIP", {"repo": "openai/clip-vit-base-patch32"}),
    "embeddinggemma2": ("worldwalk.embed.hf", "EmbeddingGemma2", {"repo": "google/embeddinggemma-2"}),
    "gist": ("worldwalk.embed.classic", "Gist", {}),
    "colorhist": ("worldwalk.embed.classic", "ColorHist", {}),
    "tiny": ("worldwalk.embed.classic", "TinyImage", {}),
}

TEXT_MODELS = ("embeddinggemma2", "siglip2", "clip")
LEARNED = ("dinov2", "dinov2-small", "siglip2", "clip", "embeddinggemma2")
CLASSIC = ("gist", "colorhist", "tiny")


class Embedder:
    name: str = "base"
    dim: int = 0
    supports_text: bool = False
    batch_size: int = 32

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_text(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError(f"{self.name} has no text encoder")


_CACHE: dict[str, Embedder] = {}


def get_embedder(name: str) -> Embedder:
    if name not in REGISTRY:
        raise KeyError(f"unknown embedder {name!r}; choose from {', '.join(REGISTRY)}")
    if name not in _CACHE:
        module, cls, kwargs = REGISTRY[name]
        emb = getattr(import_module(module), cls)(**kwargs)
        emb.name = name
        _CACHE[name] = emb
    return _CACHE[name]


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
