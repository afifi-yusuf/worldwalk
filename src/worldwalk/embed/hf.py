"""Pretrained Hugging Face embedders (DINOv2, SigLIP2, CLIP, EmbeddingGemma 2).

All run on Apple-silicon GPUs through MPS when available, else CPU.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from . import Embedder, l2n

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", message=".*Redirects are currently not supported.*")


def _device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _as_tensor(x):
    """transformers 5 returns either a tensor or a ModelOutput from get_*_features."""
    import torch

    if torch.is_tensor(x):
        return x
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(x, attr, None)
        if v is not None:
            return v
    return x[0]


def _pil(images):
    from PIL import Image

    return [Image.fromarray(im) if isinstance(im, np.ndarray) else im for im in images]


class DinoV2(Embedder):
    """DINOv2 CLS token. Strong at layout/structure similarity; no text."""

    batch_size = 32

    def __init__(self, repo: str = "facebook/dinov2-base"):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = _device()
        self.model = AutoModel.from_pretrained(repo).to(self.device).eval()
        self.proc = AutoImageProcessor.from_pretrained(repo)
        self.dim = self.model.config.hidden_size

    def embed_images(self, images):
        with self.torch.no_grad():
            inputs = self.proc(images=_pil(images), return_tensors="pt").to(self.device)
            out = self.model(**inputs)
            return l2n(out.pooler_output.float().cpu().numpy())


class _DualEncoder(Embedder):
    supports_text = True
    batch_size = 32
    text_kwargs: dict = {"padding": True}

    def __init__(self, repo: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = _device()
        self.model = AutoModel.from_pretrained(repo).to(self.device).eval()
        self.proc = AutoProcessor.from_pretrained(repo)
        self.dim = None

    def embed_images(self, images):
        with self.torch.no_grad():
            inputs = self.proc(images=_pil(images), return_tensors="pt").to(self.device)
            feats = _as_tensor(self.model.get_image_features(**inputs))
            out = l2n(feats.float().cpu().numpy())
        self.dim = out.shape[1]
        return out

    def embed_text(self, texts):
        with self.torch.no_grad():
            inputs = self.proc(text=list(texts), return_tensors="pt", truncation=True, **self.text_kwargs).to(self.device)
            feats = _as_tensor(self.model.get_text_features(**inputs))
            return l2n(feats.float().cpu().numpy())


class SigLIP2(_DualEncoder):
    # SigLIP was trained with max-length padding; other padding hurts text embeddings.
    text_kwargs = {"padding": "max_length", "max_length": 64}

    def __init__(self, repo: str = "google/siglip2-base-patch16-224"):
        super().__init__(repo)
        self.dim = 768


class CLIP(_DualEncoder):
    def __init__(self, repo: str = "openai/clip-vit-base-patch32"):
        super().__init__(repo)
        self.dim = 512


class EmbeddingGemma2(Embedder):
    """Google's multimodal EmbeddingGemma 2 (text + image in one 768-d space).

    Loaded through sentence-transformers without the audio encoder. Text
    prompts use the ``SearchQuery`` instruction prefix; images take no prefix,
    as recommended on the model card. Runs in bfloat16 on GPUs (float16
    overflows in this model) and float32 on CPU.

    The image processor defaults to 280 "soft tokens" per image, which
    upsamples our 224 px views to ~800 px. 70 tokens is 5x faster on an M4,
    uses ~40% less memory and gives embeddings with cosine ~0.96 to the
    280-token ones. Override with ``WORLDWALK_EG2_TOKENS`` (70..1120).
    """

    supports_text = True
    batch_size = 4
    dim = 768

    def __init__(self, repo: str = "google/embeddinggemma-2"):
        import torch
        from sentence_transformers import SentenceTransformer

        device = _device()
        self.torch = torch
        self.model = SentenceTransformer(
            repo,
            device=device,
            config_kwargs={"audio_config": None},
            model_kwargs={"torch_dtype": torch.float32 if device == "cpu" else torch.bfloat16},
        )
        tokens = int(os.environ.get("WORLDWALK_EG2_TOKENS", "70"))
        proc = getattr(self.model[0], "processor", None)
        ip = getattr(proc, "image_processor", None)
        if ip is not None and hasattr(ip, "max_soft_tokens"):
            ip.max_soft_tokens = tokens
            for obj in (ip, proc):
                if hasattr(obj, "image_seq_length"):
                    obj.image_seq_length = tokens

    def embed_images(self, images):
        inputs = [{"image": im} for im in _pil(images)]
        out = self.model.encode(inputs, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True)
        if self.torch.backends.mps.is_available():
            self.torch.mps.empty_cache()
        return l2n(out)

    def embed_text(self, texts):
        out = self.model.encode(list(texts), prompt_name="SearchQuery", normalize_embeddings=True, convert_to_numpy=True)
        return l2n(out)
