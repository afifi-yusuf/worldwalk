"""Hand-crafted descriptors used as baselines (no torch needed)."""

from __future__ import annotations

import cv2
import numpy as np

from . import Embedder, l2n


class Gist(Embedder):
    """GIST: Gabor energies at 4 scales x 8 orientations pooled on a 4x4 grid.

    Follows Oliva & Torralba (2001) in spirit: log-intensity prefiltering with
    local contrast normalisation, then a frequency-domain filter bank. This is
    the descriptor Kaneva et al. (2010) used to retrieve images for infinite
    panoramas, so it is the natural classical baseline.
    """

    dim = 512
    batch_size = 64

    def __init__(self, size: int = 128, scales: int = 4, orients: int = 8, grid: int = 4):
        self.size, self.grid = size, grid
        fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
        f = np.sqrt(fx**2 + fy**2) + 1e-9
        theta = np.arctan2(fy, fx)
        bank = []
        for s in range(scales):
            f0 = 0.3 / (2**s)
            for o in range(orients):
                th0 = o * np.pi / orients
                dth = np.angle(np.exp(1j * (theta - th0)))
                radial = np.exp(-(np.log(f / f0)) ** 2 / (2 * 0.55**2))
                angular = np.exp(-(dth**2) / (2 * (np.pi / orients / 1.1) ** 2))
                bank.append(radial * angular)
        self.bank = np.stack(bank).astype(np.float32)
        self.dim = scales * orients * grid * grid

    def _prefilter(self, gray: np.ndarray) -> np.ndarray:
        img = np.log1p(gray.astype(np.float32))
        img -= cv2.GaussianBlur(img, (0, 0), 6)
        std = np.sqrt(cv2.GaussianBlur(img * img, (0, 0), 6))
        return img / (0.2 + std)

    def embed_images(self, images):
        out = np.zeros((len(images), self.dim), np.float32)
        g = self.grid
        for i, im in enumerate(images):
            gray = cv2.cvtColor(cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            spec = np.fft.fft2(self._prefilter(gray))
            resp = np.abs(np.fft.ifft2(spec[None] * self.bank))  # (F, S, S)
            pooled = resp.reshape(len(self.bank), g, self.size // g, g, self.size // g).mean(axis=(2, 4))
            out[i] = pooled.reshape(-1)
        return l2n(out)


class ColorHist(Embedder):
    dim = 16 * 4 * 4
    batch_size = 128

    def embed_images(self, images):
        out = np.zeros((len(images), self.dim), np.float32)
        for i, im in enumerate(images):
            hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
            h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
            out[i] = np.sqrt(h / max(h.sum(), 1))
        return l2n(out)


class TinyImage(Embedder):
    dim = 16 * 16 * 3
    batch_size = 256

    def embed_images(self, images):
        out = np.zeros((len(images), self.dim), np.float32)
        for i, im in enumerate(images):
            small = cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab -= lab.reshape(-1, 3).mean(0)
            out[i] = lab.reshape(-1)
        return l2n(out)
