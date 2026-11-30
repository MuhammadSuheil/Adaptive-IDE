"""Batch 09 · inferensi gerbang Zero Load (Tahap 1) dari JSON (tanpa scikit-learn, hanya numpy).

Alur bertingkat di IDE:
    gate = ZeroGate.load("models/batch-09/final_model/b9_zero_gate.json")
    p_zero = gate.predict_window(window, history_reference)   # satu window 15 s
    if p_zero >= gate.threshold:   → Zero Load (tidak diteruskan ke model overload)
    else:                          → window diteruskan ke model B8 (models/batch-08/final_model/b8_inference.py)

Untuk satu tugas/segmen, `gate.is_zero_unit(p_list)` mengikuti aturan evaluasi: Zero bila ≥ 50% window-nya Zero.
Model overload B8 dihitung hanya dari window yang tidak ditandai Zero.

`window`: dict fitur sensor (lihat `gate.features`). Window yang tidak lolos gerbang kualitas (Tahap 0, aturan
good/acceptable dataset) tidak dinilai sama sekali.
`history_reference`: dict median fitur dari ≤12 window good/acceptable disjoint pada sesi yang sama yang berakhir
sebelum window ini dimulai (minimal 3). Isi None bila belum tersedia (misalnya di awal sesi); model memakai fallback
yang sama dengan saat training.
"""

import json
from pathlib import Path

import numpy as np


def _robust(x, med, iqr):
    x = np.where(np.isfinite(x), x, med)
    return np.clip((x - med) / iqr, -10.0, 10.0)


class ZeroGate:
    def __init__(self, spec):
        self.spec = spec
        self.features = spec["features"]
        self.threshold = spec["threshold"]
        self.unit_zero_fraction = spec["unit_zero_fraction"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def design(self, X, ref=None):
        """X: array (n, n_fitur) sesuai urutan `features`; ref: array (n, n_fitur) median riwayat atau None."""
        s = self.spec
        X = np.atleast_2d(np.asarray(X, float))
        blocks = [_robust(X, np.array(s["robust_median"]), np.array(s["robust_iqr"]))]
        if s["normalization"] == "hybrid":
            fb = np.array(s["history_fallback"])
            r = np.full_like(X, np.nan) if ref is None else np.atleast_2d(np.asarray(ref, float))
            r = np.where(np.isfinite(r), r, fb)
            blocks.append(_robust(X - r, np.array(s["delta_robust_median"]), np.array(s["delta_robust_iqr"])))
        return np.hstack(blocks)

    def predict_proba(self, X, ref=None):
        z = self.design(X, ref) @ np.array(self.spec["coef"]) + self.spec["intercept"]
        return 1.0 / (1.0 + np.exp(-z))

    def predict_window(self, window, history_reference=None):
        x = [window.get(f, np.nan) for f in self.features]
        ref = None if history_reference is None else [history_reference.get(f, np.nan) for f in self.features]
        return float(self.predict_proba([x], None if ref is None else [ref])[0])

    def is_zero_unit(self, window_probs):
        flags = np.asarray(window_probs, float) >= self.threshold
        return bool(flags.mean() >= self.unit_zero_fraction) if len(flags) else False
