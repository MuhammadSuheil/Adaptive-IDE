# Batch 09 · Klasifikasi Bertingkat Zero Load → Overload / Non-Overload

Batch ini menambahkan kelas **Zero Load** (tidak sedang mengerjakan soal) di depan model overload Batch 08:

**Tahap 0** gerbang kualitas (poor → tidak dinilai) → **Tahap 1** Zero vs bekerja → **Tahap 2** model B8 (A-ens / B3) tanpa perubahan.

Konsep "anomali" dari notebook [`batch-01/EyeHeartCognitiveLoad ANOMALY.ipynb`](../batch-01/EyeHeartCognitiveLoad%20ANOMALY.ipynb) (Isolation Forest / One-Class SVM) diuji sebagai pembanding di Tahap 1. Evaluasi memakai nested LOPO 17 peserta V4.

| Dokumen | Isi |
|---|---|
| [SUMMARY.md](SUMMARY.md) | Laporan lengkap: dataset, pipeline, hasil, keterbatasan, rekomendasi |
| [ROUNDS.md](ROUNDS.md) | Riwayat dua ronde dan alasan perubahannya |
| [Laporan docx](../reports/Laporan_Eksperimen_Batch_09.docx) | Versi formal dari SUMMARY |

## Dataset

| Kelas | Sumber | Label dibentuk di kode |
|---|---|---|
| Overload / Non-Overload | **V4** `v4_self_reported_rating` (126 episode, 17 peserta) | rating ≥ 7 / rating 1–6 (sama dengan B8) |
| Zero Load | v2 `all_data.csv` 15 s | Window good/acceptable tanpa porsi `active_task`, fase pre_task / rest / rating / post_task. Feedback hanya uji sensitivitas |
| Window bekerja (training Tahap 1) | v2 `all_data.csv` 15 s | `active_task` good/acceptable, 22 peserta |

## Isi folder

| Folder | Isi |
|---|---|
| `exp01_hierarchical/` | Ronde 1: Tahap 1 dengan normalisasi global. Notebook (sudah dieksekusi) dan output |
| `exp02_hybrid/` | **Ronde 2 (final)**: + normalisasi hybrid (riwayat sesi kausal). Notebook dan output |
| `figures/` | Grafik ronde 2 yang dipakai di SUMMARY dan docx (salinan dari `exp02_hybrid/outputs/*/figures`) |
| `final_model/` | Gerbang Zero untuk IDE: `b9_zero_gate.json`, `b9_inference.py` (numpy), `verification.json` |

Setiap run berisi:
- `stage1_*`: skor outer per window, log seleksi, metrik, rincian per peserta;
- `end_to_end_metrics.csv` dan `units_*.csv`: prediksi per episode atau segmen;
- `stage2_window_scores.csv.gz`;
- `manifest.json`: hash input, verifikasi reproduksi B8, CI bootstrap, environment.

## Catatan eksekusi

- **Lokasi:** dijalankan lokal 30 November 2026, Python 3.14, scikit-learn 1.7.2 (versi sama dengan B8), di venv `models/batch-09/.venv`. Folder venv tidak masuk Git.
- **Notebook mandiri:** kode bersama B8 diinline tanpa perubahan. Notebook membaca `models/batch-08/exp02_nested_main/outputs/nested_round3_*` untuk parameter ensemble, kalibrasi, dan ambang B8.
- **Verifikasi otomatis:** run berhenti bila Tahap 2 tanpa penyaringan tidak mereproduksi prediksi B8.
- **Waktu jalan:** ±2 menit (exp01) dan ±3 menit (exp02) pada 12 core.

## Memakai gerbang Zero

```python
import sys
sys.path.insert(0, "models/batch-09/final_model")
sys.path.insert(0, "models/batch-08/final_model")
from b9_inference import ZeroGate
from b8_inference import OverloadModel

gate = ZeroGate.load("models/batch-09/final_model/b9_zero_gate.json")
overload = OverloadModel.load("models/batch-08/final_model/b8_overload_model.json")

p_zero = gate.predict_window(window, history_reference)   # window lolos gerbang kualitas
if p_zero >= gate.threshold:
    state = "Zero Load"
else:
    ...  # kumpulkan window bukan-Zero tugas berjalan → overload.predict_episode(...)
```

Lihat [SUMMARY.md §7–8](SUMMARY.md#7-rekomendasi) untuk ambang alternatif dan aturan yang disarankan agar alarm overload tidak terhapus oleh gerbang Zero.
