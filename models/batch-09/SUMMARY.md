# Laporan Batch 09 — Klasifikasi Bertingkat: Zero Load → Overload / Non-Overload

Tanggal eksekusi: 30 November 2026 · Eksekusi lokal (Python 3.14, scikit-learn 1.7.2) · Kedua notebook berjalan tanpa error.

## 1. Ringkasan

Batch 09 menambahkan kelas ketiga, **Zero Load**, di depan model overload Batch 08. Hasilnya adalah alur bertingkat: data yang tidak layak tidak dinilai, window tanpa pengerjaan soal dikenali sebagai Zero Load, dan sisanya diteruskan ke model B8 tanpa perubahan.

| Sistem (126 episode tugas + 30 segmen Zero, 17 peserta) | Recall Zero | Recall Non-Overload | Recall Overload | Macro-F1 3 kelas | Akurasi |
|---|---:|---:|---:|---:|---:|
| B8 saja (tanpa Tahap 1) | 0,00 | 0,80 | 0,74 | 0,419 | 63,5% |
| **Bertingkat ronde 2 (model utama)** | **0,80** | 0,70 | 0,65 | **0,663** (CI 0,55–0,76) | **71,2%** |
| Bertingkat ronde 2, ambang hemat (≤10% window kerja ditandai Zero) | 0,70 | 0,77 | 0,65 | 0,676 | 73,7% |
| Tahap 1 sempurna (batas atas) | 1,00 | 0,80 | 0,74 | 0,805 | 82,7% |

Angka diukur dengan **nested leave-one-participant-out (LOPO)**: setiap peserta dinilai oleh model yang tidak pernah melihat datanya, termasuk saat memilih konfigurasi dan ambang.

- **Zero Load dapat dikenali dari sensor.** AUC Tahap 1 per window 0,909 (CI 0,85–0,96). Model supervised mengungguli konsep one-class dari notebook ANOMALY Batch 01 (Isolation Forest 0,824, One-Class SVM 0,853).
- **Sistem tiga kelas jauh lebih baik daripada B8 saja.** Macro-F1 naik +0,24 (CI +0,18 s.d. +0,31). Tanpa Tahap 1, 10 dari 30 segmen istirahat ikut memicu alarm overload; dengan Tahap 1 tinggal 2.
- **Harganya adalah kehilangan kecil pada deteksi overload.** Dua episode overload (dari 23) salah masuk Zero. Untuk model IDE B3: overload tertangkap 19 → 18 dari 23, alarm palsu 15 → 13 dari 103, balanced accuracy 0,840 → 0,828.
- **Normalisasi terhadap riwayat sesi sendiri (hybrid) adalah kuncinya.** Pada ronde 1 (normalisasi global) model mengenali *orang*, bukan kondisi. Seluruh window kerja Rafi ditandai Zero. Normalisasi hybrid menurunkan kesalahan itu dan menaikkan AUC 0,806 → 0,909.
- **Feedback bukan Zero Load.** Bila fase feedback ikut dihitung sebagai Zero, AUC turun ke 0,713, karena fisiologi peserta masih terbawa soal yang baru selesai.

> Catatan interpretasi. Kelas Zero kecil: 66 window (30 segmen, median 2 window) dari 15 peserta di evaluasi, 87 window dari 22 peserta untuk training. Ronde 2 dirancang setelah melihat hasil ronde 1 (lihat [ROUNDS.md](ROUNDS.md)). Angka ini adalah bukti kelayakan, bukan kinerja yang dijamin pada pengguna baru.

## 2. Latar dan pertanyaan

Notebook lama [`batch-01/EyeHeartCognitiveLoad ANOMALY.ipynb`](../batch-01/EyeHeartCognitiveLoad%20ANOMALY.ipynb) mencoba *novelty detection*. Isolation Forest dan One-Class SVM dilatih pada window Medium+High, lalu Low (soal easy) dianggap anomali. Hasilnya gagal: recall Low 5–35%, di bawah tebakan konstan. Bagian novelty dan klasifikasi biner di notebook itu juga tidak pernah dirangkai menjadi satu alur. Batch 01–08 tidak lagi memakai deteksi anomali.

Sebelum Batch 09, opsi "anomali" diuji cepat (LOPO, per window):

| Opsi anomali | Isolation Forest | LogReg supervised | Keputusan |
|---|---:|---:|---|
| Window kualitas poor | 0,52 | — | Bukan nilai aneh, tetapi data hilang. Tangani dengan aturan (Tahap 0) |
| Rating 1–2 | 0,51 | 0,54 | Tidak terbedakan dari rating 3–6; sama dengan kegagalan notebook lama |
| **Fase tanpa tugas** | 0,67 | 0,80 | **Dipakai sebagai Zero Load** |

Pertanyaan Batch 09: apakah Zero Load dapat dikenali dari sensor saja, dan apakah alur bertingkat merusak deteksi overload B8?

## 3. Dataset

| Kelas | Sumber | Isi | Unit evaluasi |
|---|---|---|---|
| **Overload** | V4 `v4_self_reported_rating` (rating ≥ 7) | 707 window | 23 episode, 12 peserta |
| **Non-Overload** | V4 (rating 1–6) | 986 window | 103 episode, 17 peserta |
| **Zero Load** | v2 `all_data.csv` 15 s, window tanpa porsi `active_task` dengan fase pre_task / rest / rating / post_task | 66 window peserta V4 + 21 window 5 peserta tambahan | 30 segmen, 15 peserta |
| Zero + feedback (sensitivitas) | v2, ditambah fase feedback | 187 + 65 window | 80 segmen |

- **Window bekerja untuk melatih Tahap 1:** seluruh window v2 `active_task` good/acceptable, yaitu 4.273 window dari 22 peserta. Window yang dinilai hanya window V4 peserta outer.
- **Peserta tambahan:** 5 peserta di luar V4 (Alif, Mon, Shakilla, bangsur, ihsan) selalu ikut training dan tidak pernah dinilai, sama seperti prior auxiliary B8.
- **Window campuran tidak dipakai:** window yang mencampur fase tugas dan non-tugas dikeluarkan dari training maupun evaluasi.

**Tahap 0 (gerbang kualitas).** Data sudah dikurasi dengan aturan good/acceptable saat dataset dibangun. Di IDE nyata, aturan yang sama harus dijalankan sebelum model:

| Audit gerbang kualitas | Nilai |
|---|---:|
| Window episode V4 tidak dinilai (poor) | 389 / 2.082 (18,7%) |
| Tingkat poor Non-Overload / Overload | 24,7% / 8,5% |
| Episode yang seluruh window-nya poor (tidak masuk V4) | 24 (2 overload) |
| Kandidat Zero inti yang poor | 111 / 198 (56%) |

Saat istirahat, kualitas sinyal paling sering tidak layak, kemungkinan karena peserta bergerak atau berpaling dari kamera. Kondisi itu tidak dinilai, bukan ditebak sebagai Zero.

## 4. Pipeline

![Pipeline](figures/fig01_pipeline.png)

| Tahap | Isi | Keluaran |
|---|---|---|
| 0 · Gerbang kualitas | Aturan kualitas dataset (cakupan HRV, iris, frame mata) | Poor → *tidak dinilai* |
| 1 · Zero vs bekerja | LogReg (bobot kelas seimbang) per window 15 s. Pembanding: Isolation Forest & One-Class SVM yang dilatih hanya pada window bekerja | Zero Load |
| 2 · Overload | Model B8 A-ens (sensor) dan B3 (sensor + waktu aktif tugas), **tidak diubah** | Overload / Non-Overload |

**Aturan unit.** Sebuah episode atau segmen diprediksi Zero bila ≥ 50% window-nya ditandai Zero. Selain itu, model B8 dihitung hanya dari window yang tidak ditandai Zero.

**Evaluasi nested LOPO pada 17 peserta V4.** Untuk setiap peserta outer, pilihan konfigurasi Tahap 1 dibuat dari LOPO di dalam 16 peserta lain (inner AUC), begitu juga ambang. Pilihan konfigurasi mencakup fitur `core9` / `core9_head4`, regularisasi C 0,1 / 1,0, nu One-Class SVM 0,1 / 0,25, dan normalisasi. Ambang Youden (utama) atau "fpr10" dipilih dari skor OOF inner.

**Tahap 2 identik dengan B8.** Model outer B8 di-fit ulang agar window Zero juga punya skor. Parameter ensemble, kalibrasi, dan ambang setiap fold dibaca dari run B8 ronde 3. Verifikasinya:

- Skor window V4 cocok dengan B8 (selisih maksimum 2 × 10⁻⁹).
- Tanpa Tahap 1, prediksi episode identik dengan B8 (selisih ≤ 3 × 10⁻¹¹; AUC A-ens 0,826, B3 0,890).

**Normalisasi hybrid (ronde 2).** Fitur window ditambah selisihnya terhadap median ≤12 window good/acceptable dari sesi yang sama yang berakhir sebelum window itu dimulai. Algoritmenya sama dengan riwayat B8 dan tersedia real-time. Riwayat tersedia untuk 97% window, tetapi hanya 59% window Zero, karena pre_task berada di awal sesi. Bila riwayat kurang dari 3 window, dipakai median training sebagai fallback.

## 5. Hasil

### 5.1 Tahap 1 — Zero vs bekerja (per window, outer)

![ROC Tahap 1](figures/fig02_tahap1_roc.png)

| Pendekatan | Ronde 1 (global) AUC | **Ronde 2 (hybrid) AUC** | Ronde 2 · Youden: recall Zero / window kerja → Zero | Ronde 2 · fpr10 |
|---|---:|---:|---:|---:|
| **LogReg supervised (utama)** | 0,806 | **0,909** (CI 0,85–0,96) | 78,8% / 15,3% | 69,7% / 10,3% |
| One-Class SVM (konsep ANOMALY) | 0,616 | 0,853 | 87,9% / 27,2% | 59,1% / 10,0% |
| Isolation Forest (konsep ANOMALY) | 0,625 | 0,824 | 80,3% / 33,4% | 42,4% / 9,8% |
| LogReg, Zero termasuk feedback | 0,617 | 0,713 | 62,6% / 29,6% | 43,3% / 16,8% |

- **Konfigurasi terpilih:** normalisasi hybrid terpilih di 17/17 fold untuk ketiga pendekatan. Fitur `core9_head4` dengan C = 0,1 terpilih di 15/17 fold.
- **Supervised lebih baik daripada one-class.** Label Zero tersedia, sehingga tidak perlu memperlakukannya sebagai anomali.
- **Tahap 1 tidak mengincar window Overload secara khusus.** Window Overload dan Non-Overload ditandai Zero hampir sama seringnya (15,7% vs 15,0% pada ambang Youden), dan median skor Overload justru paling rendah (gambar di bawah).

![Skor Tahap 1 per kelas](figures/fig05_skor_tahap1_per_kelas.png)

**Efek normalisasi hybrid pada peserta yang bermasalah di ronde 1** (proporsi window kerja yang ditandai Zero):

| Peserta | Ronde 1 | Ronde 2 |
|---|---:|---:|
| Rafi | 100% | 22% |
| irfan | 67% | 42% |
| raina | 66% | 23% |
| Ramadhan | 50% | 21% |
| Andrean | 25% | 34% |

### 5.2 End-to-end tiga kelas

![Recall end-to-end](figures/fig04_recall_end_to_end.png)

![Confusion matrix](figures/fig03_confusion_3kelas.png)

| Varian (Tahap 2 = A-ens) | Recall Zero | Recall Non-Ov. | Recall Ov. | Macro-F1 | Bal. acc 3 kelas | Episode tugas → Zero |
|---|---:|---:|---:|---:|---:|---:|
| B8 saja | 0,00 | 0,80 | 0,74 | 0,419 | 0,512 | 0 |
| Ronde 1 · LogReg Youden | 0,80 | 0,56 | 0,74 | 0,612 | 0,701 | 31 |
| **Ronde 2 · LogReg Youden (utama)** | **0,80** | **0,70** | **0,65** | **0,663** | **0,717** | **17** (2 overload) |
| Ronde 2 · LogReg fpr10 | 0,70 | 0,77 | 0,65 | 0,676 | 0,706 | 9 (2 overload) |
| Ronde 2 · One-Class SVM fpr10 | 0,57 | 0,64 | 0,74 | 0,594 | 0,649 | 20 (0 overload) |
| Ronde 2 · Isolation Forest fpr10 | 0,47 | 0,66 | 0,74 | 0,573 | 0,622 | 17 (0 overload) |
| Tahap 1 sempurna | 1,00 | 0,80 | 0,74 | 0,805 | 0,845 | 0 |

**Dampak pada deteksi overload (126 episode tugas):**

| Model | Tanpa Tahap 1 (= B8) | Dengan Tahap 1 ronde 2 |
|---|---|---|
| A-ens · overload tertangkap / alarm palsu | 17/23 · 21/103 | 15/23 · 16/103 |
| A-ens · balanced accuracy | 0,768 | 0,748 |
| B3 · overload tertangkap / alarm palsu | 19/23 · 15/103 | 18/23 · 13/103 |
| B3 · balanced accuracy | 0,840 | 0,828 |

AUC overload setelah penyaringan tidak dipakai sebagai pembanding. Episode yang dialihkan ke Zero diberi probabilitas 0, sehingga AUC-nya tidak sebanding dengan B8.

**Pola kesalahan model utama:**
- **Overload yang hilang:** dua episode, yaitu satu episode panjang Andrean (57 window, 60% ditandai Zero) dan satu episode Athaya yang hanya berisi 1 window.
- **Non-Overload yang salah masuk Zero:** 15 episode, tersebar di 9 peserta (Rafi 4, irfan 3).
- **Zero yang terlewat:** 6 segmen, semuanya pendek (1–2 window). Dua di antaranya diprediksi Overload.

## 6. Keterbatasan

1. **Kelas Zero kecil dan pendek.** Evaluasi hanya 66 window atau 30 segmen; Andreas dan Sullivan tidak punya data Zero. CI masih lebar.
2. **Ronde 2 dirancang setelah melihat hasil ronde 1.** Normalisasi hybrid dipilih karena pola kesalahan per peserta di ronde 1. Pilihan ini beralasan (B8 menemukan hal yang sama), tetapi angka ronde 2 mungkin sedikit optimistis.
3. **Zero Load di protokol berbeda dengan di IDE nyata.** Fase pre_task, rest, dan rating terjadi di layar khusus CodeArrange. Sebagian sinyal (EAR, iris, head pose) bisa mencerminkan perilaku melihat layar itu, bukan beban kognitif. Di IDE nyata, "tidak sedang mengerjakan tugas" juga bisa diketahui dari aktivitas editor tanpa sensor.
4. **Riwayat sesi tidak selalu ada.** Untuk 41% window Zero (awal sesi), normalisasi hybrid memakai fallback.
5. **B3 tidak dievaluasi pada segmen Zero.** B3 membutuhkan timer tugas yang sedang berjalan, yang tidak ada di luar tugas.
6. **Tidak ada uji permutasi.** Bukti statistik hanya berupa CI bootstrap per peserta. Kohort yang sama juga dipakai sejak Batch 01.

## 7. Rekomendasi

1. **Pakai gerbang Zero sebagai penanda kondisi, bukan pembatal alarm.** Bila timer tugas IDE sedang berjalan, alarm B3 sebaiknya tetap aktif meskipun Tahap 1 menandai Zero. Aturan ini belum diuji, tetapi menghindari hilangnya overload yang terlihat pada §5.2.
2. **Untuk IDE, pertimbangkan ambang hemat (fpr10, ±0,53).** Ambang ini mengalihkan lebih sedikit episode tugas ke Zero (9 vs 17) dengan macro-F1 sedikit lebih tinggi. Model final menyimpan ambang Youden (0,398); ambang dapat diganti di JSON.
3. **Pengambilan data berikutnya perlu mencakup jeda istirahat yang lebih panjang** di dalam sesi (bukan hanya di awal), dengan kualitas kamera yang dijaga. Ini menambah data Zero dan menguji apakah sinyalnya bertahan di luar layar khusus protokol.

## 8. Model gerbang Zero untuk IDE

- [`final_model/b9_zero_gate.json`](final_model/b9_zero_gate.json) berisi LogReg `core9_head4` hybrid (26 kolom desain) yang dilatih ulang pada seluruh 22 peserta (4.360 window, 87 Zero). Ambangnya 0,398, yaitu median ambang Youden inner dari 17 fold.
- Inferensinya numpy murni: [`final_model/b9_inference.py`](final_model/b9_inference.py). Hasilnya identik dengan scikit-learn (selisih 0; [verification.json](final_model/verification.json)). AUC in-sample 0,94 bukan ukuran kinerja.
- Urutan pakai: gerbang kualitas → `ZeroGate.predict_window` → bila bukan Zero, teruskan ke `b8_inference.OverloadModel`.

## 9. Integritas dan reproduksi

| Eksperimen | Run | Isi |
|---|---|---|
| [exp01_hierarchical](exp01_hierarchical/EyeHeartCognitiveLoad.ipynb) | `hier_round1_20261130T112823Z_587226c1` | Ronde 1: Tahap 1 normalisasi global |
| [exp02_hybrid](exp02_hybrid/EyeHeartCognitiveLoad.ipynb) | `hier_round2_20261130T113007Z_f67bc6f2` | **Ronde 2 (final)**: + normalisasi hybrid; sumber model gerbang final dan grafik |

- **Notebook mandiri.** Kode bersama B8 diinline tanpa perubahan. Notebook membaca output `batch-08/exp02_nested_main` ronde 3.
- **Hash input.** Hash SHA-256 input dan interval CI tercatat di `manifest.json` setiap run.
- **Verifikasi bawaan.** Run berhenti dengan error bila Tahap 2 tidak mereproduksi B8.
