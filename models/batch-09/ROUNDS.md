# Batch 09 · Riwayat Ronde

Seleksi konfigurasi dan ambang selalu dilakukan di inner-LOPO, dan hanya prediksi outer yang dilaporkan. Model utama setiap ronde ditetapkan sebelum run: LogReg supervised, Zero = pre_task / rest / rating / post_task, ambang Youden.

## Ronde 1 · `exp01_hierarchical` (normalisasi global)

**Pilihan konfigurasi Tahap 1:**
- fitur `core9` / `core9_head4`;
- skala robust global;
- LogReg C 0,1 / 1,0;
- Isolation Forest;
- One-Class SVM nu 0,1 / 0,25.

| Hasil | Nilai |
|---|---|
| AUC Tahap 1 (LogReg / IF / OC-SVM) | 0,806 / 0,625 / 0,616 |
| Macro-F1 tiga kelas (utama) | 0,612 (B8 saja 0,419) |
| Episode tugas yang dialihkan ke Zero | 31 dari 126 |

**Masalah yang ditemukan.** Kesalahan menumpuk pada peserta tertentu. Proporsi window kerja yang ditandai Zero:

| Peserta | Proporsi |
|---|---:|
| Rafi | 100% |
| irfan | 67% |
| raina | 66% |
| Ramadhan | 50% |

Artinya model membedakan *orang* yang tingkat dasar fisiologinya mirip kondisi istirahat, bukan kondisi sesaat. Pola yang sama ditemukan di Batch 08, di mana normalisasi hybrid terpilih di 17/17 fold.

## Ronde 2 · `exp02_hybrid` (final)

**Perubahan.** Pilihan normalisasi ditambah `hybrid`: skala robust global ditambah selisih terhadap median ≤12 window good/acceptable sebelumnya pada sesi yang sama (kausal, tersedia real-time). Pilihan normalisasi tetap dibuat di inner-LOPO. Hal lain tidak berubah.

| Hasil | Nilai |
|---|---|
| Normalisasi terpilih | hybrid di 17/17 fold (ketiga pendekatan) |
| AUC Tahap 1 (LogReg / IF / OC-SVM) | **0,909** / 0,824 / 0,853 |
| Macro-F1 tiga kelas (utama) | **0,663** (CI 0,55–0,76) |
| Episode tugas yang dialihkan ke Zero | 17 dari 126 (2 overload) |
| Salah-Zero Rafi / irfan / raina / Ramadhan | 22% / 42% / 23% / 21% |

**Catatan.** Ronde 2 dirancang setelah melihat hasil ronde 1, sehingga angkanya mungkin sedikit optimistis. Ronde 1 disimpan utuh sebagai pembanding.
