# Deteksi helm pengendara dan penumpang

Pipeline deteksi kepala memakai dua kelas. ID 0 berarti `with_helmet`, ID 1 berarti `without_helmet`. Keempat JPG dari folder induk dipakai sebagai data inferensi nyata. Lihat [sampel masukan](runs/samples.jpg). Ukurannya 678×452, 640×427, 750×500, dan 700×395 piksel.

## Data yang dipertimbangkan

| Dataset | Gambar menurut penerbit | Kelas | Lisensi yang dicantumkan |
|---|---:|---|---|
| [Helmet Detection, Kaggle](https://www.kaggle.com/datasets/andrewmvd/helmet-detection) | 764 | With Helmet, Without Helmet, Pascal VOC | CC0 menurut API Kaggle |
| [CCTV Motorcycles Helmets 6–7 PM, Roboflow](https://universe.roboflow.com/motorcycleshelmets67pm/cctv-motorcycles-helmets-6-7pm) | 2.195 | 20 nama, termasuk full face, half face, No Helmet dan rider | CC BY 4.0 |
| [Traffic Helmet Violation, Hugging Face](https://huggingface.co/datasets/thundarstrom/traffic-helmet-violation) | 42.559 diklaim di kartu | helmet, no_helmet | CC BY 4.0 |

Baseline memakai Kaggle karena anotasi kepalanya cocok dan ukuran dataset memungkinkan iterasi lokal. Kandidat Roboflow memerlukan audit kotak kepala vs seluruh pengendara. Halaman Hugging Face menampilkan ukuran repositori 2,63 kB sehingga ketersediaan gambar belum terverifikasi.

## Instalasi dan eksekusi

Gunakan PowerShell dari folder `helmet-detection`. Python 3.11, Windows x64. Instal dahulu wheel CUDA karena build CPU juga memenuhi persyaratan versi torch. [Indeks resmi PyTorch](https://pytorch.org/get-started/previous-versions/) · [YOLO26](https://docs.ultralytics.com/models/yolo26/) · [Ultralytics di PyPI](https://pypi.org/project/ultralytics/).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch,ultralytics; print(torch.__version__,torch.cuda.is_available(),ultralytics.__version__)"
python src/download_data.py
python src/prepare_dataset.py
python src/train.py
python src/evaluate.py --weights runs/helmet/weights/best.pt
python src/predict.py --source .. --weights runs/helmet/weights/best.pt --out runs/lokal --conf 0.25 --iou 0.7 --imgsz 640
```

Jika unduhan memerlukan autentikasi, buat kredensial lewat Kaggle Settings → API. Untuk key lama gunakan environment `KAGGLE_USERNAME` dan `KAGGLE_KEY`. Alternatifnya unduh ZIP lewat tombol Download pada halaman dataset, simpan ke `raw/helmet.zip`, lalu jalankan downloader untuk ekstraksi. Argumen `--sha256` memverifikasi versi arsip yang sama.

Persiapan membaca XML VOC atau ekspor YOLO dengan `data.yaml`, direktori `images` dan `labels`. Untuk menggabungkan ekspor gunakan `--roots raw/kaggle raw/ekspor`. Mapping nama eksplisit ada di `src/prepare_dataset.py`. Baris identik disatukan. Gambar dengan label rusak dikarantina dari split. pHash 64 bit dengan jarak Hamming ≤5 menyaring gambar serupa dan salinan foto inferensi. Varian bernama `.rf.` dengan stem sama tetap satu grup. Stratifikasi memakai empat strata kehadiran kelas dan kuota 70/20/10, seed 42. Periksa `dataset/manifest.json` dan `dataset/stats.json`. Foto berbeda dari kamera yang sama masih bisa lolos pHash. Untuk data video, kelompokkan menurut rekaman sebelum memakai hasil untuk klaim generalisasi kamera baru.

Training mulai dari bobot COCO YOLO26s, resolusi 640, maksimum 100 epoch, patience 30, batch otomatis pada CUDA, cosine LR, AMP, optimizer auto dan penghentian mosaic pada 10 epoch terakhir. Cache RAM bersifat opsional lewat `--cache`. Ketika rasio box train melebihi 2:1, gambar berisi kelas minoritas disampling dua kali. Untuk melanjutkan training terputus gunakan `python src/train.py --resume runs/helmet/weights/last.pt`. Parameter efektif dan kurva ada di folder run. Setelah konfigurasi berubah, pilih checkpoint memakai val. Gunakan test hanya setelah pilihan final.

Evaluasi menyimpan `metrics.json` dengan presisi float asli, confusion matrix, kurva PR/F1, dan `errors.csv`. Contoh FP/FN menggunakan ambang confidence 0,25 serta matching IoU 0,5 per kelas. Kurva AP memakai rentang confidence mulai 0,001. Kotak oranye pada contoh berarti FP, merah berarti FN. Tinjau kepala kecil, malam, penghalang, dan beberapa orang pada satu motor. Untuk kepala kecil, bandingkan resolusi 960 pada val; turunkan batch bila memori penuh.

Inferensi menyimpan foto anotasi, `results.csv` dalam koordinat piksel xyxy, serta `summary.csv` dengan jumlah deteksi tanpa helm termasuk nol. Penghitungan bersifat per foto. Untuk pseudo-label jalankan:

```powershell
python src/predict.py --source .. --weights runs/helmet/weights/best.pt --conf 0.65 --pseudo --out runs/review_lokal
```

Impor `review/images`, `review/labels`, dan `review/data.yaml` sebagai dataset YOLO ke Roboflow. Koreksi kotak, kelas, dan setiap kepala yang terlewat. Pisahkan foto untuk fine-tuning dari foto yang tetap digunakan sebagai holdout lokal. Untuk eksperimen baru dengan data terkoreksi, gunakan folder dataset baru dan arahkan `--exclude` ke folder holdout tersisa. Simpan split test baseline tetap untuk perbandingan langsung. Pseudo-label mentah belum menjadi ground truth.

## Baseline lokal yang disiapkan

Arsip Kaggle versi 1 memiliki SHA-256 `93a22ff3062f1fb3334d36ca15b7f572e522793e6cd7b6e56ed4a592ffa6729a`. Bobot awal YOLO26s memiliki SHA-256 `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`. Arsip berisi 764 XML dengan 962 box With Helmet dan 489 box Without Helmet. [Contoh anotasi asli](runs/annotation_samples.jpg) menunjukkan sepeda dan sepeda motor. Metrik domain ini mencakup keduanya.

| Split | Gambar unik | with_helmet | without_helmet |
|---|---:|---:|---:|
| Train | 419 | 524 | 274 |
| Val | 120 | 161 | 69 |
| Test | 60 | 70 | 34 |

Filter menyisihkan 150 gambar duplikat/serupa dan 15 yang gagal validasi. Rasio box train di bawah 2:1 sehingga oversampling otomatis tidak aktif. Gunakan `python src/inspect_data.py --source ..` untuk membuat ulang lembar sampel dan laporan perangkat.

## Perbandingan sebelum dan sesudah

Setelah training, jalankan inferensi pada foto asli dan montase secara terpisah. Susunan berdampingan memakai foto asli di kiri, hasil deteksi di kanan. Pengubahan ukuran pada montase dapat mengubah jumlah deteksi.

```powershell
python src/compare.py --source .. --predictions runs/lokal
python src/predict.py --source runs/samples.jpg --weights runs/helmet/weights/best.pt --out runs/montase
python src/compare.py --source runs/samples.jpg --predictions runs/montase
```
