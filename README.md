# Klasifikasi Penyakit Paru dari X-ray Dada

## Deskripsi
Aplikasi web untuk mengklasifikasikan X-ray dada ke 4 kelas: COVID, Lung Opacity, Normal, Viral Pneumonia.
Tujuannya membandingkan CNN buatan sendiri dengan transfer learning. Bukan alat diagnosis medis.

Dataset: [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) (Kaggle), sekitar 21 ribu gambar.

## Instalasi
1. Ekstrak dataset ke folder `data/`.
2. `pdm install`, lalu jalankan `training.ipynb`.
3. `pdm run streamlit run app.py`

## Model
- **CNN**: 4 blok Conv-BatchNorm-ReLU-Pooling, dilatih dari nol.
- **MobileNetV2**: bobot ImageNet, latih head lalu fine-tuning 40 layer terakhir.
- **Ensemble**: rata-rata probabilitas keduanya.

Ketidakseimbangan kelas ditangani dengan class weight. Split stratified 70/15/15.

## Hasil dan Analisis
| Model | Accuracy | Macro F1 |
|---|---|---|
| CNN | isi dari metrics.csv | |
| MobileNetV2 | | |
| Ensemble | | |

![CM MobileNetV2](models/cm_MobileNetV2.png)
![CM CNN](models/cm_CNN.png)

Analisis: (tulis model terbaik, kelas yang sering tertukar, dan dugaan penyebabnya)

## Keterbatasan
Gambar tiap kelas berasal dari sumber berbeda, sehingga model bisa mempelajari ciri sumber, bukan penyakitnya.

## Demo
Tautan: (isi setelah deploy)
# UAP_ARMELLA_093
