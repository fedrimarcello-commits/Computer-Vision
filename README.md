Isi folder
app.py               aplikasi Streamlit
latih_model.ipynb    notebook untuk melatih dan menguji model
requirements.txt     paket yang dibutuhkan aplikasi
model/               model hasil training (.onnx) dan konfigurasinya
model/evaluasi/      hasil evaluasi: metrik, confusion matrix, kurva training, contoh Grad-CAM
dataset_uji/demo/    10 foto contoh untuk mencoba aplikasi
.streamlit/          pengaturan tampilan Streamlit

Menjalankan aplikasi

Butuh Python 3.10 ke atas. Dari folder ini:
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

Setelah itu buka `http://localhost:8501` di browser. Aplikasi jalan di CPU, tidak perlu GPU atau internet.

Kalau PowerShell menolak menjalankan `activate`, langsung pakai:
.venv\Scripts\streamlit run app.py


Melatih ulang model
serta GPU. Paket tambahan untuk training:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install timm ultralytics transformers onnx scikit-learn matplotlib jupyter
```

Jalankan semua sel di `latih_model.ipynb`. Model baru akan tersimpan ke folder `model/` dan menimpa model yang lama.
