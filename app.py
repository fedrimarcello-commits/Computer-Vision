import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

MODEL_DIR = Path(__file__).resolve().parent / "model"
EVAL_DIR = MODEL_DIR / "evaluasi"
CROP_MAX = 384
HIJAU, MERAH = "#24663d", "#9b2c2c"


def ke_tensor(im):
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0


def potong_jamur(im, box, margin):
    W, H = im.size
    x1, y1, x2, y2 = map(float, box)
    s = min(max(x2 - x1, y2 - y1) * (1 + 2 * margin), max(W, H))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1 = min(max(0.0, cx - s / 2), max(0.0, W - s))
    ny1 = min(max(0.0, cy - s / 2), max(0.0, H - s))
    crop = im.crop((int(nx1), int(ny1), int(min(W, nx1 + s)), int(min(H, ny1 + s))))
    crop.thumbnail((CROP_MAX, CROP_MAX))
    return crop


def ke_input_classifier(crop, size):
    # Resize + CenterCrop, sama seperti transform_uji di notebook
    w, h = crop.size
    nw, nh = (size, int(size * h / w)) if w < h else (int(size * w / h), size)
    left, top = round((nw - size) / 2), round((nh - size) / 2)
    return ke_tensor(crop.resize((nw, nh), Image.BILINEAR).crop((left, top, left + size, top + size)))


def letterbox(im, size):
    w, h = im.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    return ke_tensor(canvas), r, px, py


def nms(boxes, scores, iou_max=0.7):
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) < iou_max]
    return keep


def baca_output_yolo(out, conf_min=0.05):
    pred = out[0].T  # tiap baris: cx, cy, w, h, skor
    skor = pred[:, 4:].max(1)
    pred, skor = pred[skor >= conf_min], skor[skor >= conf_min]
    cx, cy, w, h = pred[:, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = nms(boxes, skor)
    return boxes[keep], skor[keep]


def overlay_cam(x, cam, alpha=0.45):
    base = (x[0].transpose(1, 2, 0) * 255).astype(np.uint8)
    h, w = base.shape[:2]
    peta = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    c = np.asarray(peta, np.float32) / 255
    jet = np.stack([np.clip(1.5 - np.abs(4 * c - k), 0, 1) for k in (3, 2, 1)], -1) * 255
    return Image.fromarray((alpha * jet + (1 - alpha) * base).astype(np.uint8))


@dataclass
class Hasil:
    box: tuple
    det_conf: float
    species: str
    species_conf: float
    top3: list
    tox_prob: float
    layak: bool
    alasan: str
    crop: Image.Image
    gradcam: Image.Image


class CekJamur:
    def __init__(self, folder=MODEL_DIR):
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
        self.version = labels.get("version", "?")
        self.species = [s["name"] for s in labels["species"]]
        self.edible = np.array([s["edible"] for s in labels["species"]])
        self.high_risk = np.array([s["genus_high_risk"] for s in labels["species"]])

        self.det_size = cfg["detector"]["input_size"]
        self.cls_size = cfg["classifier"]["input_size"]
        self.margin = cfg["crop"]["margin"]
        self.tau_det = cfg["detector"]["conf_threshold"]
        self.tau_species = cfg["decision"]["tau_species"]
        self.tau_tox = cfg["decision"]["tau_tox"]

        opsi = ort.SessionOptions()
        opsi.log_severity_level = 3
        cpu = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(folder / cfg["detector"]["file_onnx"]), opsi, providers=cpu)
        self.cls = ort.InferenceSession(str(folder / cfg["classifier"]["file_onnx"]), opsi, providers=cpu)

    def putuskan(self, probs, tox, det_conf):
        top = int(np.argmax(probs))
        if det_conf < self.tau_det:
            return False, "Jamur tidak terdeteksi dengan jelas pada foto, sehingga ditandai Non-Edible."
        if not self.edible[top]:
            return False, "Jenis ini tergolong tidak layak konsumsi."
        if tox >= self.tau_tox or float(probs[~self.edible].sum()) >= self.tau_tox:
            return False, "Peluang beracun melebihi ambang batas."
        if float(probs[top]) < self.tau_species:
            return False, "Keyakinan terhadap jenis di bawah ambang batas, sehingga ditandai Non-Edible."
        if self.high_risk[top]:
            return False, "Genus ini memiliki kerabat yang mematikan, misalnya Amanita, sehingga selalu ditandai Non-Edible."
        return True, "Jenis dikenali sebagai jamur konsumsi dengan keyakinan tinggi."

    def periksa(self, im, maks_jamur=1):
        W, H = im.size
        x, r, px, py = letterbox(im, self.det_size)
        boxes, scores = baca_output_yolo(self.det.run(None, {"images": x})[0])
        if len(boxes):
            boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, W)
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, H)
        else:
            boxes, scores = np.array([[0, 0, W, H]], np.float32), np.array([0.0], np.float32)

        hasil = []
        for box, skor in zip(boxes[:maks_jamur], scores[:maks_jamur].tolist()):
            if hasil and skor < self.tau_det:
                break
            crop = potong_jamur(im, box, self.margin)
            x = ke_input_classifier(crop, self.cls_size)
            probs, tox, cam, _ = self.cls.run(None, {"image": x})
            probs, tox = probs[0], float(tox[0])
            layak, alasan = self.putuskan(probs, tox, skor)
            top3 = [(self.species[i], float(probs[i]), bool(self.edible[i])) for i in np.argsort(-probs)[:3]]
            hasil.append(Hasil(tuple(box.tolist()), skor, top3[0][0], top3[0][1], top3, tox, layak, alasan,
                               crop, overlay_cam(x, cam[0])))
        return hasil


st.set_page_config(page_title="Cek Jamur")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stDecoration"] {display:none}
header[data-testid="stHeader"] {background:transparent}
.block-container {padding-top:2.5rem; padding-bottom:3rem; max-width:760px}
h1 {font-weight:600; letter-spacing:-0.5px; margin-bottom:0}
.sub {color:#6b7069; margin:.25rem 0 1.5rem}
.status {display:inline-block; padding:2px 10px; border-radius:4px; font-size:.8rem; font-weight:600;
         letter-spacing:.3px; border:1px solid}
.edible {color:#24663d; background:#eef5f0; border-color:#cfe3d5}
.non-edible {color:#9b2c2c; background:#faefef; border-color:#efd3d3}
.jenis {font-size:1.35rem; font-style:italic; font-weight:500; margin:.5rem 0 .1rem}
.muted {color:#6b7069; font-size:.9rem; margin:0}
.note {color:#6b7069; font-size:.85rem; border-left:2px solid #d9d9d4; padding-left:.75rem; margin:.5rem 0 1.25rem}
.label {font-size:.85rem; font-weight:600; color:#3b3f3a; margin:1rem 0 .25rem}
[data-testid="stMetricValue"] {font-size:1.4rem}
</style>""", unsafe_allow_html=True)

st.markdown("<h1>Cek Jamur</h1>", unsafe_allow_html=True)
st.markdown('<p class="sub">Identifikasi jenis jamur dari foto beserta perkiraan status konsumsinya.</p>',
            unsafe_allow_html=True)

if not (MODEL_DIR / "config.json").exists():
    st.error("Model belum tersedia di folder `model/`. Jalankan notebook latih_model.ipynb terlebih dahulu.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    return CekJamur()


model = muat_model()
tab_cek, tab_hasil = st.tabs(["Periksa", "Evaluasi Model"])

with tab_cek:
    sumber = st.radio("Sumber foto", ["Unggah", "Kamera"], horizontal=True, label_visibility="collapsed")
    if sumber == "Unggah":
        berkas = st.file_uploader("Foto jamur", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    else:
        berkas = st.camera_input("Foto jamur", label_visibility="collapsed")
    banyak = st.checkbox("Periksa lebih dari satu jamur dalam foto")
    st.markdown('<p class="note">Hasil ini perkiraan dari foto, bukan jaminan aman dikonsumsi. '
                'Pastikan ke ahli sebelum mengonsumsi jamur liar.</p>', unsafe_allow_html=True)

    if berkas:
        foto = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        with st.spinner("Memeriksa foto..."):
            hasil = model.periksa(foto, maks_jamur=3 if banyak else 1)

        gambar = foto.copy()
        draw = ImageDraw.Draw(gambar)
        tebal = max(3, gambar.width // 200)
        for i, h in enumerate(hasil, 1):
            if h.det_conf > 0:
                warna = HIJAU if h.layak else MERAH
                draw.rectangle(h.box, outline=warna, width=tebal)
                draw.text((h.box[0] + tebal + 2, h.box[1] + tebal + 2), str(i), fill=warna)
        st.image(gambar, width="stretch")

        for i, h in enumerate(hasil, 1):
            status = "Edible" if h.layak else "Non-Edible"
            with st.container(border=True):
                if len(hasil) > 1:
                    st.markdown(f'<p class="muted">Jamur {i}</p>', unsafe_allow_html=True)
                st.markdown(f'<span class="status {status.lower()}">{status}</span>'
                            f'<p class="jenis">{h.species}</p>'
                            f'<p class="muted">{h.alasan}</p>', unsafe_allow_html=True)

                c1, c2, c3 = st.columns(3)
                c1.metric("Keyakinan jenis", f"{h.species_conf:.1%}")
                c2.metric("Peluang beracun", f"{h.tox_prob:.1%}")
                c3.metric("Deteksi", f"{h.det_conf:.0%}" if h.det_conf > 0 else "-")

                a, b = st.columns(2)
                a.image(h.crop, caption="Area jamur", width="stretch")
                b.image(h.gradcam, caption="Grad-CAM", width="stretch")

                st.markdown('<p class="label">Kemungkinan jenis</p>', unsafe_allow_html=True)
                for nama, p, edible in h.top3:
                    st.progress(min(1.0, p), text=f"*{nama}*  ·  {p:.1%}  ·  {'edible' if edible else 'non-edible'}")

with tab_hasil:
    f = EVAL_DIR / "hasil_evaluasi.json"
    if not f.exists():
        st.info("Hasil evaluasi belum tersedia. Jalankan notebook latih_model.ipynb terlebih dahulu.")
    else:
        ev = json.loads(f.read_text(encoding="utf-8"))["hasil"]
        st.markdown(f'<p class="muted">Diuji pada {ev["jumlah_foto_test"]} foto dari dataset_uji/test · '
                    f'model versi {model.version}</p>', unsafe_allow_html=True)
        st.write("")
        c = st.columns(4)
        c[0].metric("Akurasi", f"{ev['accuracy']:.2%}")
        c[1].metric("Macro-F1", f"{ev['macro_F1']:.2%}", help="Target ≥ 85%")
        c[2].metric("Recall beracun", f"{ev['recall_poisonous']:.2%}", help="Target ≥ 95%")
        c[3].metric("UPR", f"{ev['UPR']:.2%}",
                    help="Unsafe Pass Rate, target ≤ 2%. Jamur non-edible yang ditandai Edible.")
        c = st.columns(4)
        c[0].metric("Top-5 akurasi", f"{ev['top5_accuracy']:.2%}")
        c[1].metric("YOLO mAP50", f"{ev['mAP50']:.1%}", help="Target ≥ 80%. Kotak uji dari OWLv2.")
        c[2].metric("Recall edible", f"{ev['recall_edible']:.2%}", help="Jamur edible yang ditandai Edible.")
        c[3].metric("OOD-UPR", f"{ev['OOD_UPR']:.2%}",
                    help="Target ≤ 5%. Spesies di luar data latih yang ditandai Edible.")

        target = {"mAP50": ("≥", 0.80), "macro_F1": ("≥", 0.85), "recall_poisonous": ("≥", 0.95),
                  "UPR": ("≤", 0.02), "OOD_UPR": ("≤", 0.05)}
        tabel = []
        for k, v in ev.items():
            baris = {"Metrik": k, "Hasil": round(v, 4) if isinstance(v, float) else v, "Target": "", "Tercapai": ""}
            if k in target:
                tanda, batas = target[k]
                lolos = v >= batas if tanda == "≥" else v <= batas
                baris.update(Target=f"{tanda} {batas}", Tercapai="Ya" if lolos else "Tidak")
            tabel.append(baris)
        with st.expander("Tabel metrik"):
            st.dataframe(pd.DataFrame(tabel), hide_index=True, width="stretch")

        grafik = {
            "Training klasifikasi": EVAL_DIR / "kurva_training_klasifikasi.png",
            "Training YOLO": EVAL_DIR / "kurva_training_yolo.png",
            "Confusion matrix": EVAL_DIR / "confusion_matrix.png",
            "Grad-CAM": EVAL_DIR / "contoh_gradcam.png",
            "Crop": EVAL_DIR / "contoh_crop.png",
        }
        grafik = {judul: g for judul, g in grafik.items() if g.exists()}
        if grafik:
            st.markdown('<p class="label">Grafik</p>', unsafe_allow_html=True)
            for tab, g in zip(st.tabs(list(grafik)), grafik.values()):
                tab.image(str(g), width="stretch")

        tertukar = EVAL_DIR / "pasangan_paling_tertukar.csv"
        if tertukar.exists():
            with st.expander("Pasangan spesies yang paling sering tertukar"):
                st.dataframe(pd.read_csv(tertukar), hide_index=True, width="stretch")
        per_spesies = EVAL_DIR / "laporan_per_spesies.csv"
        if per_spesies.exists():
            with st.expander("Precision, recall, dan F1 per spesies"):
                st.dataframe(pd.read_csv(per_spesies, index_col=0).round(3), width="stretch")
