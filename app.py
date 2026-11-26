
import json
import hashlib
import time
from pathlib import Path
from io import BytesIO

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions,
)


# =========================================================
# 1. KONFIGURASI
# =========================================================

st.set_page_config(
    page_title="AI Fruit Scanner | Pisang Ambon",
    page_icon="🍌",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "banana_model.keras"
LABEL_PATH = BASE_DIR / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)

CATEGORY_INFO = {
    "Unripe": {
        "title": "Pisang Mentah",
        "emoji": "🌱",
        "color": "#16a34a",
        "description": "Model memprediksi pisang berada dalam kategori mentah.",
        "tips": "Pisang dapat diperam lebih lanjut sesuai kebutuhan.",
    },
    "Ripe": {
        "title": "Pisang Matang",
        "emoji": "🍌",
        "color": "#eab308",
        "description": "Model memprediksi pisang berada dalam kategori matang.",
        "tips": "Periksa warna kulit dan tekstur buah sebelum dikonsumsi.",
    },
    "Rotten": {
        "title": "Pisang Busuk",
        "emoji": "⚠️",
        "color": "#ef4444",
        "description": "Model memprediksi pisang memiliki ciri visual kategori busuk.",
        "tips": "Periksa kondisi fisik dan aroma buah secara langsung.",
    },
}


# =========================================================
# 2. SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "basket_ripe": 0,
    "basket_unripe": 0,
    "basket_rotten": 0,
    "prediction_result": None,
    "object_check_result": None,
    "execution_metrics": None,
    "result_image_key": None,
    "basket_notice": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 3. DESAIN CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --green: #078653;
        --green-dark: #064e3b;
        --green-light: #e9f8f0;
        --yellow: #eab308;
        --red: #ef4444;
        --text: #142b23;
        --muted: #64756c;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #f5f8f6;
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(245,248,246,.96);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .stApp p,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"] p {
        color: #142b23;
    }

    .stApp .stCaption,
    .stApp [data-testid="stCaptionContainer"] {
        color: #64756c !important;
        opacity: 1 !important;
    }

    .stApp [data-testid="stRadio"] label,
    .stApp [data-testid="stRadio"] label p {
        color: #142b23 !important;
        opacity: 1 !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }

    .stApp [data-testid="stWidgetLabel"] p {
        color: #142b23 !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }

    .stApp [data-testid="stMetricLabel"],
    .stApp [data-testid="stMetricLabel"] p,
    .stApp [data-testid="stMetricLabel"] label {
        color: #42574c !important;
        opacity: 1 !important;
        font-size: 13px !important;
        font-weight: 700 !important;
    }

    .stApp [data-testid="stMetricValue"] {
        color: #064e3b !important;
        font-size: 26px !important;
        font-weight: 800 !important;
    }

    .stApp div.stButton > button {
        color: #ffffff !important;
        border-radius: 11px;
        min-height: 45px;
        font-weight: 700;
        border: none;
        transition: all .2s ease;
    }

    .stApp div.stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #078653, #10a66a);
        color: #ffffff !important;
    }

    .stApp div.stButton > button[kind="primary"]:hover {
        background: #066b43;
        color: #ffffff !important;
    }

    .stApp div.stButton > button:disabled {
        opacity: .55;
    }

    /* SIDEBAR */

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #062c23, #031d18);
    }

    section[data-testid="stSidebar"] * {
        color: #f0fdf4;
    }

    section[data-testid="stSidebar"] .stCaption {
        color: #c7e3d5 !important;
    }

    .stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    .stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label *,
    .stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
    .stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }

    .stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover,
    .stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover * {
        color: #86efac !important;
        -webkit-text-fill-color: #86efac !important;
    }

    .brand {
        padding: 10px 0 18px;
    }

    .brand-icon {
        font-size: 44px;
    }

    .brand h2 {
        color: white !important;
        font-size: 23px;
        font-weight: 800;
        margin: 5px 0;
    }

    .brand p {
        color: #c7e3d5 !important;
        font-size: 12px;
        line-height: 1.7;
    }

    /* HERO */

    .hero {
        background:
            radial-gradient(
                circle at 90% 20%,
                rgba(74,222,128,.23),
                transparent 30%
            ),
            linear-gradient(115deg, #062f24 0%, #087b4c 100%);
        border-radius: 22px;
        padding: 32px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 12px 32px rgba(6,78,59,.13);
    }

    .pill {
        display: inline-block;
        background: rgba(255,255,255,.15);
        border: 1px solid rgba(255,255,255,.24);
        border-radius: 100px;
        padding: 7px 13px;
        color: white !important;
        font-size: 10px;
        font-weight: 700;
    }

    .hero h1 {
        color: white !important;
        font-size: clamp(27px, 3vw, 39px);
        line-height: 1.25;
        font-weight: 800;
        margin: 14px 0;
    }

    .hero p {
        color: #e0f5e8 !important;
        font-size: 13px;
        line-height: 1.8;
        max-width: 700px;
    }

    .section-subtitle {
        color: #64756c !important;
        font-size: 13px;
        line-height: 1.7;
        margin-bottom: 15px;
    }

    .panel-heading {
        color: #142b23;
        font-size: 17px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .panel-description {
        color: #64756c !important;
        font-size: 12px;
        line-height: 1.7;
        margin-bottom: 14px;
    }

    /* HASIL ANALISIS */

    .result-hero {
        text-align: center;
        padding: 24px 15px;
        background: linear-gradient(180deg, #effaf3, #ffffff);
        border: 1px solid #dceee3;
        border-radius: 16px;
        margin: 12px 0 16px;
    }

    .result-emoji {
        font-size: 48px;
        margin-bottom: 8px;
    }

    .result-title {
        font-size: 24px;
        font-weight: 800;
        color: #142b23;
        margin: 8px 0;
    }

    .result-subtitle {
        color: #64756c !important;
        font-size: 12px;
        line-height: 1.7;
    }

    .metric-box {
        background: #f1f7f3;
        border: 1px solid #e2eee6;
        border-radius: 14px;
        padding: 16px;
        margin: 12px 0 18px;
    }

    .metric-label {
        color: #64756c;
        font-size: 12px;
    }

    .metric-value {
        color: #064e3b;
        font-size: 29px;
        font-weight: 800;
        margin-top: 4px;
    }

    /* KARTU FITUR DAN PANDUAN */

    .feature-card {
        background: white;
        border: 1px solid #e0e9e3;
        border-radius: 15px;
        padding: 19px;
        min-height: 135px;
        box-shadow: 0 4px 16px rgba(20,43,35,.025);
    }

    .feature-icon {
        font-size: 27px;
    }

    .feature-title {
        color: #142b23;
        font-weight: 800;
        font-size: 14px;
        margin: 8px 0 6px;
    }

    .feature-text {
        color: #64756c;
        font-size: 12px;
        line-height: 1.7;
    }

    .step-card {
        background: white;
        border: 1px solid #e0e9e3;
        border-radius: 14px;
        padding: 17px;
        margin-bottom: 12px;
    }

    .step-number {
        color: #078653;
        font-weight: 800;
        font-size: 12px;
        margin-bottom: 5px;
    }

    .step-title {
        color: #142b23;
        font-weight: 800;
        font-size: 15px;
        margin-bottom: 6px;
    }

    .step-description {
        color: #64756c;
        font-size: 12px;
        line-height: 1.7;
    }

    /* =================================================
       PERBAIKAN UTAMA: UPLOAD FOTO
       Memastikan latar, tombol, dan teks terlihat jelas
       ================================================= */

    .stApp [data-testid="stFileUploader"] {
        background: #ffffff !important;
        border: 1px dashed #9acbb0 !important;
        border-radius: 13px !important;
        padding: 10px !important;
    }

    .stApp [data-testid="stFileUploaderDropzone"] {
        background: #f8fcf9 !important;
        border: 1px dashed #9acbb0 !important;
        border-radius: 10px !important;
    }

    .stApp [data-testid="stFileUploaderDropzone"] * {
        color: #263c32 !important;
        -webkit-text-fill-color: #263c32 !important;
        opacity: 1 !important;
    }

    .stApp [data-testid="stFileUploaderDropzone"] button {
        background: #e8f5ed !important;
        border: 1px solid #9acbb0 !important;
        color: #064e3b !important;
        -webkit-text-fill-color: #064e3b !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
    }

    .stApp [data-testid="stFileUploaderDropzone"] button:hover {
        background: #d6f0df !important;
        border-color: #078653 !important;
    }

    .stApp [data-testid="stFileUploader"] label,
    .stApp [data-testid="stFileUploader"] label *,
    .stApp [data-testid="stFileUploader"] p,
    .stApp [data-testid="stFileUploader"] span,
    .stApp [data-testid="stFileUploader"] small {
        color: #263c32 !important;
        -webkit-text-fill-color: #263c32 !important;
        opacity: 1 !important;
    }

    /* KAMERA */

    .stApp [data-testid="stCameraInput"] {
        background: #ffffff !important;
        border: 1px dashed #9acbb0 !important;
        border-radius: 13px !important;
        padding: 10px !important;
    }

    .stApp [data-testid="stCameraInput"] * {
        color: #263c32 !important;
        opacity: 1 !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: #e5ece7;
    }

    .footer {
        text-align: center;
        color: #718078;
        font-size: 11px;
        padding: 25px 0 5px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: .8rem .9rem 1.5rem;
        }

        .hero {
            padding: 23px 20px;
        }

        .hero h1 {
            font-size: 27px;
        }

        .feature-card {
            min-height: auto;
            margin-bottom: 10px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 4. MEMUAT MODEL
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )


@st.cache_data
def load_labels():
    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"File label tidak ditemukan: {LABEL_PATH}"
        )

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    labels = data.get("labels") if isinstance(data, dict) else data

    expected = {"Unripe", "Ripe", "Rotten"}

    if (
        not isinstance(labels, list)
        or len(labels) != 3
        or set(labels) != expected
    ):
        raise ValueError(
            "Label harus terdiri dari Unripe, Ripe, dan Rotten."
        )

    return labels


@st.cache_resource
def load_object_checker():
    return MobileNetV2(
        weights="imagenet",
        include_top=True,
    )


# =========================================================
# 5. PEMROSESAN GAMBAR
# =========================================================

def preprocess_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS,
    )

    array = np.asarray(image, dtype=np.float32)

    return np.expand_dims(array, axis=0)


# =========================================================
# 6. PEMERIKSAAN OBJEK PISANG
# =========================================================

def check_is_banana(image):
    checker = load_object_checker()

    img = ImageOps.exif_transpose(image).convert("RGB")

    img = img.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS,
    )

    array = np.asarray(img, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    array = preprocess_input(array)

    predictions = checker.predict(
        array,
        verbose=0,
    )

    results = decode_predictions(
        predictions,
        top=5,
    )[0]

    banana_score = 0.0

    for _, label, score in results:
        if label.lower() == "banana":
            banana_score = float(score)
            break

    is_banana = banana_score >= 0.10

    return is_banana, results, banana_score


# =========================================================
# 7. PREDIKSI KEMATANGAN
# =========================================================

def predict_image(model, image, class_names):
    array = preprocess_image(image)

    scores = model.predict(
        array,
        verbose=0,
    )[0]

    if len(scores) != len(class_names):
        raise ValueError(
            "Jumlah output model tidak sesuai dengan label."
        )

    index = int(np.argmax(scores))

    return (
        class_names[index],
        float(scores[index]),
        scores,
    )


# =========================================================
# 8. PROSES ANALISIS
# =========================================================

def analyze_image(image, model, class_names):
    start_time = time.perf_counter()

    object_start = time.perf_counter()

    is_banana, object_results, banana_score = check_is_banana(image)

    object_time = time.perf_counter() - object_start

    object_data = {
        "is_banana": is_banana,
        "banana_score": banana_score,
        "object_results": [
            (label, float(score))
            for _, label, score in object_results
        ],
    }

    if not is_banana:
        return {
            "object_check": object_data,
            "prediction": None,
            "metrics": {
                "object_check_time": object_time,
                "classification_time": 0.0,
                "total_time": time.perf_counter() - start_time,
                "status": "REJECT",
            },
        }

    classification_start = time.perf_counter()

    predicted_class, confidence, scores = predict_image(
        model,
        image,
        class_names,
    )

    classification_time = (
        time.perf_counter() - classification_start
    )

    prediction_data = {
        "class": predicted_class,
        "confidence": confidence,
        "scores": [
            float(score)
            for score in scores
        ],
    }

    total_time = time.perf_counter() - start_time

    return {
        "object_check": object_data,
        "prediction": prediction_data,
        "metrics": {
            "object_check_time": object_time,
            "classification_time": classification_time,
            "total_time": total_time,
            "status": "SUCCESS",
        },
    }


# =========================================================
# 9. KOMPONEN TAMPILAN
# =========================================================

def render_hero(title, description, label="AI FRUIT SCANNER"):
    st.markdown(
        f"""
        <div class="hero">
            <span class="pill">{label}</span>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature(icon, title, description):
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{title}</div>
            <div class="feature-text">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_step(number, title, description):
    st.markdown(
        f"""
        <div class="step-card">
            <div class="step-number">LANGKAH {number}</div>
            <div class="step-title">{title}</div>
            <div class="step-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 10. SIDEBAR DAN NAVIGASI
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">🍌</div>
            <h2>AI Fruit Scanner</h2>
            <p>
                Sistem klasifikasi tingkat kematangan
                pisang berbasis Deep Learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "NAVIGASI",
        [
            "🏠  Beranda",
            "📘  Tentang Aplikasi",
            "💡  Cara Penggunaan",
        ],
        label_visibility="collapsed",
        key="page_navigation",
    )

    st.markdown("### 🍌 Kategori Kematangan")

    with st.container(border=True):
        st.markdown("🟢 **Unripe**")
        st.caption("Pisang mentah atau belum matang.")

        st.markdown("🟡 **Ripe**")
        st.caption("Pisang matang.")

        st.markdown("🔴 **Rotten**")
        st.caption("Pisang busuk.")

    st.markdown("### 🧠 Model AI")

    with st.container(border=True):
        st.markdown("**1. MobileNetV2 — Pemeriksaan Objek**")
        st.caption(
            "Memeriksa apakah gambar kemungkinan merupakan pisang."
        )

        st.divider()

        st.markdown("**2. MobileNetV2 — Klasifikasi Kematangan**")
        st.caption(
            "Mengklasifikasikan pisang menjadi Unripe, Ripe, atau Rotten."
        )


# =========================================================
# 11. HALAMAN TENTANG APLIKASI
# =========================================================

def show_about():

    render_hero(
        "Mengenal AI Fruit Scanner",
        (
            "AI Fruit Scanner merupakan aplikasi prototipe "
            "berbasis Deep Learning untuk membantu "
            "mengklasifikasikan tingkat kematangan pisang "
            "melalui citra digital."
        ),
        "ABOUT THE APPLICATION",
    )

    st.subheader("Tujuan Pengembangan")

    st.write(
        """
        Aplikasi ini dikembangkan untuk memberikan informasi
        tambahan mengenai kondisi visual pisang melalui
        pemanfaatan teknologi kecerdasan buatan.

        Sistem menggunakan MobileNetV2 dengan pendekatan
        transfer learning untuk mengklasifikasikan gambar
        ke dalam tiga kategori kematangan.
        """
    )

    st.subheader("Tahapan Sistem")

    col1, col2, col3 = st.columns(3)

    with col1:
        render_feature(
            "🔍",
            "Pemeriksaan Objek",
            "Memeriksa kemungkinan objek pada gambar merupakan pisang.",
        )

    with col2:
        render_feature(
            "🧠",
            "Pemrosesan Gambar",
            "Mengubah ukuran dan mempersiapkan gambar sebelum prediksi.",
        )

    with col3:
        render_feature(
            "📊",
            "Klasifikasi Kematangan",
            "Mengelompokkan pisang menjadi Unripe, Ripe, atau Rotten.",
        )

    st.subheader("Kategori Kematangan")

    col1, col2, col3 = st.columns(3)

    with col1:
        render_feature("🌱", "Unripe", "Pisang mentah atau belum matang.")

    with col2:
        render_feature("🍌", "Ripe", "Pisang matang.")

    with col3:
        render_feature("⚠️", "Rotten", "Pisang dengan ciri visual kategori busuk.")

    st.info(
        "Aplikasi merupakan alat bantu informasi berbasis "
        "prediksi visual, bukan pengganti pemeriksaan fisik buah."
    )


# =========================================================
# 12. HALAMAN CARA PENGGUNAAN
# =========================================================

def show_guide():

    render_hero(
        "Panduan Penggunaan Aplikasi",
        (
            "Ikuti langkah berikut untuk memeriksa "
            "tingkat kematangan pisang menggunakan AI Fruit Scanner."
        ),
        "USER GUIDE",
    )

    st.subheader("A. Menggunakan Mode Upload Foto")

    upload_steps = [
        (
            "01",
            "Buka halaman Beranda",
            "Pilih menu Beranda pada navigasi di sebelah kiri.",
        ),
        (
            "02",
            "Pilih Upload Foto",
            "Pilih opsi Upload Foto untuk memasukkan gambar dari perangkat.",
        ),
        (
            "03",
            "Masukkan gambar pisang",
            "Pilih gambar berformat JPG, JPEG, PNG, atau WEBP.",
        ),
        (
            "04",
            "Tekan Analisis Gambar",
            "Sistem akan memeriksa objek dan melanjutkan klasifikasi kematangan.",
        ),
        (
            "05",
            "Lihat hasil klasifikasi",
            "Hasil menampilkan kategori kematangan dan confidence score. Hasil juga otomatis masuk ke keranjang.",
        ),
    ]

    for number, title, description in upload_steps:
        render_step(number, title, description)

    st.divider()

    st.subheader("B. Menggunakan Mode Kamera")

    camera_steps = [
        (
            "01",
            "Pilih Mode Kamera",
            "Pada halaman Beranda, pilih opsi Mode Kamera.",
        ),
        (
            "02",
            "Izinkan akses kamera",
            "Berikan izin kepada browser untuk menggunakan kamera.",
        ),
        (
            "03",
            "Ambil foto",
            "Arahkan kamera ke pisang dan ambil gambar.",
        ),
        (
            "04",
            "Mulai analisis",
            "Tekan Analisis Gambar dan tunggu hasilnya. Hasil klasifikasi akan otomatis masuk ke keranjang.",
        ),
    ]

    for number, title, description in camera_steps:
        render_step(number, title, description)

    st.divider()

    st.subheader("C. Memahami Hasil Klasifikasi")

    col1, col2, col3 = st.columns(3)

    with col1:
        render_feature("🌱", "Unripe", "Pisang mentah.")

    with col2:
        render_feature("🍌", "Ripe", "Pisang matang.")

    with col3:
        render_feature("⚠️", "Rotten", "Pisang busuk.")

    st.subheader("D. Tips Mendapatkan Hasil yang Baik")

    st.markdown(
        """
        - Gunakan gambar dengan pencahayaan yang cukup.
        - Pastikan objek pisang terlihat jelas.
        - Hindari gambar yang buram atau terlalu gelap.
        - Usahakan pisang menjadi objek utama gambar.
        - Hindari objek pisang yang tertutup terlalu banyak.
        """
    )

    st.warning(
        "Hasil yang ditampilkan merupakan prediksi model "
        "berdasarkan citra. Confidence score bukan jaminan "
        "kebenaran sebenarnya. Lakukan pemeriksaan fisik buah."
    )


# =========================================================
# 13. HALAMAN BERANDA
# =========================================================

def show_home():

    render_hero(
        "Kenali Tingkat Kematangan Pisang dengan AI.",
        (
            "Unggah foto atau gunakan kamera untuk memeriksa "
            "objek pisang dan mengklasifikasikan tingkat "
            "kematangannya menjadi mentah, matang, atau busuk."
        ),
        "✦ POWERED BY ARTIFICIAL INTELLIGENCE",
    )

    try:
        with st.spinner("Memuat model AI..."):
            model = load_model()
            class_names = load_labels()

        if model.output_shape[-1] != len(class_names):
            raise ValueError(
                "Output model tidak cocok dengan jumlah label."
            )

    except Exception as error:
        st.error("Model atau file label gagal dimuat.")
        st.exception(error)
        return

    top_left, top_right = st.columns([3, 1])

    with top_left:
        st.header("Mulai Analisis")

        st.markdown(
            """
            <div class="section-subtitle">
                Masukkan gambar pisang melalui upload atau kamera
                untuk memulai proses pemeriksaan.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_right:
        st.success("● Model siap digunakan")

    # PILIHAN SUMBER GAMBAR

    source_mode = st.radio(
        "Pilih sumber gambar",
        ["📁 Upload Foto", "📷 Mode Kamera"],
        horizontal=True,
        key="source_mode",
    )

    upload_col, result_col = st.columns(
        [1, 1],
        gap="large",
    )

    current_image = None
    image_key = None

    with upload_col:

        st.markdown(
            '<div class="panel-heading">📁 Input Gambar</div>',
            unsafe_allow_html=True,
        )

        if source_mode == "📁 Upload Foto":

            st.markdown(
                """
                <div class="panel-description">
                    Pilih gambar pisang dari perangkat kamu.
                </div>
                """,
                unsafe_allow_html=True,
            )

            image_file = st.file_uploader(
                "Pilih gambar pisang",
                type=["jpg", "jpeg", "png", "webp"],
                key="upload_banana",
            )

        else:

            st.markdown(
                """
                <div class="panel-description">
                    Gunakan kamera untuk mengambil foto pisang.
                </div>
                """,
                unsafe_allow_html=True,
            )

            image_file = st.camera_input(
                "Ambil foto pisang menggunakan kamera",
                key="camera_banana",
            )

        if image_file is not None:

            try:
                raw_bytes = image_file.getvalue()

                image_key = hashlib.sha256(
                    raw_bytes
                ).hexdigest()

                with Image.open(BytesIO(raw_bytes)) as opened_image:
                    current_image = ImageOps.exif_transpose(
                        opened_image
                    ).convert("RGB")

                st.image(
                    current_image,
                    caption="Gambar siap dianalisis",
                    width="stretch",
                )

                st.caption(
                    f"Resolusi gambar: "
                    f"{current_image.width} × "
                    f"{current_image.height} piksel"
                )

            except Exception as error:
                st.error("Gambar tidak dapat dibaca.")
                st.caption(str(error))
                current_image = None
                image_key = None

        else:

            if source_mode == "📁 Upload Foto":
                st.info(
                    "Silakan pilih gambar menggunakan tombol upload."
                )
            else:
                st.info(
                    "Silakan ambil foto menggunakan kamera."
                )

        analyze_clicked = st.button(
            "✦ Analisis Gambar",
            type="primary",
            width="stretch",
            disabled=current_image is None,
            key="analyze_banana",
        )

    # IDENTITAS GAMBAR

    current_result_key = (
        f"{source_mode}:{image_key}"
        if image_key is not None
        else None
    )

    if st.session_state["result_image_key"] != current_result_key:

        st.session_state["prediction_result"] = None
        st.session_state["object_check_result"] = None
        st.session_state["execution_metrics"] = None
        st.session_state["result_image_key"] = current_result_key

    # PROSES ANALISIS DAN TAMBAH KERANJANG OTOMATIS

    if analyze_clicked and current_image is not None:

        try:
            with st.spinner(
                "Memeriksa objek dan mengklasifikasikan kematangan..."
            ):
                analysis = analyze_image(
                    current_image,
                    model,
                    class_names,
                )

            st.session_state["object_check_result"] = analysis["object_check"]
            st.session_state["prediction_result"] = analysis["prediction"]
            st.session_state["execution_metrics"] = analysis["metrics"]
            st.session_state["result_image_key"] = current_result_key

            # TAMBAHKAN OTOMATIS JIKA KLASIFIKASI BERHASIL

            prediction = analysis["prediction"]
            object_result = analysis["object_check"]

            if prediction is not None and object_result["is_banana"]:

                basket_mapping = {
                    "Ripe": "basket_ripe",
                    "Unripe": "basket_unripe",
                    "Rotten": "basket_rotten",
                }

                predicted_class = prediction["class"]

                if predicted_class in basket_mapping:

                    basket_key = basket_mapping[predicted_class]

                    st.session_state[basket_key] += 1

                    st.session_state["basket_notice"] = (
                        f"{CATEGORY_INFO[predicted_class]['title']} "
                        "berhasil ditambahkan otomatis ke keranjang."
                    )

            print("\n[AI FRUIT SCANNER]")
            print(f"Status: {analysis['metrics']['status']}")

            print(
                f"Pemeriksaan objek: "
                f"{analysis['metrics']['object_check_time']:.4f} detik"
            )

            print(
                f"Klasifikasi: "
                f"{analysis['metrics']['classification_time']:.4f} detik"
            )

            print(
                f"Total: {analysis['metrics']['total_time']:.4f} detik"
            )

            st.rerun()

        except Exception as error:
            st.error("Proses analisis gagal.")
            st.exception(error)

    # TAMPILAN HASIL

    with result_col:

        st.markdown(
            '<div class="panel-heading">🧠 Hasil Analisis</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="panel-description">
                Hasil pemeriksaan objek dan klasifikasi kematangan pisang.
            </div>
            """,
            unsafe_allow_html=True,
        )

        result_is_current = (
            current_result_key is not None
            and st.session_state["result_image_key"] == current_result_key
        )

        object_result = st.session_state["object_check_result"]
        result = st.session_state["prediction_result"]
        metrics = st.session_state["execution_metrics"]

        if not result_is_current:

            st.markdown(
                """
                <div class="result-hero">
                    <div class="result-emoji">🍌</div>
                    <div class="result-title">Menunggu Analisis</div>
                    <div class="result-subtitle">
                        Masukkan gambar dan tekan tombol Analisis Gambar.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            # WAKTU PROSES

            if metrics is not None:

                st.markdown("#### ⏱️ Performa Analisis")

                metric1, metric2, metric3 = st.columns(3)

                with metric1:
                    st.metric(
                        "Pemeriksaan",
                        f"{metrics['object_check_time']:.3f} s",
                    )

                with metric2:
                    st.metric(
                        "Klasifikasi",
                        f"{metrics['classification_time']:.3f} s",
                    )

                with metric3:
                    st.metric(
                        "Total Waktu",
                        f"{metrics['total_time']:.3f} s",
                    )

            # OBJEK BUKAN PISANG

            if object_result is not None and not object_result["is_banana"]:

                st.error(
                    "Objek belum berhasil dikenali sebagai pisang."
                )

                st.caption(
                    f"Skor label banana: "
                    f"{object_result['banana_score']:.2%}"
                )

                with st.expander("Detail pemeriksaan objek"):

                    st.write("Lima prediksi ImageNet teratas:")

                    for label, score in object_result["object_results"]:
                        st.write(
                            f"- {label.replace('_', ' ')}: {score:.2%}"
                        )

                st.warning(
                    "Coba gunakan foto pisang yang lebih jelas. "
                    "Pemeriksaan awal ini menggunakan model pralatih umum."
                )

            # HASIL KLASIFIKASI

            elif result is not None:

                predicted_class = result["class"]
                confidence = result["confidence"]
                scores = result["scores"]

                info = CATEGORY_INFO[predicted_class]

                st.success("Objek lolos pemeriksaan awal.")

                st.markdown(
                    f"""
                    <div class="result-hero">
                        <div class="result-emoji">{info["emoji"]}</div>
                        <div style="
                            font-size:11px;
                            color:{info["color"]};
                            font-weight:800;
                            letter-spacing:1px;
                        ">
                            {predicted_class.upper()}
                        </div>
                        <div class="result-title">{info["title"]}</div>
                        <div class="result-subtitle">
                            {info["description"]}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">
                            Confidence Score Prediksi Utama
                        </div>
                        <div class="metric-value">
                            {confidence * 100:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if confidence < 0.70:
                    st.warning(
                        "Skor prediksi relatif rendah. "
                        "Coba gunakan gambar yang lebih jelas."
                    )

                st.markdown("### Perbandingan Confidence Score")

                for index, label in enumerate(class_names):

                    score = float(scores[index])
                    category = CATEGORY_INFO[label]

                    st.write(
                        f"{category['emoji']} {label}: {score:.2%}"
                    )

                    st.progress(
                        max(0.0, min(score, 1.0))
                    )

                st.success(
                    f"✅ Hasil {info['title']} sudah otomatis "
                    "ditambahkan ke keranjang."
                )

                st.info(
                    info["tips"]
                    + " Hasil ini merupakan prediksi visual, "
                    "bukan jaminan kondisi buah."
                )


# =========================================================
# 14. KERANJANG PISANG
# =========================================================

def show_basket():

    st.divider()
    st.header("🧺 Keranjang Pisang")

    st.markdown(
        """
        <div class="section-subtitle">
            Hasil klasifikasi yang berhasil akan otomatis
            dihitung berdasarkan kategori kematangan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # AMBIL JUMLAH KERANJANG

    ripe_count = int(st.session_state["basket_ripe"])
    unripe_count = int(st.session_state["basket_unripe"])
    rotten_count = int(st.session_state["basket_rotten"])

    total_count = ripe_count + unripe_count + rotten_count

    # TAMPILAN JUMLAH

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🍌 RIPE — Pisang Matang",
            ripe_count,
        )

    with col2:
        st.metric(
            "🌱 UNRIPE — Pisang Mentah",
            unripe_count,
        )

    with col3:
        st.metric(
            "⚠️ ROTTEN — Pisang Busuk",
            rotten_count,
        )

    with col4:
        st.metric(
            "📦 TOTAL PISANG",
            total_count,
        )

    # NOTIFIKASI KERANJANG
    # Notifikasi hanya ditampilkan dan dihapus satu kali.

    notice = st.session_state.pop("basket_notice", None)

    if notice:
        st.success(notice)

    st.caption(
        "Jumlah keranjang bertambah otomatis setiap kali "
        "analisis gambar berhasil dilakukan."
    )

    st.divider()

    # RESET KERANJANG

    reset_button = st.button(
        "🔄 Reset Keranjang",
        width="stretch",
        key="reset_banana_basket",
    )

    if reset_button:

        st.session_state["basket_ripe"] = 0
        st.session_state["basket_unripe"] = 0
        st.session_state["basket_rotten"] = 0

        st.session_state["basket_notice"] = (
            "Jumlah keranjang berhasil direset."
        )

        st.rerun()


# =========================================================
# 15. FITUR APLIKASI
# =========================================================

def show_features():

    st.divider()
    st.subheader("Fitur Aplikasi")

    col1, col2, col3 = st.columns(3)

    with col1:
        render_feature(
            "🧠",
            "Deep Learning",
            "Menggunakan arsitektur MobileNetV2 untuk klasifikasi gambar.",
        )

    with col2:
        render_feature(
            "📷",
            "Upload dan Kamera",
            "Mendukung gambar dari perangkat maupun pengambilan foto langsung.",
        )

    with col3:
        render_feature(
            "📊",
            "Confidence Score",
            "Menampilkan skor prediksi untuk setiap kategori kematangan.",
        )


# =========================================================
# 16. MENJALANKAN HALAMAN
# =========================================================

if page == "📘  Tentang Aplikasi":

    show_about()

elif page == "💡  Cara Penggunaan":

    show_guide()

else:

    show_home()
    show_basket()
    show_features()


# =========================================================
# 17. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        AI Fruit Scanner · MobileNetV2 ·
        Proyek Kecerdasan Buatan
    </div>
    """,
    unsafe_allow_html=True,
)
