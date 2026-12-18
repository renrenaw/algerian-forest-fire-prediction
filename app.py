
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Kebakaran Hutan",
    page_icon="🌳",
    layout="centered"
)

# Memuat model
MODEL_PATH = Path(__file__).parent / "Model_Decision_Tree.joblib"
model = joblib.load(MODEL_PATH)

# Fitur harus sama dengan Fase 4
FEATURES = [
    "Temperature",
    "RH",
    "Ws",
    "Rain",
    "FFMC",
    "DMC",
    "DC",
    "ISI",
    "BUI",
    "FWI"
]

# Judul aplikasi
st.title("🌳 Klasifikasi Kebakaran Hutan")
st.subheader("Algerian Forest Fires Dataset")

st.write(
    "Aplikasi ini menggunakan algoritma Decision Tree "
    "untuk mengklasifikasikan kejadian kebakaran hutan "
    "berdasarkan kondisi cuaca dan indeks kebakaran."
)

st.divider()

st.header("Input Kondisi Cuaca")

# Form input
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)", value=25.0
        )
        rh = st.number_input(
            "Relative Humidity (RH)", value=50.0
        )
        ws = st.number_input(
            "Wind Speed (Ws)", value=10.0
        )
        rain = st.number_input(
            "Rain (mm)", value=0.0
        )
        ffmc = st.number_input(
            "FFMC", value=80.0
        )

    with col2:
        dmc = st.number_input("DMC", value=20.0)
        dc = st.number_input("DC", value=100.0)
        isi = st.number_input("ISI", value=5.0)
        bui = st.number_input("BUI", value=25.0)
        fwi = st.number_input("FWI", value=10.0)

    submit = st.form_submit_button(
        "Prediksi Kebakaran"
    )

# Proses prediksi
if submit:

    input_data = pd.DataFrame(
        [[
            temperature,
            rh,
            ws,
            rain,
            ffmc,
            dmc,
            dc,
            isi,
            bui,
            fwi
        ]],
        columns=FEATURES
    )

    prediction = model.predict(input_data)[0]

    st.divider()
    st.header("Hasil Prediksi")

    if str(prediction).strip().lower() == "fire":
        st.error("🔥 Hasil Prediksi: FIRE")
        st.write(
            "Model mengklasifikasikan kondisi yang dimasukkan "
            "ke dalam kelas Fire."
        )
    else:
        st.success("🌿 Hasil Prediksi: NOT FIRE")
        st.write(
            "Model mengklasifikasikan kondisi yang dimasukkan "
            "ke dalam kelas Not Fire."
        )

    st.caption(
        "Hasil ini merupakan prediksi model penelitian, "
        "bukan kepastian terjadinya kebakaran."
    )

st.divider()

st.subheader("Informasi Model")
st.write("Algoritma: Decision Tree")
st.write("Dataset: Algerian Forest Fires Dataset")
st.write("Kelas target: Fire dan Not Fire")
