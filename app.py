
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Prediksi Persetujuan Pinjaman",
    page_icon="💰",
    layout="centered"
)

# ==========================================
# LOKASI FILE MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "best_loan_model.joblib"
)

FEATURE_PATH = os.path.join(
    BASE_DIR, "feature_columns.joblib"
)

# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_features():
    return joblib.load(FEATURE_PATH)


# Periksa keberadaan file
if not os.path.exists(MODEL_PATH):
    st.error("File best_loan_model.joblib tidak ditemukan!")
    st.stop()

if not os.path.exists(FEATURE_PATH):
    st.error("File feature_columns.joblib tidak ditemukan!")
    st.stop()

model = load_model()
feature_columns = load_features()

# ==========================================
# TAMPILAN APLIKASI
# ==========================================

st.title("💰 Prediksi Persetujuan Pinjaman")
st.write(
    "Aplikasi ini digunakan untuk memprediksi "
    "persetujuan pinjaman menggunakan algoritma "
    "Machine Learning."
)

st.divider()

st.subheader("Masukkan Data Pemohon")

# ==========================================
# FORM INPUT
# ==========================================

with st.form("form_prediksi"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Jenis Kelamin",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Status Pernikahan",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Jumlah Tanggungan",
            ["0", "1", "2", "3+"]
        )

        education = st.selectbox(
            "Pendidikan",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Status Pekerjaan",
            ["Yes", "No"]
        )

        applicant_income = st.number_input(
            "Pendapatan Pemohon",
            min_value=0,
            value=5000
        )

    with col2:
        coapplicant_income = st.number_input(
            "Pendapatan Pasangan/Pemohon Kedua",
            min_value=0,
            value=0
        )

        loan_amount = st.number_input(
            "Jumlah Pinjaman",
            min_value=0,
            value=100
        )

        loan_term = st.selectbox(
            "Jangka Waktu Pinjaman (bulan)",
            [360, 300, 240, 180, 120, 60, 36, 12]
        )

        credit_history = st.selectbox(
            "Riwayat Kredit",
            [1.0, 0.0],
            format_func=lambda x: "Baik (1)" if x == 1.0 else "Buruk (0)"
        )

        property_area = st.selectbox(
            "Wilayah Properti",
            ["Urban", "Semiurban", "Rural"]
        )

    submit = st.form_submit_button(
        "Prediksi Persetujuan Pinjaman",
        use_container_width=True
    )

# ==========================================
# PROSES PREDIKSI
# ==========================================

if submit:

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    try:
        # Menyesuaikan urutan fitur dengan model
        input_data = input_data[feature_columns]

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("Hasil Prediksi")

        if prediction == "Y":
            st.success(
                "Pinjaman DIPREDIKSI DISETUJUI."
            )
        else:
            st.error(
                "Pinjaman DIPREDIKSI TIDAK DISETUJUI."
            )

        st.caption(
            "Hasil ini merupakan prediksi model "
            "Machine Learning, bukan keputusan resmi pemberi pinjaman."
        )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")
