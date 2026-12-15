
import streamlit as st
import pandas as pd
import joblib
import os

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Persetujuan Pinjaman",
    page_icon="🏦",
    layout="centered"
)

# Memuat model
MODEL_PATH = "models/best_loan_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Judul aplikasi
st.title("🏦 Prediksi Persetujuan Pinjaman")
st.write(
    "Aplikasi klasifikasi untuk memprediksi "
    "persetujuan pinjaman menggunakan Machine Learning."
)

st.divider()

# Form input
st.subheader("Masukkan Data Pemohon")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
    married = st.selectbox("Status Pernikahan", ["Yes", "No"])
    dependents = st.selectbox(
        "Jumlah Tanggungan",
        ["0", "1", "2", "3+"]
    )
    education = st.selectbox(
        "Pendidikan",
        ["Graduate", "Not Graduate"]
    )
    self_employed = st.selectbox(
        "Pekerjaan Mandiri",
        ["No", "Yes"]
    )

with col2:
    applicant_income = st.number_input(
        "Pendapatan Pemohon",
        min_value=0,
        value=5000
    )
    coapplicant_income = st.number_input(
        "Pendapatan Pasangan",
        min_value=0,
        value=0
    )
    loan_amount = st.number_input(
        "Jumlah Pinjaman",
        min_value=1,
        value=150
    )
    loan_term = st.selectbox(
        "Jangka Waktu Pinjaman",
        [360, 180, 120, 84, 60, 36, 12]
    )
    credit_history = st.selectbox(
        "Riwayat Kredit",
        [1.0, 0.0]
    )

property_area = st.selectbox(
    "Wilayah Properti",
    ["Urban", "Semiurban", "Rural"]
)

st.divider()

# Tombol prediksi
if st.button("Prediksi Persetujuan Pinjaman", use_container_width=True):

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

    # Prediksi model
    prediction = model.predict(input_data)[0]

    st.subheader("Hasil Prediksi")

    if prediction == "Y":
        st.success("Pinjaman Diprediksi Disetujui")
    else:
        st.error("Pinjaman Diprediksi Tidak Disetujui")

    st.caption(
        "Hasil ini merupakan prediksi model machine learning, "
        "bukan keputusan resmi pemberi pinjaman."
    )
