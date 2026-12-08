
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Pengaturan halaman
st.set_page_config(
    page_title="Analisis Sentimen Gojek dan Grab",
    page_icon="📊",
    layout="wide"
)

# Lokasi file
FOLDER = os.path.dirname(os.path.abspath(__file__))

def baca_csv(nama_file, **kwargs):
    lokasi = os.path.join(FOLDER, nama_file)
    if os.path.exists(lokasi):
        return pd.read_csv(lokasi, **kwargs)
    return None

# Membaca dataset
df = baca_csv("dataset_preprocessing_final.csv")
evaluasi = baca_csv("metrik_evaluasi.csv")
prediksi = baca_csv("hasil_prediksi_naive_bayes.csv")
aspek = baca_csv("analisis_aspek_sentimen.csv")
perbandingan = baca_csv("perbandingan_gojek_grab.csv")

# Judul dashboard
st.title("📊 Dashboard Analisis Sentimen")
st.subheader("Ulasan Layanan Transportasi Online Gojek dan Grab")
st.write(
    "Analisis menggunakan TF-IDF dan Multinomial Naive Bayes."
)

st.divider()

# Pemeriksaan dataset
if df is None:
    st.error("File dataset_preprocessing_final.csv tidak ditemukan.")
    st.stop()

# Informasi dataset
st.header("1. Informasi Dataset")

kolom1, kolom2, kolom3 = st.columns(3)

kolom1.metric("Total Ulasan", len(df))
kolom2.metric("Jumlah Aplikasi", df["aplikasi"].nunique())
kolom3.metric("Jumlah Kategori Sentimen", df["sentimen"].nunique())

# Filter aplikasi
pilihan = st.selectbox(
    "Pilih Aplikasi",
    ["Semua Aplikasi", "Gojek", "Grab"]
)

if pilihan == "Semua Aplikasi":
    data_tampil = df.copy()
else:
    data_tampil = df[
        df["aplikasi"].str.lower() == pilihan.lower()
    ].copy()

st.divider()

# Distribusi sentimen
st.header("2. Distribusi Sentimen")

distribusi = (
    data_tampil["sentimen"]
    .value_counts()
    .rename_axis("Sentimen")
    .reset_index(name="Jumlah")
)

fig_sentimen = px.bar(
    distribusi,
    x="Sentimen",
    y="Jumlah",
    color="Sentimen",
    title="Jumlah Ulasan Berdasarkan Sentimen",
    text="Jumlah"
)

st.plotly_chart(fig_sentimen, use_container_width=True)

# Evaluasi model
st.divider()
st.header("3. Hasil Evaluasi Model Naive Bayes")

if evaluasi is not None:
    kolom = st.columns(len(evaluasi))

    for i, baris in evaluasi.iterrows():
        kolom[i].metric(
            str(baris["Metrik"]),
            f'{float(baris["Nilai"]):.4f}'
        )
else:
    st.warning("File metrik evaluasi tidak ditemukan.")

# Analisis aspek
st.divider()
st.header("4. Analisis Aspek Pelayanan")

if aspek is not None:
    aspek_tampil = aspek.copy()

    # Mengubah kolom pertama menjadi nama aspek
    if aspek_tampil.shape[1] > 0:
        nama_kolom = aspek_tampil.columns[0]

        fig_aspek = px.bar(
            aspek_tampil,
            x=nama_kolom,
            y=[
                c for c in aspek_tampil.columns[1:]
                if c in ["positif", "netral", "negatif"]
            ],
            barmode="group",
            title="Sentimen Berdasarkan Aspek Pelayanan"
        )

        st.plotly_chart(
            fig_aspek,
            use_container_width=True
        )
else:
    st.warning("File analisis aspek tidak ditemukan.")

# Perbandingan aplikasi
st.divider()
st.header("5. Perbandingan Gojek dan Grab")

if perbandingan is not None:
    st.dataframe(
        perbandingan,
        use_container_width=True
    )
else:
    st.warning("File perbandingan aplikasi tidak ditemukan.")

# Hasil prediksi
st.divider()
st.header("6. Contoh Hasil Prediksi")

if prediksi is not None:
    st.dataframe(
        prediksi.head(20),
        use_container_width=True
    )

# Data ulasan
st.divider()
st.header("7. Data Ulasan")

kolom_tampil = [
    c for c in [
        "aplikasi",
        "content",
        "sentimen",
        "teks_preprocessing"
    ] if c in data_tampil.columns
]

st.dataframe(
    data_tampil[kolom_tampil].head(100),
    use_container_width=True
)

st.caption(
    "Dashboard Analisis Sentimen Gojek dan Grab "
    "| Menggunakan Multinomial Naive Bayes"
)
