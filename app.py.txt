
import streamlit as st
import pandas as pd
import joblib

# Memuat model Machine Learning
model = joblib.load("best_delivery_model.pkl")

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Durasi Pengiriman",
    page_icon="🚚",
    layout="centered"
)

# Judul aplikasi
st.title("🚚 Prediksi Durasi Pengiriman Makanan")
st.write(
    "Aplikasi ini digunakan untuk memprediksi "
    "durasi pengiriman makanan menggunakan algoritma Random Forest."
)

st.divider()

st.subheader("Masukkan Informasi Pesanan")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        market_id = st.number_input(
            "Market ID", min_value=0, value=1
        )

        store_category = st.text_input(
            "Kategori Toko", value="american"
        )

        order_protocol = st.number_input(
            "Order Protocol", min_value=0, value=1
        )

        total_items = st.number_input(
            "Total Item", min_value=1, value=2
        )

        subtotal = st.number_input(
            "Subtotal Pesanan", min_value=0.0, value=2000.0
        )

        num_distinct_items = st.number_input(
            "Jumlah Jenis Item", min_value=1, value=2
        )

        min_item_price = st.number_input(
            "Harga Item Terendah", min_value=0.0, value=500.0
        )

    with col2:
        max_item_price = st.number_input(
            "Harga Item Tertinggi", min_value=0.0, value=1500.0
        )

        total_onshift_partners = st.number_input(
            "Mitra Pengiriman Bertugas", min_value=0, value=5
        )

        total_busy_partners = st.number_input(
            "Mitra Pengiriman Sibuk", min_value=0, value=2
        )

        total_outstanding_orders = st.number_input(
            "Pesanan Belum Selesai", min_value=0, value=3
        )

        order_hour = st.number_input(
            "Jam Pemesanan (0-23)",
            min_value=0, max_value=23, value=12
        )

        order_day = st.number_input(
            "Hari Pemesanan (0=Senin, 6=Minggu)",
            min_value=0, max_value=6, value=0
        )

    submit = st.form_submit_button(
        "Prediksi Durasi Pengiriman",
        use_container_width=True
    )

if submit:
    input_data = pd.DataFrame([{
        "market_id": market_id,
        "store_primary_category": store_category,
        "order_protocol": order_protocol,
        "total_items": total_items,
        "subtotal": subtotal,
        "num_distinct_items": num_distinct_items,
        "min_item_price": min_item_price,
        "max_item_price": max_item_price,
        "total_onshift_partners": total_onshift_partners,
        "total_busy_partners": total_busy_partners,
        "total_outstanding_orders": total_outstanding_orders,
        "order_hour": order_hour,
        "order_day": order_day
    }])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Hasil Prediksi")

    st.success(
        f"Estimasi durasi pengiriman: {prediction:.2f} menit"
    )

    st.caption(
        "Hasil merupakan estimasi berdasarkan model Machine Learning."
    )
