import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Prediksi Durasi Pengiriman",
    page_icon="🚚",
    layout="centered",
)

MODEL_PATH = "model.pkl"

FEATURES = [
    "market_id",
    "store_primary_category",
    "order_protocol",
    "total_items",
    "subtotal",
    "num_distinct_items",
    "min_item_price",
    "max_item_price",
    "total_onshift_partners",
    "total_busy_partners",
    "total_outstanding_orders",
    "order_hour",
    "order_day",
]

NUMERIC_FEATURES = [
    "total_items",
    "subtotal",
    "num_distinct_items",
    "min_item_price",
    "max_item_price",
    "total_onshift_partners",
    "total_busy_partners",
    "total_outstanding_orders",
    "order_hour",
    "order_day",
]

DAY_NAMES = [
    "Senin",
    "Selasa",
    "Rabu",
    "Kamis",
    "Jumat",
    "Sabtu",
    "Minggu",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def clean_options(values):
    """Ubah kategori numpy menjadi nilai Python dan buang nilai kosong."""
    options = []
    for value in values:
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass

        if hasattr(value, "item"):
            value = value.item()
        options.append(value)

    return options


def main():
    st.title("🚚 Prediksi Durasi Pengiriman Makanan")
    st.write(
        "Masukkan informasi pesanan untuk memperkirakan durasi "
        "pengiriman makanan berdasarkan model Random Forest."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            "File model.pkl belum ditemukan. Letakkan app.py, "
            "requirements.txt, dan model.pkl dalam folder yang sama."
        )
        st.stop()

    try:
        model = load_model()
        preprocessor = model.named_steps["preprocessor"]

        categorical_pipeline = preprocessor.named_transformers_["cat"]
        encoder = categorical_pipeline.named_steps["encoder"]
        category_values = encoder.categories_

        numerical_pipeline = preprocessor.named_transformers_["num"]
        imputer = numerical_pipeline.named_steps["imputer"]
        defaults = dict(zip(NUMERIC_FEATURES, imputer.statistics_))

        market_options = clean_options(category_values[0])
        store_options = clean_options(category_values[1])
        protocol_options = clean_options(category_values[2])

        if not market_options or not store_options or not protocol_options:
            raise ValueError("Kategori fitur tidak ditemukan pada model.")

    except Exception as error:
        st.error("Model gagal dimuat atau struktur model tidak sesuai.")
        st.exception(error)
        st.stop()

    def integer_input(label, feature, maximum=None):
        default = max(0, int(round(float(defaults[feature]))))
        if maximum is not None:
            default = min(default, maximum)

        kwargs = {
            "label": label,
            "min_value": 0,
            "value": default,
            "step": 1,
        }
        if maximum is not None:
            kwargs["max_value"] = maximum

        return st.number_input(**kwargs)

    def decimal_input(label, feature):
        default = max(0.0, float(defaults[feature]))
        return st.number_input(
            label,
            min_value=0.0,
            value=default,
            step=1.0,
        )

    with st.form("prediction_form"):
        st.subheader("Informasi Pesanan")
        left, right = st.columns(2)

        with left:
            market_id = st.selectbox(
                "Market ID", market_options, format_func=str
            )
            store_category = st.selectbox(
                "Kategori Toko", store_options, format_func=str
            )
            order_protocol = st.selectbox(
                "Order Protocol", protocol_options, format_func=str
            )
            total_items = integer_input("Jumlah Item", "total_items")
            subtotal = decimal_input(
                "Subtotal Pesanan (sesuai satuan dataset)", "subtotal"
            )
            num_distinct_items = integer_input(
                "Jumlah Jenis Item Berbeda", "num_distinct_items"
            )

        with right:
            min_item_price = decimal_input(
                "Harga Item Terendah (sesuai satuan dataset)",
                "min_item_price",
            )
            max_item_price = decimal_input(
                "Harga Item Tertinggi (sesuai satuan dataset)",
                "max_item_price",
            )
            total_onshift_partners = integer_input(
                "Mitra Sedang Bertugas", "total_onshift_partners"
            )
            total_busy_partners = integer_input(
                "Mitra Sedang Sibuk", "total_busy_partners"
            )
            total_outstanding_orders = integer_input(
                "Pesanan yang Masih Berjalan", "total_outstanding_orders"
            )
            order_hour = integer_input(
                "Jam Pemesanan (0–23)", "order_hour", maximum=23
            )
            order_day = st.selectbox(
                "Hari Pemesanan",
                options=list(range(7)),
                format_func=lambda day: DAY_NAMES[day],
            )

        submitted = st.form_submit_button(
            "Prediksi Durasi Pengiriman",
            use_container_width=True,
        )

    if submitted:
        if min_item_price > max_item_price:
            st.error("Harga item terendah tidak boleh melebihi harga tertinggi.")
            st.stop()

        if num_distinct_items > total_items:
            st.error("Jumlah jenis item berbeda tidak boleh melebihi jumlah item.")
            st.stop()

        input_data = {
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
            "order_day": order_day,
        }

        input_df = pd.DataFrame([input_data], columns=FEATURES)

        try:
            prediction = float(model.predict(input_df)[0])
            prediction = max(0.0, prediction)

            st.success("Prediksi berhasil dilakukan!")
            st.metric(
                label="Estimasi Durasi Pengiriman",
                value=f"{prediction:.1f} menit",
            )

            if prediction >= 60:
                hours = int(prediction // 60)
                minutes = prediction % 60
                st.write(
                    f"Setara sekitar {hours} jam "
                    f"{minutes:.0f} menit."
                )

            st.caption(
                "Hasil merupakan estimasi berdasarkan pola data pelatihan, "
                "bukan jaminan waktu pengiriman aktual."
            )
        except Exception as error:
            st.error("Terjadi kesalahan saat melakukan prediksi.")
            st.exception(error)


if __name__ == "__main__":
    main()
