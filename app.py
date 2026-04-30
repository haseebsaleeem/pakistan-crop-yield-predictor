import streamlit as st
import numpy as np
import pickle

# Load model and encoders
with open('crop_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('province_encoder.pkl', 'rb') as f:
    le_province = pickle.load(f)

with open('crop_encoder.pkl', 'rb') as f:
    le_crop = pickle.load(f)

# Page config
st.set_page_config(page_title="Pakistan Crop Yield Predictor", page_icon="🌾")

# Header
st.title("🌾 Pakistan Crop Yield Predictor")
st.markdown(
    "Predict crop yield in tons per hectare based on farming conditions across Pakistan.")
st.divider()

# Input form
col1, col2 = st.columns(2)

with col1:
    province = st.selectbox(
        "Province", ['Punjab', 'Sindh', 'KPK', 'Balochistan'])
    crop = st.selectbox(
        "Crop Type", ['Wheat', 'Rice', 'Sugarcane', 'Cotton', 'Maize'])
    year = st.slider("Year", 2000, 2024, 2023)
    rainfall = st.slider("Rainfall (mm)", 100, 600, 300)

with col2:
    temperature = st.slider("Temperature (°C)", 15, 40, 25)
    fertilizer = st.slider("Fertilizer (kg/hectare)", 50, 300, 150)
    irrigation = st.slider("Irrigated Area (%)", 20, 90, 60)
    pesticide = st.slider("Pesticide Use (L/hectare)", 0.5, 5.0, 2.0)

st.divider()

# Predict button
if st.button("🔍 Predict Crop Yield", use_container_width=True):

    province_encoded = le_province.transform([province])[0]
    crop_encoded = le_crop.transform([crop])[0]

    input_data = np.array([[
        province_encoded, crop_encoded, year,
        rainfall, temperature, fertilizer,
        irrigation, pesticide
    ]])

    prediction = model.predict(input_data)[0]
    prediction = round(float(prediction), 2)

    st.success(f"### 🌱 Predicted Yield: {prediction} tons per hectare")

    if prediction < 2.0:
        st.warning("⚠️ Low yield. Consider increasing fertilizer or irrigation.")
    elif prediction < 4.0:
        st.info("📊 Average yield. Conditions are moderate.")
    else:
        st.success("✅ High yield. Excellent farming conditions.")

    st.divider()
    st.markdown("#### Input Summary")
    st.write({
        "Province": province,
        "Crop": crop,
        "Year": year,
        "Rainfall (mm)": rainfall,
        "Temperature (°C)": temperature,
        "Fertilizer (kg/ha)": fertilizer,
        "Irrigated Area (%)": irrigation,
        "Pesticide (L/ha)": pesticide,
        "Predicted Yield": f"{prediction} tons/ha"
    })
