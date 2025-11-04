import streamlit as st
import requests

# 🌆 Page setup
st.set_page_config(page_title="🚇 Paris Metro Delay Predictor", layout="centered")

st.title("🚆 Paris Metro Delay Predictor")
st.markdown("### Predict if a Paris metro trip will be delayed based on conditions ")

# 🎛️ Input fields
line_id = st.selectbox("Select Line", ["M1", "M4", "M7", "RER_A"])
station_id = st.selectbox("Select Station", ["LA_DEFENSE", "CHATELET", "NATION", "BASTILLE"])
direction = st.radio("Direction", ["EAST", "WEST"], horizontal=True)
weekday = st.selectbox("Weekday", ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"])
headway_sec = st.slider("Headway (seconds between trains)", 60, 480, 120, 10)
temp_c = st.slider("Temperature (°C)", -5, 35, 12, 1)
precip_mm = st.slider("Rain (mm)", 0.0, 5.0, 1.0, 0.1)
is_rush_hour = st.checkbox("Rush Hour? 🚀")

# 🧠 Predict button
if st.button("Predict Delay"):
    input_data = {
        "line_id": line_id,
        "station_id": station_id,
        "direction": direction,
        "weekday": weekday,
        "headway_sec": headway_sec,
        "temp_c": temp_c,
        "precip_mm": precip_mm,
        "is_rush_hour": int(is_rush_hour)
    }

    try:
        # 🌍 API endpoint (update if deployed)
        api_url = "http://localhost:8000/predict"

        with st.spinner("Predicting... ⏳"):
            response = requests.post(api_url, json=input_data)
            result = response.json()

        delay_prob = result.get("delay_probability", None)
        if delay_prob is not None:
            st.metric(
                label="🚨 Delay Probability",
                value=f"{delay_prob*100:.2f}%",
                delta="Delayed" if delay_prob > 0.5 else "On Time"
            )
            st.success("✅ Prediction successful!")
        else:
            st.error("❌ Unexpected API response format.")

    except Exception as e:
        st.error(f"⚠️ Could not connect to API: {e}")

# 🧾 Footer
st.markdown("---")
st.caption("Built with ❤️ by Deepthi RG | Powered by FastAPI + Streamlit + PyTorch")
