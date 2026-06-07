import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="سیستم پیش‌بینی خرابی",
    page_icon="⚙️",
    layout="wide"
)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ─── هدر ───────────────────────────────────────
st.markdown("""
    <h1 style="text-align:center; color:#e74c3c;">
    ⚙️ سیستم پیش‌بینی خرابی تجهیزات صنعتی</h1>
    <p style="text-align:center; color:gray;">
    پیش‌بینی هوشمند خرابی با الگوریتم XGBoost</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ─── سایدبار ───────────────────────────────────
st.sidebar.header(" مقادیر سنسورها")
air_temp = st.sidebar.slider(" دمای هوا (K)", 295.0, 310.0, 298.0, 0.1)
process_temp = st.sidebar.slider(" دمای پروسه (K)", 305.0, 320.0, 308.0, 0.1)
rot_speed = st.sidebar.slider(" سرعت چرخش (RPM)", 1000, 2000, 1500, 10)
torque = st.sidebar.slider(" گشتاور (Nm)", 10.0, 80.0, 40.0, 0.1)
tool_wear = st.sidebar.slider("⏱ فرسودگی ابزار (min)", 0, 250, 100, 1)

# ─── پیش‌بینی خودکار ───────────────────────────
features = np.array([[air_temp, process_temp, rot_speed, torque, tool_wear]])
features_scaled = scaler.transform(features)
prob = model.predict_proba(features_scaled)[0][1]
status = 'خراب' if prob >= 0.3 else 'سالم'
color = '#e74c3c' if prob >= 0.3 else '#2ecc71'

# ─── نمایش نتیجه ───────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("احتمال خرابی", f"{prob*100:.1f}%")

with col2:
    st.metric("وضعیت تجهیز", status)

with col3:
    st.metric("آستانه تصمیم", "30%")

st.markdown("---")

# ─── گیج ───────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(prob * 100, 1),
        title={"text": "احتمال خرابی (%)"},
        delta={'reference': 30},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 30], "color": "#d5f5e3"},
                {"range": [30, 60], "color": "#fef9e7"},
                {"range": [60, 100], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": 30
            }
        }
    ))
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    if status == 'خراب':
        st.error("🔴 تجهیز نیاز به بررسی فوری دارد!")
        st.warning(" لطفاً تعمیرات پیشگیرانه انجام دهید")
    else:
        st.success("🟢 تجهیز در وضعیت مناسب است")
        st.info(" نیاز به اقدام فوری نیست")

# ─── جدول مقادیر ───────────────────────────────
st.markdown("---")
st.subheader("📋 مقادیر فعلی سنسورها")
data = {
    "سنسور": ["دمای هوا", "دمای پروسه", "سرعت چرخش", "گشتاور", "فرسودگی ابزار"],
    "مقدار": [air_temp, process_temp, rot_speed, torque, tool_wear],
    "واحد": ["K", "K", "RPM", "Nm", "min"]
}
st.dataframe(pd.DataFrame(data), use_container_width=True)