import streamlit as st
import numpy as np
import joblib
import os

# ============================================================
# CÀI ĐẶT GIAO DIỆN TRANG
# ============================================================
st.set_page_config(
    page_title="Dự Báo Thời Tiết Úc",
    page_icon="🌦️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- CSS tuỳ chỉnh ---
st.markdown("""
<style>
    /* ===== HEADER ===== */
    .main-header {
        text-align: center;
        padding: 1.2rem 0 0.4rem 0;
    }
    .main-header h1 {
        font-size: 2.4rem;
        background: linear-gradient(90deg, #42a5f5, #66bb6a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .sub-header {
        text-align: center;
        color: #adb5bd;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .sub-header b { color: #e0e0e0; }

    /* ===== BADGES ===== */
    .model-badge {
        display: inline-block;
        background: linear-gradient(135deg, #42a5f5, #ab47bc);
        color: #fff;
        padding: 0.35rem 1rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 1rem;
        letter-spacing: 0.02em;
    }

    /* ===== SECTION TITLES ===== */
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
        color: #e0e0e0;
        border-bottom: 2px solid rgba(255,255,255,0.12);
        padding-bottom: 0.35rem;
    }

    /* ===== RESULT CARDS ===== */
    .result-rain {
        background: linear-gradient(135deg, rgba(21,101,192,0.25), rgba(13,71,161,0.35));
        border-left: 5px solid #42a5f5;
        padding: 1.2rem 1.4rem;
        border-radius: 0.7rem;
        margin: 0.5rem 0;
    }
    .result-rain h3 { color: #fff !important; margin: 0; }
    .result-rain span { color: #64b5f6 !important; }

    .result-no-rain {
        background: linear-gradient(135deg, rgba(230,81,0,0.2), rgba(245,124,0,0.3));
        border-left: 5px solid #ffa726;
        padding: 1.2rem 1.4rem;
        border-radius: 0.7rem;
        margin: 0.5rem 0;
    }
    .result-no-rain h3 { color: #fff !important; margin: 0; }
    .result-no-rain span { color: #ffcc80 !important; }

    /* ===== PROBABILITY BAR ===== */
    .prob-container { margin: 1rem 0; }
    .prob-bar-bg {
        background: rgba(255,255,255,0.1);
        border-radius: 0.5rem;
        height: 1.6rem;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 0.5rem;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #fff;
        font-weight: 700;
        font-size: 0.85rem;
        text-shadow: 0 1px 3px rgba(0,0,0,0.4);
        transition: width 0.5s ease;
    }

    /* ===== FEATURE TABLE ===== */
    .feature-table {
        width: 100%;
        border-collapse: collapse;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        color: #e0e0e0;
    }
    .feature-table th, .feature-table td {
        padding: 0.5rem 0.7rem;
        border-bottom: 1px solid rgba(255,255,255,0.08);
        text-align: left;
    }
    .feature-table th {
        background: rgba(255,255,255,0.06);
        font-weight: 600;
        color: #adb5bd;
    }
    .feature-table td b { color: #90caf9; }

    /* ===== FOOTER ===== */
    .app-footer {
        text-align: center;
        color: #6c757d;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(255,255,255,0.08);
    }
    .app-footer code {
        color: #adb5bd;
        background: rgba(255,255,255,0.06);
        padding: 0.1rem 0.3rem;
        border-radius: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 1. TẢI MÔ HÌNH VÀ BỘ CHUẨN HÓA
# ============================================================
@st.cache_resource
def load_model():
    """Tải mô hình Stacking và bộ chuẩn hoá StandardScaler đã huấn luyện."""
    model_path = os.path.join("models", "weather_stacking_model.pkl")
    scaler_path = os.path.join("models", "weather_scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return None, None

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


model, scaler = load_model()

if model is None or scaler is None:
    st.error(
        "⚠️ **Không tìm thấy file mô hình!**\n\n"
        "Vui lòng chạy file Jupyter Notebook (`Report_MachineLearning_Weather.ipynb`) "
        "để huấn luyện và lưu mô hình trước khi sử dụng ứng dụng này."
    )
    st.stop()


# ============================================================
# 2. GIAO DIỆN NGƯỜI DÙNG
# ============================================================

# --- Header ---
st.markdown('<div class="main-header"><h1>🌦️ Dự Báo Thời Tiết Úc</h1></div>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">'
    'Nhập các chỉ số khí tượng của <b>ngày hôm nay</b> để dự báo ngày mai có mưa hay không.'
    '</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div style="text-align:center">'
    '<span class="model-badge">🤖 Stacking Ensemble &nbsp;(SVM + Random Forest)</span>'
    '</div>',
    unsafe_allow_html=True,
)

# --- Sidebar: Thông tin mô hình ---
with st.sidebar:
    st.header("ℹ️ Thông tin mô hình")
    st.markdown(
        """
        **Kiến trúc:** Stacking Ensemble
        - **Base model 1:** SVM (Kernel RBF)
        - **Base model 2:** Random Forest (100 cây)
        - **Meta model:** Logistic Regression

        **Dữ liệu huấn luyện:**
        - Nguồn: `weatherAUS.csv`
        - Mẫu: 5 000 bản ghi
        - Tỷ lệ Train/Test: 80 / 20

        **Đặc trưng đầu vào:**
        `MinTemp`, `MaxTemp`, `Rainfall`,
        `Humidity9am`, `Humidity3pm`,
        `Pressure9am`, `Pressure3pm`, `RainToday`
        """
    )

# --- Form nhập liệu ---
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">🌡️ Nhiệt độ & Lượng mưa</div>', unsafe_allow_html=True)

        min_temp = st.number_input(
            "Nhiệt độ thấp nhất (°C)",
            min_value=-10.0, max_value=50.0, value=15.0, step=0.5,
            help="Nhiệt độ thấp nhất dự kiến trong ngày, từ -10°C đến 50°C",
        )
        max_temp = st.number_input(
            "Nhiệt độ cao nhất (°C)",
            min_value=-10.0, max_value=55.0, value=25.0, step=0.5,
            help="Nhiệt độ cao nhất dự kiến trong ngày, từ -10°C đến 55°C",
        )
        rainfall = st.number_input(
            "Lượng mưa hôm nay (mm)",
            min_value=0.0, max_value=400.0, value=0.0, step=0.2,
            help="Tổng lượng mưa đo được trong ngày hôm nay (mm)",
        )
        rain_today = st.selectbox(
            "Hôm nay có mưa không?",
            ["Không (No)", "Có (Yes)"],
            help="Hôm nay trời có mưa hay không?",
        )

    with col2:
        st.markdown('<div class="section-title">💧 Độ ẩm & Áp suất</div>', unsafe_allow_html=True)

        hum_9am = st.slider(
            "Độ ẩm lúc 9h sáng (%)", 0, 100, 60,
            help="Độ ẩm tương đối đo lúc 9 giờ sáng",
        )
        hum_3pm = st.slider(
            "Độ ẩm lúc 3h chiều (%)", 0, 100, 50,
            help="Độ ẩm tương đối đo lúc 3 giờ chiều",
        )
        pres_9am = st.number_input(
            "Áp suất 9h sáng (hPa)",
            min_value=950.0, max_value=1060.0, value=1015.0, step=0.5,
            help="Áp suất khí quyển lúc 9 giờ sáng (hPa)",
        )
        pres_3pm = st.number_input(
            "Áp suất 3h chiều (hPa)",
            min_value=950.0, max_value=1060.0, value=1012.0, step=0.5,
            help="Áp suất khí quyển lúc 3 giờ chiều (hPa)",
        )

    submitted = st.form_submit_button(
        "🔮  DỰ ĐOÁN THỜI TIẾT NGÀY MAI",
        use_container_width=True,
    )


# ============================================================
# 3. XỬ LÝ DỰ ĐOÁN
# ============================================================
if submitted:
    # --- Kiểm tra logic đầu vào ---
    errors = []
    if max_temp <= min_temp:
        errors.append("❌ Nhiệt độ cao nhất phải lớn hơn nhiệt độ thấp nhất.")
    if pres_9am < 950 or pres_9am > 1060:
        errors.append("❌ Áp suất 9h sáng nằm ngoài khoảng hợp lý (950 – 1060 hPa).")
    if pres_3pm < 950 or pres_3pm > 1060:
        errors.append("❌ Áp suất 3h chiều nằm ngoài khoảng hợp lý (950 – 1060 hPa).")

    if errors:
        for err in errors:
            st.warning(err)
    else:
        # --- Tiền xử lý ---
        rain_today_num = 1 if rain_today == "Có (Yes)" else 0
        input_features = np.array([[
            min_temp, max_temp, rainfall,
            hum_9am, hum_3pm,
            pres_9am, pres_3pm,
            rain_today_num,
        ]])
        scaled_features = scaler.transform(input_features)

        # --- Dự đoán ---
        prediction = model.predict(scaled_features)
        prob = model.predict_proba(scaled_features)[0]  # [P(No Rain), P(Rain)]
        prob_rain = prob[1]
        prob_no_rain = prob[0]

        st.divider()

        # --- Kết quả ---
        if prediction[0] == 1:
            bar_color = "#1565c0"
            st.markdown(
                '<div class="result-rain">'
                '<h3 style="margin:0">🌧️ DỰ BÁO: Ngày mai <span style="color:#1565c0">CÓ MƯA</span></h3>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            bar_color = "#f9a825"
            st.markdown(
                '<div class="result-no-rain">'
                '<h3 style="margin:0">☀️ DỰ BÁO: Ngày mai <span style="color:#e65100">KHÔNG MƯA</span></h3>'
                '</div>',
                unsafe_allow_html=True,
            )

        # --- Thanh xác suất ---
        st.markdown("**Xác suất dự đoán:**")
        pct = int(prob_rain * 100)
        st.markdown(
            f'<div class="prob-container">'
            f'<div class="prob-bar-bg">'
            f'<div class="prob-bar-fill" style="width:{pct}%; background:{bar_color}">'
            f'{prob_rain:.1%}'
            f'</div></div></div>',
            unsafe_allow_html=True,
        )

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.metric("☀️ Không mưa", f"{prob_no_rain:.1%}")
        with r_col2:
            st.metric("🌧️ Có mưa", f"{prob_rain:.1%}")

        # --- Lời khuyên ---
        if prediction[0] == 1:
            if prob_rain >= 0.8:
                advice = "⛈️ Khả năng mưa **rất cao**. Hãy mang theo ô (dù) và áo mưa!"
            elif prob_rain >= 0.6:
                advice = "🌧️ Khả năng mưa **khá cao**. Nên chuẩn bị áo mưa phòng khi cần."
            else:
                advice = "🌦️ Có khả năng mưa nhưng **chưa chắc chắn lắm**. Nên mang theo ô dự phòng."
        else:
            if prob_no_rain >= 0.8:
                advice = "☀️ Thời tiết **rất đẹp**, thích hợp cho hoạt động ngoài trời!"
            elif prob_no_rain >= 0.6:
                advice = "🌤️ Thời tiết **khá tốt**, nhưng vẫn nên để ý trời nhé."
            else:
                advice = "⛅ Trời **có thể thay đổi**. Nên theo dõi thêm dự báo thời tiết."

        st.info(f"💡 **Lời khuyên:** {advice}")

        # --- Bảng tóm tắt đầu vào ---
        with st.expander("📋 Xem tóm tắt dữ liệu đầu vào"):
            feature_names = [
                "Nhiệt độ thấp nhất (°C)",
                "Nhiệt độ cao nhất (°C)",
                "Lượng mưa hôm nay (mm)",
                "Độ ẩm 9h sáng (%)",
                "Độ ẩm 3h chiều (%)",
                "Áp suất 9h sáng (hPa)",
                "Áp suất 3h chiều (hPa)",
                "Hôm nay có mưa?",
            ]
            feature_values = [
                f"{min_temp:.1f}",
                f"{max_temp:.1f}",
                f"{rainfall:.1f}",
                f"{hum_9am}",
                f"{hum_3pm}",
                f"{pres_9am:.1f}",
                f"{pres_3pm:.1f}",
                rain_today,
            ]
            rows = "".join(
                f"<tr><td>{n}</td><td><b>{v}</b></td></tr>"
                for n, v in zip(feature_names, feature_values)
            )
            st.markdown(
                f'<table class="feature-table">'
                f'<tr><th>Đặc trưng</th><th>Giá trị</th></tr>'
                f'{rows}</table>',
                unsafe_allow_html=True,
            )

# --- Footer ---
st.markdown(
    '<div class="app-footer">'
    '🎓 Đồ án Machine Learning — Mô hình Stacking Ensemble (SVM + Random Forest)<br>'
    'Dữ liệu: <code>weatherAUS.csv</code> &nbsp;|&nbsp; Framework: Streamlit'
    '</div>',
    unsafe_allow_html=True,
)