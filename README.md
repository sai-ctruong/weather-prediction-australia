# 🌦️ Dự Báo Thời Tiết Úc - Weather Prediction Australia

Ứng dụng dự báo thời tiết sử dụng Machine Learning với mô hình Stacking Ensemble để dự đoán khả năng mưa vào ngày hôm sau dựa trên các chỉ số khí tượng hiện tại.

## 📋 Mô tả

Dự án này sử dụng dữ liệu thời tiết từ Úc để huấn luyện mô hình Machine Learning dự đoán xác suất mưa. Ứng dụng web được xây dựng bằng Streamlit với giao diện thân thiện và dễ sử dụng.

### Đặc điểm chính:
- **Mô hình:** Stacking Ensemble (SVM + Random Forest)
- **Framework:** Streamlit
- **Dữ liệu:** weatherAUS.csv
- **Đặc trưng đầu vào:** 8 chỉ số khí tượng

## 🚀 Cài đặt

### Yêu cầu hệ thống
- Python 3.8+
- pip

### Các bước cài đặt

1. Clone repository:
```bash
git clone https://github.com/[your-username]/weather-prediction-australia.git
cd weather-prediction-australia
```

2. Tạo môi trường ảo (khuyến nghị):
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows
```

3. Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

4. Huấn luyện mô hình (nếu chưa có):
```bash
jupyter notebook Report_MachineLearning_Weather.ipynb
```
Chạy tất cả các cell trong notebook để tạo file mô hình trong thư mục `models/`

## 💻 Sử dụng

Chạy ứng dụng Streamlit:
```bash
streamlit run app.py
```

Ứng dụng sẽ mở tại `http://localhost:8501`

### Cách sử dụng:
1. Nhập các chỉ số khí tượng của ngày hôm nay:
   - Nhiệt độ thấp nhất và cao nhất
   - Lượng mưa
   - Độ ẩm lúc 9h sáng và 3h chiều
   - Áp suất lúc 9h sáng và 3h chiều
   - Hôm nay có mưa hay không

2. Nhấn nút "DỰ ĐOÁN THỜI TIẾT NGÀY MAI"

3. Xem kết quả dự đoán và xác suất

## 📊 Cấu trúc dự án

```
.
├── app.py                              # Ứng dụng Streamlit chính
├── Report_MachineLearning_Weather.ipynb # Notebook huấn luyện mô hình
├── weatherAUS.csv                      # Dữ liệu thời tiết
├── models/
│   ├── weather_stacking_model.pkl      # Mô hình đã huấn luyện
│   └── weather_scaler.pkl              # Bộ chuẩn hóa dữ liệu
├── requirements.txt                    # Thư viện Python
├── README.md                           # File này
└── .gitignore                          # Git ignore file
```

## 🤖 Mô hình Machine Learning

### Kiến trúc Stacking Ensemble:
- **Base Model 1:** Support Vector Machine (SVM) với kernel RBF
- **Base Model 2:** Random Forest (100 cây quyết định)
- **Meta Model:** Logistic Regression

### Đặc trưng đầu vào (8 features):
1. MinTemp - Nhiệt độ thấp nhất (°C)
2. MaxTemp - Nhiệt độ cao nhất (°C)
3. Rainfall - Lượng mưa (mm)
4. Humidity9am - Độ ẩm lúc 9h sáng (%)
5. Humidity3pm - Độ ẩm lúc 3h chiều (%)
6. Pressure9am - Áp suất lúc 9h sáng (hPa)
7. Pressure3pm - Áp suất lúc 3h chiều (hPa)
8. RainToday - Hôm nay có mưa không (Yes/No)

### Hiệu suất:
- Dữ liệu huấn luyện: 5,000 mẫu
- Tỷ lệ Train/Test: 80/20
- Chi tiết về độ chính xác có trong notebook

## 🛠️ Công nghệ sử dụng

- **Python 3.8+**
- **Streamlit** - Framework web app
- **scikit-learn** - Machine Learning
- **NumPy** - Xử lý số liệu
- **Pandas** - Xử lý dữ liệu
- **Joblib** - Lưu/tải mô hình

## 📝 License

Dự án này được phát hành dưới giấy phép MIT.

## 👥 Tác giả

Đồ án Machine Learning - Dự báo thời tiết Úc

## 🙏 Lời cảm ơn

- Dữ liệu từ Australian Bureau of Meteorology
- Cảm ơn cộng đồng Streamlit và scikit-learn
