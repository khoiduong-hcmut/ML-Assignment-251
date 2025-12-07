# 🎬 IMDB Movie Success Prediction
**Dự đoán sự thành công của phim điện ảnh dựa trên dữ liệu lịch sử từ IMDB.**
Dự án này xây dựng một Machine Learning Pipeline hoàn chỉnh để dự đoán liệu một bộ phim có được coi là "thành công" hay không. Pipeline bao gồm các bước từ tự động tải dữ liệu, làm sạch, trích xuất đặc trưng (feature engineering), huấn luyện nhiều mô hình (Logistic Regression, SVM, Random Forest, XGBoost) và đánh giá thống kê.

## 👥 Sinh Viên Thực Hiện

| STT | Họ và Tên | MSSV |
|:---:|:---|:---:|
| 1 | Dương Minh Khôi | 2433157 |
| 2 | Lê Minh Triết | 2433229 |
| 3 | Lê Nguyễn Anh Tuấn | 2233222 |
| 4 | Trần Việt Hoàng | 2211122 |
| 5 | Trần Duy Hoàng | 2211117 |

**Giảng viên hướng dẫn:** Thầy Trương Vĩnh Lân

## 🎯 Mục tiêu & Định nghĩa
Mục tiêu là bài toán Binary Classification (Phân loại nhị phân).Một bộ phim được định nghĩa là "Thành công" (1) nếu thỏa mãn đồng thời 2 điều kiện:
- **Average Rating** $\ge$ 6.5
- **Number of Votes** $\ge$ 5000

Ngược lại là "Không thành công" (0).

## 📂 Cấu trúc Dự án

Dự án được tổ chức theo mô hình Modular:

```text
.
│
├── 📂 data/                   # Chứa dữ liệu thô tải về từ IMDB (.tsv)
│
├── 📂 features/               # Chứa dữ liệu đã qua xử lý (Cached Parquet files)
│   ├── X_train.parquet
│   ├── y_train.parquet
│   └── ...
│
├── 📂 modules/                # Source code chính (Core Logic)
│   ├── __init__.py
│   ├── config.py           # Cấu hình đường dẫn và tham số toàn cục
│   ├── data_loader.py      # Tải, giải nén và merge dữ liệu thô
│   ├── eda.py              # Phân tích khám phá dữ liệu (Vẽ biểu đồ PDF)
│   ├── feature_engineering.py # Xử lý biến, Target Encoding, chia tập Train/Test
│   ├── model_trainer.py    # Định nghĩa Pipeline và GridSearch cho các models
│   └── evaluation.py       # Đánh giá, vẽ ROC/PR Curves, McNemar Test
│
├── 📂 notebooks/              # Chứa Jupyter Notebook dùng để thử nghiệm/demo
│   └── notebook.ipynb
│
├── 📂 reports/                # Nơi chứa kết quả đầu ra (PDF/CSV)
│
├── 📂 scripts/                # Các script hỗ trợ chạy dự án
│   ├── init.sh             # Script khởi tạo môi trường
│   └── start.sh            # Script chạy pipeline
│
├── 📜 main.py                 # File Python điều phối chính (Orchestrator)
├── 📜 requirements.txt        # Danh sách các thư viện cần thiết
└── 📜 README.md
```

# 🛠 Yêu cầu Hệ thống
- Hệ điều hành: Linux, macOS (hoặc Windows sử dụng WSL/Git Bash).
- Python: 3.8 trở lên.RAM: Khuyến nghị tối thiểu 4GB (do xử lý dataset IMDB khá lớn).
- Hướng dẫn Cài đặt & Chạy

    1. **Khởi tạo (Chạy lần đầu tiên)**

Script `init.sh` sẽ tự động tạo môi trường ảo (venv), nâng cấp pip và cài đặt toàn bộ thư viện cần thiết.
```bash
# Cấp quyền thực thi
chmod +x init.sh start.sh

# Chạy script khởi tạo
./init.sh
```

2. **Chạy Pipeline**

Để chạy toàn bộ quy trình (Tải data -> EDA -> Train -> Evaluate), sử dụng `start.sh`:

```bash
./start.sh
```

**Cơ chế Caching thông minh:**
- Hệ thống sẽ tự động kiểm tra xem Features đã được tạo chưa.
- Nếu đã có file trong thư mục features/, hệ thống sẽ Load từ ổ cứng (mất vài giây) thay vì tính toán lại (mất vài phút).

3. **Cập nhật & Chạy lại (Force Update)**
Nếu sửa đổi logic trong feature_engineering.py (ví dụ: thêm cột mới, đổi cách xử lý dữ liệu) và muốn ép hệ thống tính toán lại, hãy dùng cờ `--reload`:
```bash
./start.sh --reload
```
# **Chi tiết Kỹ thuật**

## **Feature Engineering**

Chúng tôi sử dụng các kỹ thuật sau để xử lý dữ liệu:

- **Numerical Features**: `startYear`, `runtimeMinutes` (Imputation + Standard Scaling).

- **Categorical Features**: `primary_genre` (One-Hot Encoding).

- **High-Cardinality Features**: `casts_nconst` (Diễn viên), `directors_nconst` (Đạo diễn).

    - Sử dụng kỹ thuật Target Encoding (có Smoothing) để chuyển đổi danh sách ID diễn viên thành chỉ số ảnh hưởng đến khả năng thành công của phim.
## **Models**: 
Hệ thống huấn luyện và so sánh 4 mô hình:
- **Logistic Regression**: Baseline model, có sử dụng PCA để giảm chiều dữ liệu.

- **Linear SVM**: Sử dụng CalibratedClassifierCV để có thể dự đoán xác suất (probability).

- **Random Forest**: Mô hình Ensemble mạnh mẽ, handle tốt dữ liệu phi tuyến tính.

- **XGBoost**: Gradient Boosting, thường cho kết quả tốt nhất trên dữ liệu dạng bảng.

## **Evaluation (Đánh giá)**

- **Metrics**: F1-Score (Ưu tiên), Precision, Recall, AUC-ROC.

- **Visualizations**: ROC Curves, Precision-Recall Curves.

- **Statistical Test**: Sử dụng McNemar's Test để kiểm định xem sự khác biệt giữa các mô hình có ý nghĩa thống kê hay không. 

# **Kết quả đầu ra**

Sau khi chạy xong, hãy kiểm tra thư mục reports/:

| File | Mô tả |
| :--- | :--- |
| `eda_report.pdf` | Chứa các biểu đồ phân bố dữ liệu, tương quan biến số. |
| `model_comparison.pdf` | Chứa biểu đồ so sánh hiệu năng các model và Feature Importance. |
| `summary_metrics.csv` | File Excel/CSV chứa bảng điểm chi tiết của từng model. |