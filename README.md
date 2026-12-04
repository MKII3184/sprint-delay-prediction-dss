# Hệ Thống Hỗ Trợ Ra Quyết Định Dự Báo Nguy Cơ Trễ Hạn Sprint & Điều Phối Nguồn Lực (DSS)

Hệ thống học máy hỗ trợ **Project Manager / Scrum Master** nhận diện sớm các task có nguy cơ trễ hạn ngay khi lập kế hoạch hoặc giữa chu kỳ Sprint, sử dụng dữ liệu thực tế của dự án **Apache Spark** từ Jira REST API.

> **Định nghĩa nhãn trễ hạn (`is_delayed`):** Task có thời gian xử lý thực tế `duration_days > 5.0` ngày (tính từ `created` đến `resolutiondate`) được gán nhãn `1` (Trễ hạn); ngược lại gán nhãn `0` (Đúng hạn).

---

## 1. Cấu trúc repository

```text
.
├── src/
│   ├── __init__.py
│   ├── crawl_tasks.py              # Cào 600 task mới nhất từ Apache Spark Jira REST API
│   ├── crawl_new_tasks.py          # Cào các task mới sau mốc 26/10/2026 để kiểm thử ngoài thời gian
│   ├── dataprocess.py              # Tiền xử lý & tạo 24 đặc trưng số học từ data/raw/jira_spark_tasks_sample_600.xlsx
│   ├── eda.py                      # Phân tích mô tả (Mean, Median, IQR, Skewness, Histogram, Heatmap)
│   ├── train_models.py             # Huấn luyện 80% tập cũ, kiểm thử 20% nội bộ -> test 1.026 task thực tế mới
│   └── dashboard.py                # Flask Web Dashboard tương tác điều phối Sprint & mô phỏng What-If (Live AI)
├── data/
│   ├── raw/
│   │   └── jira_spark_tasks_sample_600.xlsx  # Tập mẫu gốc 600 task (24/07/2026 – 26/10/2026, tỷ lệ 60/40)
│   └── processed/
│       └── processed_tasks_dataset.csv       # Ma trận đặc trưng đã chuẩn hóa từ tập mẫu gốc (600 x 25)
├── reports/
│   ├── eda_summary.csv             # Thống kê mô tả Mean, Std, Q1, Median, Q3, IQR, Skewness, Kurtosis
│   ├── eda_correlation_with_target.csv  # Tương quan Pearson giữa các đặc trưng và nhãn is_delayed
│   ├── eda_distribution.png        # Histogram phân bố của duration_days và body_len
│   ├── eda_correlation_heatmap.png # Ma trận tương quan Pearson các đặc trưng chính
│   ├── eda_delay_by_category.png   # Tỷ lệ trễ hạn theo issue_type và priority
│   ├── evaluation_metrics.json     # Báo cáo chỉ số 5-Fold CV, ROC-AUC, PR-AUC, Precision, Recall, F1, CM
│   ├── feature_importance.csv      # Độ quan trọng đặc trưng (Random Forest MDI)
│   ├── roc_comparison.png          # Biểu đồ so sánh đường cong ROC trên dữ liệu mới
│   └── feature_importance.png      # Biểu đồ Top 10 đặc trưng quan trọng nhất
├── docs/
│   ├── Hệ Thống Hỗ Trợ Ra Quyết Định Dự Báo Trễ Hạn Sprint.pdf  # Slide báo cáo đồ án (14 slide, kèm Demo)
│   └── Kich_Ban_Thuyet_Trinh_Khach_Hang.md                      # Kịch bản thuyết trình & Live Demo cho khách hàng
├── models/                         # Chứa file nhị phân mô hình *.joblib khi chạy train_models.py (gitignore)
├── requirements.txt
├── PythonApplication1.pyproj
├── PythonApplication1.slnx
└── .gitignore
```

> **Ghi chú:** Tập dữ liệu mẫu gốc trước đây có tên `github_tasks_dataset.xlsx`, đã được đổi thành `data/raw/jira_spark_tasks_sample_600.xlsx` để phản ánh đúng nguồn dữ liệu Jira (`SPARK-*`). Các tệp sinh tự động (`data/raw/jira_tasks_*.csv`, `data/processed/processed_new_tasks_after_oct26.csv`, `models/*.joblib`, `reports/new_data_predictions.csv`) được đưa vào `.gitignore`.

---

## 2. Nguồn dữ liệu & Cách xử lý từng trường dữ liệu

### Nguồn thu thập (Jira REST API)
- **API:** `https://issues.apache.org/jira/rest/api/2/search` (`project = SPARK`)
- **Bộ lọc JQL:** `status in (Resolved, Closed) AND resolution = Fixed AND issuetype in ('Bug', 'Improvement', 'New Feature', 'Task')` (loại bỏ `Sub-task` để tránh phân mảnh nhỏ lẻ và nhiễu dồn việc).
- **Tập huấn luyện mẫu cũ (`data/raw/jira_spark_tasks_sample_600.xlsx`):**
  - 600 task (`SPARK-58315` → `SPARK-60568`), `created_at` từ `24/07/2026` đến `26/10/2026` (`resolved_at` đến `27/10/2026`).
  - Phân bố nhãn: **360 đúng hạn (60%) / 240 trễ hạn (40%)** — `0` giá trị thiếu, `0` bản ghi trùng lặp.
- **Tập kiểm thử ngoài thời gian (`src/crawl_new_tasks.py`):**
  - 1.026 task mới tạo sau `26/10/2026` (`26/10/2026 23:27:43` → `04/12/2026 10:57:56`).
  - Phân bố nhãn thực tế: **873 đúng hạn (85.09%) / 153 trễ hạn (14.91%)**.

### Bảng xử lý chi tiết 12 trường thô → 24 đặc trưng số học

| Trường thô | Kiểu thuộc tính (DS03) | Cách xử lý trong `dataprocess.py` / `train_models.py` | Đặc trưng đầu ra & Lý do |
| --- | --- | --- | --- |
| `task_key` | Định danh (Nominal ID) | **Loại bỏ** | Mã định danh duy nhất không mang quy luật tổng quát, tránh học vẹt ID. |
| `title` | Văn bản tự do | Đếm độ dài ký tự, số từ và quét 10 từ khóa kỹ thuật (`fix`, `support`, `add`, `test`, `fail`, `error`, `cleanup`, `release`, `doc`, `sql`) | `title_len`, `title_word_count`, `kw_*` (12 biến) — bắt tín hiệu lỗi phức tạp từ tiêu đề mà không gây bùng nổ số chiều. |
| `issue_type` | Danh mục (Nominal) | **One-Hot Encoding** (`pd.get_dummies(..., prefix='type', dtype=int)`) + `.reindex(..., fill_value=0)` khi test | `type_Bug`, `type_Improvement`, `type_New Feature`, `type_Task` (4 biến) — không áp đặt thứ tự giả giữa các loại công việc. |
| `priority` | Thứ bậc (Ordinal) | **Ordinal Encoding** (`Blocker=5`, `Critical=4`, `Major=3`, `Minor=2`, `Trivial=1`, mặc định `3`) | `priority_level` (1 biến) — giữ đúng thứ tự mức độ khẩn cấp quản trị. |
| `assignee` | Danh mục nhiều giá trị | Đếm số task mỗi nhân sự đảm nhận (`value_counts().to_dict()`) rồi bỏ tên thô | `assignee_workload` (1 biến) — lượng hóa tải trọng công việc thay vì One-Hot >100 tên lập trình viên gây ma trận thưa. |
| `num_comments` | Tỷ lệ (Ratio) | Giữ nguyên số nguyên | `num_comments` (1 biến) — phản ánh mức độ trao đổi/tranh luận kỹ thuật. |
| `body_len` | Tỷ lệ (Ratio) | Đếm số ký tự mô tả (`description`) đã làm sạch xuống dòng | `body_len` (1 biến) — đo độ chi tiết của đặc tả kỹ thuật. |
| `num_components` | Tỷ lệ (Ratio) | Đếm số module/component liên quan | `num_components` (1 biến) — phản ánh độ phụ thuộc liên module. |
| `created_at` | Thời gian (Interval) | Tách giờ tạo, thứ trong tuần và cờ cuối tuần (`[5, 6]`), sau đó bỏ mốc ngày thô | `created_hour`, `created_dayofweek`, `is_created_weekend` (3 biến) — bắt chu kỳ làm việc và độ trễ tiếp nhận cuối tuần. |
| `resolved_at` | Thời gian tương lai | **Loại bỏ bắt buộc** | Chứa thông tin tương lai sau khi task đóng — loại bỏ để chống **Data Leakage**. |
| `duration_days` | Số thực tương lai | Dùng để tạo nhãn `is_delayed`, sau đó **loại bỏ bắt buộc** | Biến mục tiêu dẫn xuất — giữ lại sẽ làm rò rỉ nhãn 100%. |
| `is_delayed` | Nhị phân bất đối xứng | Giữ làm biến mục tiêu (`1` nếu `duration_days > 5.0`, ngược lại `0`) | Nhãn dự báo của bài toán phân loại nhị phân. |

---

## 3. Phân tích mô tả (EDA — `src/eda.py`)

Bám sát nội dung chương **Descriptive Analysis (`DS07`)**, chạy `python src/eda.py` tạo ra các thống kê cho tập mẫu cũ (`n = 600`):

- **Xu hướng trung tâm & độ phân tán:**
  - `duration_days`: `mean = 7.256` ngày, `median = 3.13` ngày, `IQR = 8.353`, `skewness = 2.221`, `max = 69.3` ngày. Độ lệch phải mạnh cho thấy phần lớn task xong nhanh nhưng một số task phức tạp kéo dài nhiều tuần — lý giải vì sao bài toán phân loại nhị phân (`> 5 ngày`) ổn định hơn hồi quy trực tiếp số ngày.
  - `body_len`: `mean = 954.67`, `median = 612.50`, `IQR = 1325.25`, `skewness = 2.170`, `max = 8970`.
  - `assignee_workload`: `mean = 16.98`, `median = 14.00`, `IQR = 27.00`, `max = 47`.
- **Tương quan tuyến tính Pearson mạnh nhất với `is_delayed`:** `assignee_workload` (`-0.2833`), `priority_level` (`-0.2378`), `kw_error` (`+0.1662`), `body_len` (`+0.1552`).

![EDA Distribution](reports/eda_distribution.png)

![EDA Correlation Heatmap](reports/eda_correlation_heatmap.png)

![EDA Delay by Category](reports/eda_delay_by_category.png)

---

## 4. Hướng dẫn cài đặt & chạy toàn bộ pipeline

Yêu cầu Python 3.10+.

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. (Tùy chọn) Tạo lại data/processed/processed_tasks_dataset.csv từ tập mẫu thô
python src/dataprocess.py

# 3. Chạy Phân tích Mô tả (EDA)
python src/eda.py

# 4. Cào tập dữ liệu mới sau ngày 26/10/2026 từ Jira REST API
python src/crawl_new_tasks.py

# 5. Huấn luyện (80% Train = 480) -> Test nội bộ (20% = 120) -> Test thực tế (1.026 task mới)
python src/train_models.py

# 6. Khởi chạy Dashboard tương tác (mở trình duyệt tại http://127.0.0.1:8501)
python src/dashboard.py
```

---

## 5. Lý do chọn thuật toán & Kết quả thực nghiệm

### Tại sao kết hợp Logistic Regression & Random Forest?

1. **Logistic Regression (`StandardScaler` + `LogisticRegression`):**
   - Là mô hình phân loại tuyến tính cơ sở (`DS08`): hàm mất mát **Log-Loss (Binary Cross-Entropy)** có tính lồi toàn cục (luôn tìm được cực tiểu duy nhất), giải thích được chiều tác động của từng đặc trưng qua trọng số và xếp hạng rủi ro rất ổn định.
   - Bắt buộc đi kèm chuẩn hóa Z-score (`StandardScaler`) vì biên độ giữa `body_len` (0–8.970) và `kw_*` (0–1) chênh lệch hàng nghìn lần.
2. **Random Forest (`n_estimators=300, max_depth=8`):**
   - Là mô hình phi tuyến lõi mở rộng từ cây quyết định (`DS09`, dùng tiêu chuẩn chia nhánh **Gini Impurity**). Kết hợp **Bagging** trên 300 cây có giới hạn độ sâu `max_depth=8` (Prepruning) và bỏ phiếu mềm (**Soft Voting**) giúp giảm phương sai (chống Overfitting trên 600 mẫu), tự động bắt tương tác phi tuyến nhiều chiều, không cần chuẩn hóa thang đo và cung cấp độ quan trọng đặc trưng **MDI** (XAI).

### Kết quả đánh giá 2 bước: 20% Test nội bộ (120 task) → Dữ liệu thực tế mới (1.026 task)

| Giai đoạn kiểm thử | Mô hình | ROC-AUC | PR-AUC | Ngưỡng | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Test 20% nội bộ** (`n=120`) | Logistic Regression | 0.7729 | 0.7037 | `0.50` | 71.67% | 65.22% | 62.50% | 0.6383 | `[[56, 16], [18, 30]]` |
| **Test 20% nội bộ** (`n=120`) | Logistic Regression | 0.7729 | 0.7037 | `0.35` | 65.83% | 54.93% | 81.25% | 0.6555 | `[[40, 32], [9, 39]]` |
| **Test 20% nội bộ** (`n=120`) | **Random Forest** | **0.7931** | **0.7461** | `0.50` | 72.50% | 68.29% | 58.33% | 0.6292 | `[[59, 13], [20, 28]]` |
| **Test 20% nội bộ** (`n=120`) | **Random Forest** | **0.7931** | **0.7461** | **`0.35` (DSS)** | 69.17% | 57.97% | **83.33%** | **0.6838** | `[[43, 29], [8, 40]]` |
| **Thực tế mới** (`n=1.026`) | **Logistic Regression** | **0.8705** | **0.4570** | `0.50` | 84.21% | 45.79% | 32.03% | 0.3769 | `[[815, 58], [104, 49]]` |
| **Thực tế mới** (`n=1.026`) | **Logistic Regression** | **0.8705** | **0.4570** | `0.35` | 83.33% | 45.54% | 60.13% | 0.5183 | `[[763, 110], [61, 92]]` |
| **Thực tế mới** (`n=1.026`) | Random Forest | 0.7644 | 0.3902 | `0.50` | 83.63% | 42.11% | 26.14% | 0.3226 | `[[818, 55], [113, 40]]` |
| **Thực tế mới** (`n=1.026`) | **Random Forest** | 0.7644 | 0.3902 | **`0.35` (DSS)** | 78.56% | 38.33% | **71.90%** | 0.5000 | `[[696, 177], [43, 110]]` |

*(5-Fold Stratified CV trên 80% Train = 480 mẫu: Logistic Regression `0.6607 ± 0.0270`, Random Forest `0.6725 ± 0.0576`.)*

![ROC Comparison](reports/roc_comparison.png)

### Độ quan trọng đặc trưng (Random Forest MDI — 80% Train)

1. `assignee_workload`: **17.93%**
2. `body_len`: **14.74%**
3. `title_len`: **10.67%**
4. `created_hour`: **9.83%**
5. `priority_level`: **8.36%**
6. `title_word_count`: **8.04%**

![Feature Importance](reports/feature_importance.png)

---

## 6. Giới hạn kỹ thuật & Hướng khắc phục khi triển khai thực tế

1. **Tối ưu chi phí sai lầm theo ngưỡng DSS (`0.35`):**
   - Trong quản lý Sprint, bỏ sót task trễ (**False Negative**) gây vỡ Sprint; cảnh báo nhầm (**False Positive**) chỉ tốn 2–3 phút kiểm tra trong Daily Standup. Hạ ngưỡng từ `0.50` xuống `0.35` giúp Random Forest nâng Recall từ **58.33% → 83.33%** (trên 20% Test nội bộ) và từ **26.14% → 71.90%** trên 1.026 task thực tế mới (bắt được 110/153 task trễ, thời gian trễ trung bình `12.20` ngày).
2. **Trượt phân phối (`Data Drift` & `Label Shift`) ở `assignee_workload`:**
   - Tỷ lệ trễ thực tế giảm từ **40%** (tập cũ) xuống **14.91%** (tập mới). Đồng thời, `assignee_workload` đếm theo tổng số task trong cả batch nên thang đo tăng từ `max = 47` (600 task) lên `max = 573` (1.026 task).
   - **Hướng khắc phục khi vận hành thật:** Tính `assignee_workload` theo **cửa sổ trượt cố định** (ví dụ: số task đang mở của lập trình viên trong 7 hoặc 14 ngày gần nhất) và hiệu chỉnh xác suất (Platt Scaling / Isotonic Regression) định kỳ.
3. **Tính thời điểm của `num_comments`:**
   - Dữ liệu lịch sử Jira lưu tổng comment tính tới lúc đóng task (`mean = 1.16` ở tập cũ, `1.02` ở tập mới). Khi chạy dự đoán **ngay lúc task vừa mới tạo** đầu Sprint, `num_comments` gần như bằng `0`, nên cần coi trường này là *proxy* đánh giá giữa Sprint (sau khi đã có trao đổi kỹ thuật) hoặc chỉ lấy số comment trước mốc đánh giá.
