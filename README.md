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
│   ├── eda.py                      # Phân tích mô tả (Mean, Median, IQR, Skewness, Heatmap) & phát hiện ngoại lai
│   ├── train_models.py             # Huấn luyện 100% tập mẫu cũ, benchmark 6 thuật toán (5-Fold CV) & test trên tập mới
│   └── dashboard.py                # Flask Web Dashboard tương tác điều phối Sprint & mô phỏng What-If (Live AI)
├── data/
│   ├── raw/
│   │   └── jira_spark_tasks_sample_600.xlsx  # Tập mẫu gốc 600 task (24/07/2026 – 26/10/2026, tỷ lệ 60/40)
│   └── processed/
│       └── processed_tasks_dataset.csv       # Ma trận đặc trưng đã chuẩn hóa từ tập mẫu gốc (600 x 25)
├── reports/
│   ├── eda_summary.csv             # Thống kê mô tả Mean, Std, Q1, Median, Q3, IQR, Skewness, Kurtosis
│   ├── eda_outliers.csv            # Phát hiện ngoại lai theo quy tắc Boxplot (1.5*IQR) và Z-score (|Z| > 3)
│   ├── eda_correlation_with_target.csv  # Tương quan Pearson giữa các đặc trưng và nhãn is_delayed
│   ├── eda_distribution_boxplot.png     # Histogram & Boxplot của duration_days và body_len
│   ├── eda_correlation_heatmap.png      # Ma trận tương quan Pearson các đặc trưng chính
│   ├── eda_delay_by_category.png        # Tỷ lệ trễ hạn theo issue_type và priority
│   ├── model_benchmark_cv.csv      # Bảng đối chứng 6 thuật toán (5-Fold CV trên tập cũ & test tập mới)
│   ├── evaluation_metrics.json     # Báo cáo chỉ số ROC-AUC, PR-AUC, Precision, Recall, F1, Confusion Matrix
│   ├── feature_importance.csv      # Độ quan trọng đặc trưng (Random Forest MDI)
│   ├── roc_comparison.png          # Biểu đồ so sánh đường cong ROC trên dữ liệu mới
│   └── feature_importance.png      # Biểu đồ Top 10 đặc trưng quan trọng nhất
├── docs/
│   ├── Hệ Thống Hỗ Trợ Ra Quyết Định Dự Báo Trễ Hạn Sprint.pdf  # Slide báo cáo đồ án (14 slide, kèm Demo & Benchmark)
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
| `title` | Văn bản tự do | Đếm độ dài ký tự, số từ và quét 10 từ khóa kỹ thuật (`fix`, `support`, `add`, `test`, `fail`, `error`, `cleanup`, `release`, `doc`, `sql`) | `title_len`, `title_word_count`, `kw_*` (12 biến) — bắt tín hiệu lỗi phức tạp từ tiêu đề mà không gây bùng nổ số chiều (curse of dimensionality). |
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

## 3. Phân tích mô tả & Ngoại lai (EDA — `src/eda.py`)

Bám sát nội dung chương **Descriptive Analysis (`DS07`)** và **Outlier Analysis (`DM08`)**, chạy `python src/eda.py` tạo ra các thống kê cho tập mẫu cũ (`n = 600`):

- **Độ lệch phân phối & Ngoại lai (`1.5 × IQR` và `|Z| > 3`):**
  - `duration_days`: `mean = 7.26` ngày nhưng `median = 3.13` ngày, `IQR = 8.35`, `skewness = 2.221`, `max = 69.3` ngày → có **54 outlier (`9.00%`)** theo ngưỡng `1.5×IQR` (và 14 điểm `|Z| > 3`). Độ lệch phải mạnh này lý giải vì sao dùng bài toán phân loại nhị phân (`> 5 ngày`) ổn định hơn hồi quy trực tiếp số ngày.
  - `body_len`: `mean = 954.67`, `median = 612.50`, `IQR = 1325.25`, `skewness = 2.170`, `max = 8970` → có **34 outlier (`5.67%`)** theo `1.5×IQR`.
  - `assignee_workload`: `mean = 16.98`, `median = 14.00`, `IQR = 27.00`, `max = 47`, `0` outlier.
- **Tương quan tuyến tính Pearson mạnh nhất với `is_delayed`:** `assignee_workload` (`-0.2833`), `priority_level` (`-0.2378`), `kw_error` (`+0.1662`), `body_len` (`+0.1552`).

![EDA Distribution and Boxplots](reports/eda_distribution_boxplot.png)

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

# 3. Chạy Phân tích Mô tả & Ngoại lai (DS07 & DM08)
python src/eda.py

# 4. Cào tập dữ liệu mới sau ngày 26/10/2026 từ Jira REST API
python src/crawl_new_tasks.py

# 5. Huấn luyện trên 100% tập cũ, benchmark 6 thuật toán (5-Fold CV) & test trên tập mới
python src/train_models.py

# 6. Khởi chạy Dashboard tương tác (mở trình duyệt tại http://127.0.0.1:8501)
python src/dashboard.py
```

---

## 5. Lý do chọn thuật toán & Kết quả thực nghiệm

### Tại sao chọn Logistic Regression & Random Forest?

1. **Logistic Regression (`StandardScaler` + `LogisticRegression`):**
   - Là mô hình phân loại tuyến tính cơ sở trong `DS08`: hàm mất mát **Log-Loss (Binary Cross-Entropy)** có tính lồi toàn cục (chỉ có 1 cực tiểu duy nhất), giải thích được chiều tác động của từng đặc trưng qua trọng số $w$, và theo lý thuyết `DS08` (slide 65) vượt trội hơn **Naïve Bayes** khi các đặc trưng có phụ thuộc nhau (ví dụ `title_len` và `title_word_count`).
   - Bắt buộc đi kèm chuẩn hóa Z-score (`StandardScaler`) vì biên độ giữa `body_len` (0–8.970) và `kw_*` (0–1) chênh lệch hàng nghìn lần.
2. **Random Forest (`n_estimators=300, max_depth=8`):**
   - Là mô hình phi tuyến lõi mở rộng từ **Decision Tree** (`DS09`, dùng tiêu chuẩn chia nhánh **Gini Impurity**). Một cây đơn lẻ rất dễ học vẹt (**Overfitting** / phương sai cao trên 600 mẫu); Random Forest kết hợp **Bagging** trên 300 cây có giới hạn độ sâu `max_depth=8` (Prepruning) và bỏ phiếu mềm (**Soft Voting**) giúp giảm phương sai rõ rệt, tự động bắt tương tác phi tuyến nhiều chiều, không cần chuẩn hóa thang đo và cung cấp độ quan trọng đặc trưng **MDI** (XAI).
3. **Đối chứng thực nghiệm với các thuật toán phân loại trong `DS09`:**

| Thuật toán | 5-Fold CV ROC-AUC (Tập cũ) | New Data ROC-AUC (1.026 task) | New Data PR-AUC | Recall @ 0.50 | Recall @ 0.35 (DSS) | Nhận xét |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Logistic Regression** (`StandardScaler`) | **0.7227 ± 0.0170** | **0.8690** | **0.4513** | 28.76% | 56.86% | Ổn định nhất ở CV, ngoại suy mượt khi workload biến động |
| **Gaussian Naive Bayes** | 0.6542 ± 0.0264 | 0.8508 | 0.4226 | 53.59% | 56.21% | Kém hơn LR trên CV do giả định độc lập có điều kiện bị vi phạm |
| **k-NN (`k=11`, scaled)** | 0.6791 ± 0.0608 | 0.8193 | 0.4043 | 18.95% | 68.63% | Phương sai CV cao, dự đoán chậm (Lazy Learner) |
| **Random Forest** (`n=300, depth=8`) | **0.7087 ± 0.0455** | **0.7749** | **0.3987** | 24.18% | **69.28%** | Giảm rõ rệt phương sai so với 1 Decision Tree; Recall@0.35 cao nhất |
| **Decision Tree** (`max_depth=6`) | 0.6590 ± 0.0690 | 0.6823 | 0.2864 | 31.37% | 58.17% | Dễ overfit, mất ~9.3% AUC so với Random Forest trên tập mới |
| **SVM (RBF Kernel)** | 0.7042 ± 0.0369 | 0.4772 | 0.2663 | 20.92% | 64.71% | Suy giảm mạnh (~ngẫu nhiên) khi phân phối tập mới trượt xa |

![ROC Comparison](reports/roc_comparison.png)

### Chi tiết 2 mô hình lõi tại ngưỡng `0.50` và `0.35` (trên 1.026 task mới)

| Mô hình | Ngưỡng | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| Logistic Regression | `0.50` | 83.72% | 43.14% | 28.76% | 0.3451 | `[[815, 58], [109, 44]]` |
| Logistic Regression | `0.35` | 83.43% | 45.55% | 56.86% | 0.5058 | `[[769, 104], [66, 87]]` |
| Random Forest | `0.50` | 84.99% | 49.33% | 24.18% | 0.3246 | `[[835, 38], [116, 37]]` |
| **Random Forest** | **`0.35` (DSS)** | 80.99% | 41.73% | **69.28%** | **0.5209** | `[[725, 148], [47, 106]]` |

### Độ quan trọng đặc trưng (Random Forest MDI)

1. `assignee_workload`: **18.65%**
2. `body_len`: **14.41%**
3. `title_len`: **10.86%**
4. `priority_level`: **9.45%**
5. `created_hour`: **8.74%**
6. `title_word_count`: **7.89%**

![Feature Importance](reports/feature_importance.png)

---

## 6. Giới hạn kỹ thuật & Hướng khắc phục khi triển khai thực tế

1. **Tối ưu chi phí sai lầm theo ngưỡng DSS (`0.35`):**
   - Trong quản lý Sprint, bỏ sót task trễ (**False Negative**) gây vỡ Sprint; cảnh báo nhầm (**False Positive**) chỉ tốn 2–3 phút kiểm tra trong Daily Standup. Hạ ngưỡng từ `0.50` xuống `0.35` giúp Random Forest nâng Recall từ **24.18%** lên **69.28%** (bắt được 106/153 task trễ, thời gian trễ trung bình `12.35` ngày).
2. **Trượt phân phối (`Data Drift` & `Label Shift`) ở `assignee_workload`:**
   - Tỷ lệ trễ thực tế giảm từ **40%** (tập cũ) xuống **14.91%** (tập mới). Đồng thời, `assignee_workload` đếm theo tổng số task trong cả batch nên thang đo tăng từ `max = 47` (600 task) lên `max = 573` (1.026 task).
   - **Hướng khắc phục khi vận hành thật:** Tính `assignee_workload` theo **cửa sổ trượt cố định** (ví dụ: số task đang mở của lập trình viên trong 7 hoặc 14 ngày gần nhất) và hiệu chỉnh xác suất (Platt Scaling / Isotonic Regression) định kỳ.
3. **Tính thời điểm của `num_comments`:**
   - Dữ liệu lịch sử Jira lưu tổng comment tính tới lúc đóng task (`mean = 1.16` ở tập cũ, `1.02` ở tập mới). Khi chạy dự đoán **ngay lúc task vừa mới tạo** đầu Sprint, `num_comments` gần như bằng `0`, nên cần coi trường này là *proxy* đánh giá giữa Sprint (sau khi đã có trao đổi kỹ thuật) hoặc chỉ lấy số comment trước mốc đánh giá.
