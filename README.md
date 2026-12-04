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
| `title` | Văn bản tự do | Đếm độ dài ký tự, số từ và quét 10 từ khóa kỹ thuật bằng biên từ regex (`rf"\b{kw}"`: `fix`, `support`, `add`, `test`, `fail`, `error`, `cleanup`, `release`, `doc`, `sql`) | `title_len`, `title_word_count`, `kw_*` (12 biến) — bắt tín hiệu kỹ thuật chuẩn xác (không khớp nhầm từ con như `address`/`docker`) mà không gây bùng nổ số chiều. |
| `issue_type` | Danh mục (Nominal) | **One-Hot Encoding** (`pd.get_dummies(..., prefix='type', dtype=int)`) + `.reindex(..., fill_value=0)` khi test | `type_Bug`, `type_Improvement`, `type_New Feature`, `type_Task` (4 biến) — không áp đặt thứ tự giả giữa các loại công việc. |
| `priority` | Thứ bậc (Ordinal) | **Ordinal Encoding** (`Blocker=5`, `Critical=4`, `Major=3`, `Minor=2`, `Trivial=1`, mặc định `3`) | `priority_level` (1 biến) — giữ đúng thứ tự mức độ khẩn cấp quản trị. |
| `assignee` | Danh mục nhiều giá trị | Học từ điển `workload_map` (`value_counts().to_dict()`) **CHỈ TRÊN 80% TẬP TRAIN** (lưu vào `models/workload_map.json`; người mới = `1`) rồi bỏ tên thô | `assignee_workload` (1 biến) — loại bỏ hoàn toàn **Data Leakage** giữa Train/Test và chống lệch thang đo theo kích thước batch. |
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
- **Tương quan tuyến tính Pearson mạnh nhất với `is_delayed`:** `assignee_workload` (`-0.2833`), `priority_level` (`-0.2378`), `body_len` (`+0.1552`), `kw_fix` (`-0.1289`), `kw_test` (`-0.1006`), `kw_error` (`+0.0941`), `num_comments` (`+0.0826`). (Trong Apache Spark, nhân sự cốt cán `Core Maintainer` nhận nhiều task quen việc thường đóng task nhanh hơn nên tương quan mang dấu âm `-0.2833`, trong khi mô tả dài `body_len` phản ánh yêu cầu phức tạp dễ trễ hơn `+0.1552`.)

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
| **Test 20% nội bộ** (`n=120`) | Logistic Regression | 0.7836 | 0.7042 | `0.50` | 74.17% | 67.35% | 68.75% | 0.6804 | `[[56, 16], [15, 33]]` |
| **Test 20% nội bộ** (`n=120`) | Logistic Regression | 0.7836 | 0.7042 | `0.35` | 65.83% | 54.67% | 85.42% | 0.6667 | `[[38, 34], [7, 41]]` |
| **Test 20% nội bộ** (`n=120`) | **Random Forest** | **0.7914** | **0.7396** | `0.50` | 73.33% | 67.39% | 64.58% | 0.6596 | `[[57, 15], [17, 31]]` |
| **Test 20% nội bộ** (`n=120`) | **Random Forest** | **0.7914** | **0.7396** | **`0.35` (DSS)** | 69.17% | 57.75% | **85.42%** | **0.6891** | `[[42, 30], [7, 41]]` |
| **Thực tế mới** (`n=1.026`) | **Logistic Regression** | **0.8658** | **0.4706** | `0.50` | 84.11% | 46.48% | 43.14% | 0.4475 | `[[797, 76], [87, 66]]` |
| **Thực tế mới** (`n=1.026`) | **Logistic Regression** | **0.8658** | **0.4706** | `0.35` | 82.75% | 45.59% | 81.05% | 0.5835 | `[[725, 148], [29, 124]]` |
| **Thực tế mới** (`n=1.026`) | Random Forest | 0.8376 | 0.4163 | `0.50` | 83.63% | 44.90% | 43.14% | 0.4400 | `[[792, 81], [87, 66]]` |
| **Thực tế mới** (`n=1.026`) | **Random Forest** | **0.8376** | **0.4163** | **`0.35` (DSS)** | 76.22% | 36.96% | **84.31%** | 0.5139 | `[[653, 220], [24, 129]]` |

*(5-Fold Stratified CV trên 80% Train = 480 mẫu: Logistic Regression `0.6523 ± 0.0282`, Random Forest `0.6695 ± 0.0506`.)*

![ROC Comparison](reports/roc_comparison.png)

### Độ quan trọng đặc trưng (Random Forest MDI — 80% Train)

1. `assignee_workload`: **18.85%**
2. `body_len`: **14.89%**
3. `title_len`: **11.57%**
4. `created_hour`: **9.63%**
5. `title_word_count`: **8.25%**
6. `priority_level`: **7.99%**

![Feature Importance](reports/feature_importance.png)

---

## 6. Giới hạn kỹ thuật & Hướng khắc phục khi triển khai thực tế

1. **Tối ưu chi phí sai lầm theo ngưỡng DSS (`0.35`) & Phân tầng hành động:**
   - Trong quản lý Sprint, bỏ sót task trễ (**False Negative**) gây vỡ Sprint; cảnh báo nhầm (**False Positive**) chỉ tốn 2–3 phút kiểm tra trong Daily Standup. Hạ ngưỡng từ `0.50` xuống `0.35` giúp Random Forest nâng Recall từ **64.58% → 85.42%** (trên 20% Test nội bộ) và từ **43.14% → 84.31%** trên 1.026 task thực tế mới (bắt được **129/153** task trễ, thời gian trễ trung bình `11.71` ngày).
   - Trên Dashboard (RF `@0.35`), 349 cảnh báo (34.0%) được tách rõ: **Cấp độ 1 • Khẩn cấp (`189` task)** (`Blocker`/`Critical`, `≥ 2` module hoặc mô tả `≥ 1.200` ký tự → ghép đôi Senior), **Cấp độ 2 • Cân nhắc (`160` task)** (→ cắt giảm phạm vi phụ), và **Cấp độ 3 • An toàn (`677` task)**.
2. **Xử lý Data Drift ở `assignee_workload` & Label Shift (`40% → 14.91%`):**
   - Tỷ lệ trễ thực tế giảm từ **40%** (tập cũ) xuống **14.91%** (tập mới). Khi học `workload_map` độc lập trên 80% Train (lưu vào `models/workload_map.json`, người mới = `1`), mô hình loại bỏ hoàn toàn sự phình thang đo theo kích thước batch (`max = 47` vs `573`), nhờ đó Random Forest giữ vững **ROC-AUC = 0.8376** và **Recall@0.35 = 84.31%** trên dữ liệu mới.
   - **Hướng khắc phục khi mở rộng Production:** Chuẩn hóa `assignee_workload` theo **cửa sổ trượt 7–14 ngày cố định** (rolling window) trên Jira Webhook và hiệu chỉnh xác suất (Platt Scaling / Isotonic Regression) định kỳ khi *Label Shift* thay đổi.
3. **Tính thời điểm của `num_comments`:**
   - Dữ liệu lịch sử Jira lưu tổng comment tính tới lúc đóng task (`mean = 1.16` ở tập cũ, `1.02` ở tập mới). Khi chạy dự đoán **ngay lúc task vừa mới tạo** đầu Sprint, `num_comments` gần như bằng `0`, nên cần coi trường này là *proxy* đánh giá giữa Sprint (sau khi đã có trao đổi kỹ thuật) hoặc chỉ lấy số comment trước mốc đánh giá.
