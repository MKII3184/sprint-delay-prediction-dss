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
│   ├── dataprocess.py              # Tiền xử lý & tạo 24 đặc trưng số học từ data/raw/github_tasks_dataset.xlsx
│   └── train_models.py             # Huấn luyện trên 100% tập mẫu cũ & đánh giá trên tập dữ liệu mới
├── data/
│   ├── raw/
│   │   └── github_tasks_dataset.xlsx       # Tập dữ liệu mẫu gốc (600 task, 24/07/2026 – 26/10/2026, tỷ lệ 60/40)
│   └── processed/
│       └── processed_tasks_dataset.csv     # Ma trận đặc trưng đã chuẩn hóa từ tập mẫu gốc (600 x 25)
├── reports/
│   ├── evaluation_metrics.json     # Báo cáo chỉ số ROC-AUC, PR-AUC, Precision, Recall, F1, Confusion Matrix
│   ├── feature_importance.csv      # Độ quan trọng đặc trưng (Random Forest MDI)
│   ├── roc_comparison.png          # Biểu đồ so sánh đường cong ROC trên dữ liệu mới
│   └── feature_importance.png      # Biểu đồ Top 10 đặc trưng quan trọng nhất
├── docs/
│   └── Hệ Thống Hỗ Trợ Ra Quyết Định Dự Báo Trễ Hạn Sprint.pdf  # Slide báo cáo đồ án
├── models/                         # Chứa các file mô hình *.joblib khi chạy train_models.py (được gitignore)
├── requirements.txt                # Danh sách thư viện Python cần thiết
├── PythonApplication1.pyproj       # Cấu hình Visual Studio Python Project
├── PythonApplication1.slnx         # Visual Studio Solution
└── .gitignore
```

Các tệp sinh ra tự động trong quá trình cào lại dữ liệu và huấn luyện (`data/raw/jira_tasks_*.csv`, `data/processed/processed_new_tasks_after_oct26.csv`, `models/*.joblib`, `reports/new_data_predictions.csv`) đã được đưa vào `.gitignore` để giữ repository gọn nhẹ; chỉ cần chạy lại các script trong `src/` là tái tạo đầy đủ.

---

## 2. Dữ liệu & Kỹ nghệ đặc trưng (Feature Engineering)

### Nguồn dữ liệu
- **API:** `https://issues.apache.org/jira/rest/api/2/search` (`project = SPARK`)
- **Bộ lọc JQL:** `status in (Resolved, Closed) AND resolution = Fixed AND issuetype in ('Bug', 'Improvement', 'New Feature', 'Task')` (loại bỏ `Sub-task` để tránh nhiễu phân mảnh công việc).
- **Tập huấn luyện mẫu cũ (`github_tasks_dataset.xlsx`):**
  - **Số lượng:** 600 task (`SPARK-58315` → `SPARK-60568`)
  - **Khoảng thời gian `created_at`:** `24/07/2026` – `26/10/2026` (`resolved_at`: `25/07/2026` – `27/10/2026`)
  - **Phân bố nhãn:** **360 đúng hạn (60%) / 240 trễ hạn (40%)**
- **Tập kiểm thử ngoài thời gian (`crawl_new_tasks.py`):**
  - **Số lượng:** 1.026 task mới tạo sau `26/10/2026` (`26/10/2026 23:27:43` → `04/12/2026 10:57:56`)
  - **Phân bố nhãn thực tế:** **873 đúng hạn (85.09%) / 153 trễ hạn (14.91%)**

### 24 đặc trưng đầu vào (chống rò rỉ dữ liệu)
`src/dataprocess.py` loại bỏ toàn bộ biến chứa thông tin tương lai (`resolved_at`, `duration_days`) và các cột định danh thô (`task_key`, `title`, `assignee`, `priority`, `created_at`), giữ lại 3 nhóm biến số học:

1. **Tải trọng & Lịch biểu (4 biến):**
   - `assignee_workload`: số lượng task người được giao đang đảm nhận trong tập dữ liệu.
   - `created_hour`, `created_dayofweek`, `is_created_weekend`: giờ tạo, thứ trong tuần và cờ cuối tuần.
2. **Yêu cầu & Phức tạp (3 biến):**
   - `body_len`: độ dài phần mô tả kỹ thuật.
   - `num_components`: số module/component liên quan.
   - `num_comments`: số lượt trao đổi trên issue.
3. **Ngữ nghĩa tiêu đề & Ưu tiên quản trị (17 biến):**
   - `title_len`, `title_word_count`: độ dài ký tự và số từ của tiêu đề.
   - `kw_fix`, `kw_support`, `kw_add`, `kw_test`, `kw_fail`, `kw_error`, `kw_cleanup`, `kw_release`, `kw_doc`, `kw_sql`: 10 cờ từ khóa kỹ thuật trong tiêu đề.
   - `priority_level`: mã hóa thứ tự (`Blocker=5`, `Critical=4`, `Major=3`, `Minor=2`, `Trivial=1`).
   - `type_Bug`, `type_Improvement`, `type_New Feature`, `type_Task`: One-Hot Encoding loại task.

---

## 3. Hướng dẫn cài đặt & chạy pipeline

Yêu cầu Python 3.10+.

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. (Tùy chọn) Tạo lại data/processed/processed_tasks_dataset.csv từ data/raw/github_tasks_dataset.xlsx
python src/dataprocess.py

# 3. Cào tập dữ liệu mới sau ngày 26/10/2026 từ Jira REST API
python src/crawl_new_tasks.py

# 4. Huấn luyện trên 100% tập mẫu cũ (600 task) và kiểm thử trên tập mới (1.026 task)
python src/train_models.py
```

Nếu muốn cào 600 task mới nhất tính đến thời điểm hiện tại:

```bash
python src/crawl_tasks.py
```

---

## 4. Kết quả huấn luyện & kiểm thử thực tế

Hai mô hình được huấn luyện trên **100% tập dữ liệu mẫu cũ** (600 task, tỷ lệ 60% đúng hạn / 40% trễ hạn) và kiểm thử trực tiếp trên **1.026 task mới** (`26/10/2026 – 04/12/2026`, tỷ lệ trễ thực tế 14.91%):

### So sánh hiệu năng tổng thể

| Mô hình | ROC-AUC | PR-AUC | Ngưỡng | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Logistic Regression** (`StandardScaler`) | **0.8690** | **0.4513** | `0.50` | 83.72% | 43.14% | 28.76% | 0.3451 | `[[815, 58], [109, 44]]` |
| **Logistic Regression** (`StandardScaler`) | **0.8690** | **0.4513** | `0.35` | 83.43% | 45.55% | 56.86% | 0.5058 | `[[769, 104], [66, 87]]` |
| **Random Forest** (`n_estimators=300, max_depth=8`) | 0.7749 | 0.3987 | `0.50` | 84.99% | 49.33% | 24.18% | 0.3246 | `[[835, 38], [116, 37]]` |
| **Random Forest** (`n_estimators=300, max_depth=8`) | 0.7749 | 0.3987 | **`0.35` (DSS)** | 80.99% | 41.73% | **69.28%** | **0.5209** | `[[725, 148], [47, 106]]` |

![ROC Comparison](reports/roc_comparison.png)

### Độ quan trọng đặc trưng (Random Forest MDI)

| Thứ hạng | Đặc trưng | Tỷ trọng (%) | Ý nghĩa quản trị |
| :---: | --- | :---: | --- |
| 1 | `assignee_workload` | **18.65%** | Tải trọng công việc cá nhân chi phối mạnh nhất đến tiến độ |
| 2 | `body_len` | **14.41%** | Độ chi tiết của mô tả yêu cầu phản ánh độ rõ ràng kỹ thuật |
| 3 | `title_len` | **10.86%** | Độ dài tiêu đề tóm tắt phạm vi công việc |
| 4 | `priority_level` | **9.45%** | Thứ bậc ưu tiên xử lý trên Jira |
| 5 | `created_hour` | **8.74%** | Khung giờ khởi tạo task |
| 6 | `title_word_count` | **7.89%** | Số từ trong tiêu đề |

![Feature Importance](reports/feature_importance.png)

---

## 5. Phân tích thực nghiệm & Khuyến nghị DSS

1. **Tại sao hạ ngưỡng xuống `0.35` trong DSS?**
   - Bỏ sót task trễ (**False Negative**) gây vỡ kế hoạch Sprint và trễ cam kết; trong khi cảnh báo nhầm (**False Positive**) chỉ tốn vài phút kiểm tra lại ở phiên Daily Standup.
   - Trên tập dữ liệu mới, hạ ngưỡng xuống `0.35` giúp **Random Forest** tăng Recall từ **24.18%** lên **69.28%** (bắt được 106/153 task trễ, trong đó các ca bắt được có thời gian xử lý trung bình `12.35` ngày).
2. **Hiện tượng lệch phân phối (Data Drift & Label Shift) khi kiểm thử ngoài thời gian:**
   - Tỷ lệ trễ thực tế giảm từ **40%** (tập mẫu cũ) xuống **14.91%** (tập mới).
   - Biến `assignee_workload` tính theo số task trên toàn file nên tăng thang đo khi cỡ tập kiểm thử lớn hơn (`max=47` ở tập cũ → `max=573` ở tập mới). Trong môi trường vận hành thực tế, nên tính `assignee_workload` theo **cửa sổ thời gian cố định** (ví dụ số task đang mở trong 7 hoặc 14 ngày gần nhất) và hiệu chỉnh lại ngưỡng xác suất định kỳ.
3. **Ma trận hành động hỗ trợ ra quyết định:**
   - **Cấp độ 1 (Khẩn cấp — Xác suất trễ cao + Task lớn):** Ghép đôi lập trình Senior hoặc san sẻ bớt công việc phụ ngay trong Daily Standup.
   - **Cấp độ 2 (Cân nhắc — Xác suất trễ cao + Task phụ):** Cắt giảm phạm vi hoặc chuyển sang Sprint kế tiếp để bảo vệ mục tiêu cốt lõi.
   - **Cấp độ 3 (An toàn — Xác suất trễ thấp):** Duy trì phân công hiện tại và theo dõi tự động định kỳ.
