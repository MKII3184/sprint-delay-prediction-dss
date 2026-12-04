"""Pipeline tiền xử lý và kỹ nghệ đặc trưng (Feature Engineering) cho dữ liệu mẫu cũ.

Mục đích:
- Đọc dữ liệu thô từ `data/raw/jira_spark_tasks_sample_600.xlsx` (600 task, tỷ lệ 60% đúng hạn / 40% trễ hạn).
- Trích xuất 3 nhóm đặc trưng số học:
  1. Đặc trưng thời gian (Temporal Features): `created_hour`, `created_dayofweek`, `is_created_weekend`.
  2. Đặc trưng văn bản từ tiêu đề (Text Features): `title_len`, `title_word_count` và 10 cờ từ khóa `kw_*`
     (dùng biên từ `\\b` để tránh khớp nhầm từ con như `add` trong `address` hay `doc` trong `docker`).
  3. Tần suất đảm nhận task (`assignee_workload`) & mã hóa biến phân loại (Ordinal + One-Hot).
- Loại bỏ các cột thô và các biến chứa thông tin tương lai (`resolved_at`, `duration_days`) để chống Data Leakage.
- Xuất ma trận số học thuần túy ra `data/processed/processed_tasks_dataset.csv` phục vụ EDA và đối chiếu.

Lưu ý học thuật:
- Trong `src/train_models.py`, phép tách 80% Train / 20% Test được thực hiện TRƯỚC khi tính từ điển
  `assignee_workload` (chỉ học từ 80% tập Train) để loại bỏ hoàn toàn rò rỉ dữ liệu giữa tập Train và Test.
"""

from pathlib import Path  # Lớp xử lý đường dẫn tệp đa nền tảng (Windows/Linux/macOS)

import pandas as pd  # Thư viện xử lý bảng dữ liệu (DataFrame)

# Xác định thư mục gốc của project (lùi 2 cấp từ `src/dataprocess.py`)
BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Đọc dữ liệu thô
# Đọc file Excel nguồn chứa 600 bản ghi thô và 12 cột ban đầu
raw_df = pd.read_excel(BASE_DIR / "data" / "raw" / "jira_spark_tasks_sample_600.xlsx")

# Tạo bản sao độc lập (deep copy) để không làm thay đổi bảng dữ liệu gốc `raw_df`
df = raw_df.copy()

# 2. Xử lý chuỗi thời gian (Temporal Features)
# Chuyển cột `created_at` từ kiểu chuỗi sang kiểu `datetime64` của pandas để trích xuất thuộc tính thời gian
df['created_at'] = pd.to_datetime(df['created_at'])
# Trích xuất giờ tạo task trong ngày (giá trị nguyên từ 0 đến 23)
df['created_hour'] = df['created_at'].dt.hour
# Trích xuất thứ trong tuần (0 = Thứ Hai, 1 = Thứ Ba, ..., 5 = Thứ Bảy, 6 = Chủ Nhật)
df['created_dayofweek'] = df['created_at'].dt.dayofweek
# Tạo cờ nhị phân đánh dấu task có được tạo vào cuối tuần không:
# - `.isin([5, 6])` trả về True nếu là Thứ Bảy (5) hoặc Chủ Nhật (6)
# - `.astype(int)` chuyển True/False thành 1/0
df['is_created_weekend'] = df['created_dayofweek'].isin([5, 6]).astype(int)

# 3. Kỹ nghệ đặc trưng văn bản từ title (Text Features)
# Chuẩn hóa cột `title`: thay giá trị thiếu (nếu có) bằng chuỗi rỗng và ép sang kiểu chuỗi `str`
titles = df['title'].fillna('').astype(str)
# Đếm tổng số ký tự của tiêu đề task (đo độ dài mô tả tóm tắt)
df['title_len'] = titles.str.len()
# Đếm tổng số từ trong tiêu đề: tách theo khoảng trắng `.split()` rồi lấy độ dài `len()`
df['title_word_count'] = titles.apply(lambda x: len(x.split()))

# Danh sách 10 từ khóa kỹ thuật thường xuất hiện trong tiêu đề issue của Apache Spark
keywords = ['fix', 'support', 'add', 'test', 'fail', 'error', 'cleanup', 'release', 'doc', 'sql']
lower_titles = titles.str.lower()  # Đưa toàn bộ tiêu đề về chữ thường một lần để tìm kiếm không phân biệt hoa/thường
for kw in keywords:
    # Tạo cột cờ nhị phân `kw_<từ_khóa>`:
    # - `rf"\b{kw}"` kiểm tra biên từ ở đầu (word boundary) để tránh khớp sai từ khác (VD: "add" trong "address", "doc" trong "docker")
    # - `regex=True`: bật khớp biểu thức chính quy
    # - `na=False`: an toàn trả về False nếu gặp chuỗi rỗng/NaN
    # - `.astype(int)`: ép True -> 1, False -> 0
    df[f'kw_{kw}'] = lower_titles.str.contains(rf"\b{kw}", regex=True, na=False).astype(int)

# 4. Trích xuất tần suất đảm nhận công việc (Assignee Workload)
# Thay thế giá trị thiếu (nếu có) bằng "Unassigned" rồi đếm số task mỗi nhân sự đảm nhận trong tập mẫu
assignees = df['assignee'].fillna('Unassigned')
workload_dict = assignees.value_counts().to_dict()
# Ánh xạ tên người được giao task (`assignee`) sang số task đảm nhận từ `workload_dict`
df['assignee_workload'] = assignees.map(workload_dict).fillna(1).astype(int)

# 5. Mã hóa mức độ ưu tiên (Ordinal Encoding)
# Ánh xạ thứ bậc khẩn cấp thành thang điểm có thứ tự từ cao (5) xuống thấp (1)
priority_rank = {
    'Blocker': 5,   # Lỗi nghiêm trọng nhất, chặn toàn bộ luồng/bản phát hành
    'Critical': 4,  # Lỗi khẩn cấp
    'Major': 3,     # Mức độ quan trọng phổ biến (mặc định)
    'Minor': 2,     # Lỗi/cải tiến nhỏ
    'Trivial': 1    # Thay đổi rất nhỏ (typo, format, doc nhẹ)
}
# Thực hiện mã hóa:
# - `.map(priority_rank)` đổi tên mức ưu tiên sang số 1..5
# - `.fillna(3)` gán mặc định mức 3 (Major) nếu gặp giá trị lạ/thiếu
# - `.astype(int)` chuyển sang kiểu số nguyên
df['priority_level'] = df['priority'].map(priority_rank).fillna(3).astype(int)

# 6. Mã hóa loại task (One-Hot Encoding)
# Tách cột phân loại `issue_type` (Bug, Improvement, New Feature, Task) thành các cột nhị phân 0/1:
# - columns=['issue_type']: chỉ định cột cần biến đổi
# - prefix='type': tiền tố đặt tên cột mới (tạo ra `type_Bug`, `type_Improvement`, `type_New Feature`, `type_Task`)
# - dtype=int: lưu giá trị dạng 0/1 nguyên thay vì True/False
df = pd.get_dummies(df, columns=['issue_type'], prefix='type', dtype=int)

# 7. Loại bỏ các cột thô và các cột gây rò rỉ dữ liệu (Data Leakage)
# - `task_key`, `title`, `priority`, `assignee`, `created_at`: dữ liệu dạng chữ/mốc thô đã được mã hóa xong
# - `resolved_at`, `duration_days`: thông tin CHỈ BIẾT ĐƯỢC SAU KHI TASK KẾT THÚC -> bắt buộc bỏ để tránh rò rỉ tương lai
leakage_and_raw_cols = ['task_key', 'title', 'priority', 'assignee', 'created_at', 'resolved_at', 'duration_days']
processed_df = df.drop(columns=leakage_and_raw_cols)

# 8. Lưu kết quả làm việc
output_file = BASE_DIR / "data" / "processed" / "processed_tasks_dataset.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục `data/processed/` nếu chưa có
# Ghi file CSV kết quả với `index=False` (bỏ cột số thứ tự) và `encoding="utf-8-sig"` (tương thích Excel)
processed_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"Xử lý thành công! Tập dữ liệu làm việc có {processed_df.shape[0]} dòng và {processed_df.shape[1]} đặc trưng số học.")
print("\nDanh sách các cột đặc trưng hoàn chỉnh:")
print(processed_df.columns.tolist())
