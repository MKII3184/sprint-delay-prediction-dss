from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Đọc dữ liệu thô
raw_df = pd.read_excel(BASE_DIR / "data" / "raw" / "github_tasks_dataset.xlsx")

df = raw_df.copy()

# 2. Xử lý chuỗi thời gian (Temporal Features)
df['created_at'] = pd.to_datetime(df['created_at'])
df['created_hour'] = df['created_at'].dt.hour
df['created_dayofweek'] = df['created_at'].dt.dayofweek
df['is_created_weekend'] = df['created_dayofweek'].isin([5, 6]).astype(int)

# 3. Kỹ nghệ đặc trưng văn bản từ title (Text Features)
df['title_len'] = df['title'].str.len()
df['title_word_count'] = df['title'].apply(lambda x: len(str(x).split()))

keywords = ['fix', 'support', 'add', 'test', 'fail', 'error', 'cleanup', 'release', 'doc', 'sql']
for kw in keywords:
    df[f'kw_{kw}'] = df['title'].str.lower().str.contains(kw).astype(int)

# 4. Trích xuất tải trọng nhân sự (Assignee Workload)
workload_dict = df['assignee'].value_counts().to_dict()
df['assignee_workload'] = df['assignee'].map(workload_dict)

# 5. Mã hóa mức độ ưu tiên (Ordinal Encoding)
priority_rank = {
    'Blocker': 5,
    'Critical': 4,
    'Major': 3,
    'Minor': 2,
    'Trivial': 1
}
df['priority_level'] = df['priority'].map(priority_rank).fillna(3).astype(int)

# 6. Mã hóa loại task (One-Hot Encoding)
df = pd.get_dummies(df, columns=['issue_type'], prefix='type', dtype=int)

# 7. Loại bỏ các cột thô và các cột gây rò rỉ dữ liệu (Data Leakage)
leakage_and_raw_cols = ['task_key', 'title', 'priority', 'assignee', 'created_at', 'resolved_at', 'duration_days']
processed_df = df.drop(columns=leakage_and_raw_cols)

# 8. Lưu kết quả làm việc
output_file = BASE_DIR / "data" / "processed" / "processed_tasks_dataset.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)
processed_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"Xử lý thành công! Tập dữ liệu làm việc có {processed_df.shape[0]} dòng và {processed_df.shape[1]} đặc trưng số học.")
print("\nDanh sách các cột đặc trưng hoàn chỉnh:")
print(processed_df.columns.tolist())