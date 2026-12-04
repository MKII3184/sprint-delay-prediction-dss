import requests
import pandas as pd
from datetime import datetime
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent.parent

# --- CẤU HÌNH HỆ THỐNG ---
JIRA_URL = "https://issues.apache.org/jira/rest/api/2/search"
PROJECT_KEY = "SPARK"            # Dự án Apache Spark
TOTAL_TASKS_TO_FETCH = 600       # Lấy 600 task thực tế
PAGE_SIZE = 50                   # Tối đa 50 task/request
DELAY_THRESHOLD_DAYS = 5.0       # Ngưỡng trễ hạn: > 5 ngày làm việc (1 tuần)

# --- TINH CHỈNH JQL ---
# 1. Loại bỏ Sub-task (loại bỏ task không có mô tả và tránh dồn việc cho 1 người)
# 2. Chỉ lấy các loại việc chính: Bug, Improvement, New Feature, Task
# 3. resolution = Fixed: Đảm bảo công việc kỹ thuật đã hoàn thành thực sự
jql_query = (
    f"project = {PROJECT_KEY} "
    f"AND status in (Resolved, Closed) "
    f"AND resolution = Fixed "
    f"AND issuetype in ('Bug', 'Improvement', 'New Feature', 'Task') "
    f"ORDER BY created DESC"
)

headers = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
}

records = []
start_at = 0

print(f"Bắt đầu thu thập dữ liệu từ {PROJECT_KEY} (Không lấy Sub-task)...")

while start_at < TOTAL_TASKS_TO_FETCH:
    params = {
        "jql": jql_query,
        "startAt": start_at,
        "maxResults": PAGE_SIZE,
        "fields": "summary,description,issuetype,priority,assignee,comment,created,resolutiondate,components"
    }

    try:
        response = requests.get(JIRA_URL, headers=headers, params=params, timeout=20)
        if response.status_code != 200:
            print(f"Lỗi API: HTTP {response.status_code}")
            break

        data = response.json()
        issues = data.get("issues", [])
        if not issues:
            break

        for item in issues:
            fields = item.get("fields", {})
            
            # 1. Làm sạch văn bản tránh vỡ cấu trúc file CSV/Excel
            raw_title = fields.get("summary") or ""
            clean_title = raw_title.replace("\n", " ").replace("\r", " ").replace('"', "'").strip()
            
            raw_desc = fields.get("description") or ""
            clean_desc = raw_desc.replace("\n", " ").replace("\r", " ").strip()
            body_len = len(clean_desc)

            # 2. Xử lý thời gian và lọc dữ liệu lỗi
            created_str = fields.get("created")
            resolved_str = fields.get("resolutiondate")
            if not created_str or not resolved_str:
                continue

            created_dt = datetime.strptime(created_str[:19], "%Y-%m-%dT%H:%M:%S")
            resolved_dt = datetime.strptime(resolved_str[:19], "%Y-%m-%dT%H:%M:%S")
            
            duration_days = round((resolved_dt - created_dt).total_seconds() / 86400, 2)
            if duration_days < 0:
                continue

            # 3. Trích xuất thuộc tính quản trị
            issue_type = fields.get("issuetype", {}).get("name", "Other") if fields.get("issuetype") else "Other"
            priority = fields.get("priority", {}).get("name", "Major") if fields.get("priority") else "Major"
            
            assignee_obj = fields.get("assignee")
            assignee_name = assignee_obj.get("displayName", "Unassigned") if assignee_obj else "Unassigned"

            num_comments = fields.get("comment", {}).get("total", 0) if fields.get("comment") else 0
            components = fields.get("components", [])
            num_components = len(components)

            # 4. Gán nhãn trễ hạn theo ngưỡng chuẩn quản trị
            is_delayed = 1 if duration_days > DELAY_THRESHOLD_DAYS else 0

            records.append({
                "task_key": item.get("key"),
                "title": clean_title,
                "issue_type": issue_type,
                "priority": priority,
                "assignee": assignee_name,
                "num_comments": num_comments,
                "body_len": body_len,
                "num_components": num_components,
                "created_at": created_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "resolved_at": resolved_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_days": duration_days,
                "is_delayed": is_delayed
            })

        print(f"Đã lấy thành công {len(records)}/{TOTAL_TASKS_TO_FETCH} tasks...")
        start_at += PAGE_SIZE
        time.sleep(0.3)

    except Exception as e:
        print(f"Lỗi: {e}")
        break

# Xuất ra file CSV hoàn chỉnh
df = pd.DataFrame(records)
output_file = BASE_DIR / "data" / "raw" / "jira_tasks_dataset_refined.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\n Đã lưu file: {output_file}")
print("--- PHÂN BỐ NHÃN IS_DELAYED ---")
print(df["is_delayed"].value_counts(normalize=True).round(3))
print("\n--- THỐNG KÊ THỜI GIAN THỰC HIỆN (NGÀY) ---")
print(df["duration_days"].describe().round(2))