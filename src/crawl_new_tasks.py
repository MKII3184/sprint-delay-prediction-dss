"""Thu thập các task Apache Spark mới sau ngày 26/10/2026 từ Jira REST API để làm tập kiểm thử thực tế.

Mục đích:
- Đọc tập dữ liệu mẫu cũ (`data/raw/jira_spark_tasks_sample_600.xlsx`) để lấy tập mã `task_key` cũ
  và mốc thời gian `created_at` lớn nhất (2026-10-26 22:55:15).
- Cào toàn bộ task hoàn thành (`Resolved`/`Closed`, `resolution = Fixed`) được tạo sau mốc đó.
- Lọc trùng và xuất ra `data/raw/jira_tasks_after_oct26.csv` phục vụ đánh giá mô hình ngoài thời gian (out-of-time test).
"""

from __future__ import annotations  # Cho phép dùng cú pháp type annotation hiện đại (VD: list[dict]) nhất quán trên các bản Python

import time  # Dùng để tạm nghỉ giữa các lần gọi phân trang API
from datetime import datetime  # Chuyển đổi và so sánh mốc thời gian tạo/đóng task
from pathlib import Path  # Xử lý đường dẫn tệp đa nền tảng

import pandas as pd  # Xử lý bảng dữ liệu và đọc/ghi file Excel, CSV
import requests  # Gửi HTTP GET request tới Jira REST API

# Thư mục gốc dự án (lùi 2 cấp từ `src/crawl_new_tasks.py`)
BASE_DIR = Path(__file__).resolve().parent.parent
OLD_DATASET_PATH = BASE_DIR / "data" / "raw" / "jira_spark_tasks_sample_600.xlsx"      # Đường dẫn tập mẫu cũ (600 task)
OUTPUT_PATH = BASE_DIR / "data" / "raw" / "jira_tasks_after_oct26.csv"          # Đường dẫn file đầu ra chứa task mới

JIRA_URL = "https://issues.apache.org/jira/rest/api/2/search"  # Endpoint tìm kiếm Jira REST API v2
PROJECT_KEY = "SPARK"            # Dự án Apache Spark
PAGE_SIZE = 50                   # Số issue tối đa lấy mỗi trang (request)
DELAY_THRESHOLD_DAYS = 5.0       # Ngưỡng gán nhãn trễ hạn: > 5.0 ngày làm việc
CUTOFF_DATE_JQL = "2026-10-26"   # Mốc ngày đưa vào JQL để thu hẹp kết quả tìm kiếm từ phía server


def crawl_tasks_after_cutoff() -> pd.DataFrame:
    """Cào toàn bộ task đã hoàn thành (Resolved/Closed, Fixed) được tạo sau mốc tập mẫu cũ.

    Quy trình xử lý:
    1. Nếu tồn tại tập mẫu cũ (`OLD_DATASET_PATH`), đọc danh sách `task_key` và lấy `max(created_at)` làm mốc cắt.
    2. Truy vấn JQL phân trang toàn bộ issue thỏa điều kiện từ `CUTOFF_DATE_JQL` trở đi.
    3. Loại bỏ các task trùng mã với tập cũ hoặc có `created_at <= cutoff_dt`.
    4. Làm sạch text, tính `duration_days`, gán nhãn `is_delayed`, loại trùng và lưu ra CSV.

    Returns:
        pd.DataFrame: Bảng chứa toàn bộ task mới đã làm sạch, sẵn sàng đưa vào tiền xử lý.
    """
    old_keys: set[str] = set()  # Tập hợp mã task cũ (dùng `set` để tra cứu O(1) khi kiểm tra trùng lặp)
    # Mốc thời gian cắt mặc định (khớp max `created_at` của tập mẫu cũ phòng trường hợp không tìm thấy file Excel)
    cutoff_dt = datetime(2026, 10, 26, 22, 55, 15)

    # Nếu file dữ liệu mẫu cũ tồn tại, đọc trực tiếp từ file để lấy danh sách key và mốc thời gian chính xác
    if OLD_DATASET_PATH.exists():
        old_df = pd.read_excel(OLD_DATASET_PATH)  # Đọc file Excel tập dữ liệu mẫu cũ
        old_keys = set(old_df["task_key"].astype(str))  # Ép kiểu chuỗi để so khớp chính xác với key từ API
        # Chuyển cột `created_at` sang Timestamp, lấy giá trị lớn nhất rồi đổi về `datetime` chuẩn của Python
        cutoff_dt = pd.to_datetime(old_df["created_at"]).max().to_pydatetime()

    # Xây dựng câu truy vấn JQL:
    # - project = SPARK: chỉ lấy dự án Spark
    # - status in (Resolved, Closed) AND resolution = Fixed: chỉ lấy task đã hoàn tất và đã sửa/triển khai xong
    # - issuetype in (...): loại bỏ Sub-task
    # - created >= '2026-10-26': lọc sơ bộ từ server, sau đó lọc chính xác đến từng giây bằng `cutoff_dt`
    # - ORDER BY created DESC: sắp xếp mới nhất lên đầu
    jql_query = (
        f"project = {PROJECT_KEY} "
        f"AND status in (Resolved, Closed) "
        f"AND resolution = Fixed "
        f"AND issuetype in ('Bug', 'Improvement', 'New Feature', 'Task') "
        f"AND created >= '{CUTOFF_DATE_JQL}' "
        f"ORDER BY created DESC"
    )

    # Header HTTP thông báo chấp nhận JSON và giả lập User-Agent trình duyệt
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    }

    records: list[dict[str, object]] = []  # Danh sách tích lũy các bản ghi task mới hợp lệ
    start_at = 0       # Offset phân trang hiện tại
    total = None       # Tổng số issue khớp JQL do Jira trả về ở lần gọi đầu tiên

    print(f"Bắt đầu cào dữ liệu mới từ Jira API sau mốc {cutoff_dt}...")

    # Lặp phân trang cho đến khi duyệt hết toàn bộ `total` bản ghi
    while total is None or start_at < total:
        # Tham số gửi kèm GET request:
        # - jql: câu truy vấn lọc dữ liệu
        # - startAt: chỉ số bắt đầu của trang
        # - maxResults: số lượng kết quả tối đa mỗi trang (50)
        # - fields: danh sách các trường cần trích xuất từ Jira
        params = {
            "jql": jql_query,
            "startAt": start_at,
            "maxResults": PAGE_SIZE,
            "fields": "summary,description,issuetype,priority,assignee,comment,created,resolutiondate,components",
        }

        # Gửi HTTP GET request với timeout=25 giây để tránh treo vô hạn khi mạng chậm
        response = requests.get(JIRA_URL, headers=headers, params=params, timeout=25)
        if response.status_code != 200:
            # Nếu server trả mã lỗi (VD: 403, 429, 500), ném ngoại lệ kèm 200 ký tự đầu của thông báo lỗi
            raise RuntimeError(f"Lỗi Jira API HTTP {response.status_code}: {response.text[:200]}")

        data = response.json()  # Chuyển chuỗi JSON phản hồi sang dict Python

        # Ở lần gọi trang đầu tiên (`total is None`), đọc tổng số bản ghi khớp JQL
        if total is None:
            total = int(data.get("total", 0))
            print(f"Tổng số issue khớp JQL trên API: {total}")

        issues = data.get("issues", [])  # Lấy mảng các issue trong trang hiện tại
        if not issues:
            break  # Thoát vòng lặp nếu không còn dữ liệu trả về

        # Duyệt qua từng issue trong trang
        for item in issues:
            task_key = str(item.get("key", ""))  # Lấy mã task (VD: SPARK-62667)
            if task_key in old_keys:
                continue  # Bỏ qua nếu task đã nằm trong tập huấn luyện cũ (tránh rò rỉ tập test)

            fields = item.get("fields", {})  # Lấy dictionary chứa chi tiết các trường của issue
            created_str = fields.get("created")          # Thời điểm tạo issue
            resolved_str = fields.get("resolutiondate")  # Thời điểm đóng/giải quyết issue
            if not created_str or not resolved_str:
                continue  # Bỏ qua bản ghi thiếu mốc thời gian

            # Parse 19 ký tự đầu ("YYYY-MM-DDTHH:MM:SS") thành đối tượng datetime
            created_dt = datetime.strptime(created_str[:19], "%Y-%m-%dT%H:%M:%S")
            resolved_dt = datetime.strptime(resolved_str[:19], "%Y-%m-%dT%H:%M:%S")
            if created_dt <= cutoff_dt:
                continue  # Chỉ giữ những task được tạo NGHIÊM NGẶT SAU mốc thời gian lớn nhất của tập cũ

            # Tính số ngày thực hiện = (thời gian đóng - thời gian tạo) quy đổi ra ngày, làm tròn 2 chữ số
            duration_days = round((resolved_dt - created_dt).total_seconds() / 86400, 2)
            if duration_days < 0:
                continue  # Bỏ qua bản ghi lỗi dữ liệu âm ngày

            # Làm sạch tiêu đề (`summary`): bỏ xuống dòng, đổi dấu " thành ' để an toàn khi ghi CSV
            raw_title = fields.get("summary") or ""
            clean_title = raw_title.replace("\n", " ").replace("\r", " ").replace('"', "'").strip()

            # Làm sạch mô tả (`description`): bỏ xuống dòng và cắt khoảng trắng thừa hai đầu
            raw_desc = fields.get("description") or ""
            clean_desc = raw_desc.replace("\n", " ").replace("\r", " ").strip()

            # Trích xuất các thuộc tính phân loại và quản trị, có giá trị mặc định khi bị null
            issue_type = fields.get("issuetype", {}).get("name", "Other") if fields.get("issuetype") else "Other"
            priority = fields.get("priority", {}).get("name", "Major") if fields.get("priority") else "Major"
            assignee_obj = fields.get("assignee")
            assignee_name = assignee_obj.get("displayName", "Unassigned") if assignee_obj else "Unassigned"
            num_comments = fields.get("comment", {}).get("total", 0) if fields.get("comment") else 0
            # `(fields.get("components", []) or [])` đảm bảo kể cả khi `components` là `None` vẫn không lỗi `len()`
            num_components = len(fields.get("components", []) or [])

            # Lưu bản ghi task mới vào danh sách
            records.append({
                "task_key": task_key,
                "title": clean_title,
                "issue_type": issue_type,
                "priority": priority,
                "assignee": assignee_name,
                "num_comments": num_comments,
                "body_len": len(clean_desc),
                "num_components": num_components,
                "created_at": created_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "resolved_at": resolved_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_days": duration_days,
                "is_delayed": 1 if duration_days > DELAY_THRESHOLD_DAYS else 0,
            })

        start_at += PAGE_SIZE  # Sang trang tiếp theo
        print(f"Đã xử lý {min(start_at, total)}/{total} issues (giữ lại {len(records)} task mới)...")
        time.sleep(0.2)  # Tạm dừng 0.2 giây giảm tải cho Jira server

    # Tạo DataFrame, khử trùng theo cột `task_key` (phòng trường hợp dữ liệu dịch chuyển khi đang phân trang) và đặt lại chỉ số dòng
    df = pd.DataFrame(records).drop_duplicates(subset=["task_key"]).reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)  # Đảm bảo thư mục `data/raw/` đã tồn tại
    # Xuất CSV với `index=False` (không lưu cột index) và `encoding="utf-8-sig"` (hỗ trợ mở tốt bằng Excel)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nĐã lưu {len(df)} task mới vào: {OUTPUT_PATH}")
    if not df.empty:
        print("Khoảng created_at:", df["created_at"].min(), "->", df["created_at"].max())
        print("Phân bố nhãn is_delayed:", df["is_delayed"].value_counts().to_dict())
        print("Tỷ lệ nhãn is_delayed:", df["is_delayed"].value_counts(normalize=True).round(3).to_dict())
    return df


if __name__ == "__main__":
    # Chỉ chạy hàm thu thập khi thực thi trực tiếp file này (không tự chạy khi được import từ `train_models.py`)
    crawl_tasks_after_cutoff()
