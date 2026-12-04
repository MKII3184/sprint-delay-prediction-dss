"""Script thu thập 600 task gần nhất từ Apache Spark Jira REST API.

Mục đích:
- Gửi truy vấn JQL tới Jira REST API v2 của dự án Apache Spark (`SPARK`).
- Làm sạch tiêu đề/mô tả, tính thời gian xử lý thực tế (`duration_days`) và gán nhãn
  trễ hạn (`is_delayed = 1` nếu `duration_days > 5.0` ngày).
- Lưu kết quả thô ra tệp `data/raw/jira_tasks_dataset_refined.csv`.
"""

import time  # Thư viện chuẩn dùng để tạm nghỉ (sleep) giữa các lần gọi API, tránh bị giới hạn tần suất (rate-limit)
from datetime import datetime  # Lớp xử lý ngày giờ dùng để chuyển chuỗi ISO từ Jira thành đối tượng thời gian
from pathlib import Path  # Lớp xử lý đường dẫn tệp/thư mục tương thích đa hệ điều hành (Windows/Linux/macOS)

import pandas as pd  # Thư viện xử lý bảng dữ liệu (DataFrame) và xuất ra CSV
import requests  # Thư viện gửi yêu cầu HTTP GET tới Jira REST API

# Xác định thư mục gốc của project:
# - `__file__` là đường dẫn file hiện tại (`.../src/crawl_tasks.py`)
# - `.resolve()` chuẩn hóa thành đường dẫn tuyệt đối
# - `.parent` lần 1 ra thư mục `src/`, `.parent` lần 2 ra thư mục gốc project
BASE_DIR = Path(__file__).resolve().parent.parent

# --- CẤU HÌNH HỆ THỐNG ---
JIRA_URL = "https://issues.apache.org/jira/rest/api/2/search"  # Endpoint tìm kiếm issue của Jira REST API v2
PROJECT_KEY = "SPARK"            # Mã dự án Apache Spark trên hệ thống Jira của Apache
TOTAL_TASKS_TO_FETCH = 600       # Tổng số task tối đa cần lấy (600 bản ghi)
PAGE_SIZE = 50                   # Số task lấy trong mỗi lần gọi API (phân trang mỗi lượt 50 bản ghi)
DELAY_THRESHOLD_DAYS = 5.0       # Ngưỡng trễ hạn: > 5.0 ngày (tương đương 1 tuần làm việc) thì gán nhãn 1

# --- TINH CHỈNH JQL (Jira Query Language) ---
# 1. Loại bỏ Sub-task (loại bỏ task con thường thiếu mô tả và tránh dồn việc cho 1 người)
# 2. Chỉ lấy các loại việc chính: Bug, Improvement, New Feature, Task
# 3. resolution = Fixed: Đảm bảo chỉ lấy các task đã thực sự được xử lý xong về mặt kỹ thuật
# 4. ORDER BY created DESC: Sắp xếp theo thời gian tạo mới nhất trước để lấy dữ liệu gần đây nhất
jql_query = (
    f"project = {PROJECT_KEY} "
    f"AND status in (Resolved, Closed) "
    f"AND resolution = Fixed "
    f"AND issuetype in ('Bug', 'Improvement', 'New Feature', 'Task') "
    f"ORDER BY created DESC"
)

# HTTP headers gửi kèm mỗi request:
# - "Accept": yêu cầu server trả về định dạng JSON
# - "User-Agent": giả lập trình duyệt phổ biến để tránh bị firewall/server chặn request mặc định của Python
headers = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
}

records = []   # Danh sách chứa từng bản ghi (dict) đã làm sạch để tạo DataFrame cuối cùng
start_at = 0   # Chỉ số phân trang bắt đầu (offset), tăng thêm PAGE_SIZE sau mỗi vòng lặp

print(f"Bắt đầu thu thập dữ liệu từ {PROJECT_KEY} (Không lấy Sub-task)...")

# Lặp phân trang cho đến khi chạm mốc TOTAL_TASKS_TO_FETCH (600) hoặc hết dữ liệu từ API
while start_at < TOTAL_TASKS_TO_FETCH:
    # Tham số query string truyền trên URL cho Jira API `/search`:
    # - "jql": câu truy vấn JQL lọc dữ liệu
    # - "startAt": vị trí bản ghi bắt đầu của trang hiện tại
    # - "maxResults": số lượng bản ghi tối đa trong trang hiện tại (50)
    # - "fields": chỉ định rõ các trường cần lấy để giảm dung lượng payload trả về nhanh hơn
    params = {
        "jql": jql_query,
        "startAt": start_at,
        "maxResults": PAGE_SIZE,
        "fields": "summary,description,issuetype,priority,assignee,comment,created,resolutiondate,components"
    }

    try:
        # Gửi HTTP GET request tới Jira API:
        # - JIRA_URL: địa chỉ endpoint
        # - headers: tiêu đề HTTP đã cấu hình
        # - params: tham số tìm kiếm (tự động URL-encode bởi requests)
        # - timeout=20: hủy request nếu quá 20 giây không có phản hồi để tránh treo script
        response = requests.get(JIRA_URL, headers=headers, params=params, timeout=20)

        # Kiểm tra mã trạng thái HTTP; chỉ tiếp tục nếu thành công (200 OK)
        if response.status_code != 200:
            print(f"Lỗi API: HTTP {response.status_code}")
            break

        data = response.json()           # Giải mã nội dung JSON trả về thành dict Python
        issues = data.get("issues", [])  # Lấy danh sách các issue trong trang hiện tại (mặc định [] nếu thiếu)
        if not issues:
            break  # Dừng vòng lặp nếu server không còn trả về issue nào

        # Duyệt qua từng issue trong danh sách nhận được
        for item in issues:
            fields = item.get("fields", {})  # Lấy object `fields` chứa toàn bộ thuộc tính của issue

            # 1. Làm sạch văn bản tránh vỡ cấu trúc file CSV/Excel
            raw_title = fields.get("summary") or ""  # Lấy tiêu đề task; nếu None thì đổi thành chuỗi rỗng
            # Thay ký tự xuống dòng (\n, \r) bằng khoảng trắng, đổi dấu ngoặc kép thành ngoặc đơn và cắt khoảng trắng thừa
            clean_title = raw_title.replace("\n", " ").replace("\r", " ").replace('"', "'").strip()

            raw_desc = fields.get("description") or ""  # Lấy phần mô tả kỹ thuật; nếu None thì thành chuỗi rỗng
            clean_desc = raw_desc.replace("\n", " ").replace("\r", " ").strip()  # Loại bỏ ký tự xuống dòng
            body_len = len(clean_desc)  # Đo độ dài ký tự phần mô tả (đặc trưng phản ánh mức độ chi tiết yêu cầu)

            # 2. Xử lý thời gian và lọc dữ liệu lỗi
            created_str = fields.get("created")          # Chuỗi thời gian tạo task (VD: "2026-12-03T12:55:10.000+0000")
            resolved_str = fields.get("resolutiondate")  # Chuỗi thời gian giải quyết xong task
            if not created_str or not resolved_str:
                continue  # Bỏ qua bản ghi nếu thiếu 1 trong 2 mốc thời gian

            # Cắt 19 ký tự đầu ("YYYY-MM-DDTHH:MM:SS") rồi parse thành đối tượng datetime
            created_dt = datetime.strptime(created_str[:19], "%Y-%m-%dT%H:%M:%S")
            resolved_dt = datetime.strptime(resolved_str[:19], "%Y-%m-%dT%H:%M:%S")

            # Tính tổng thời gian xử lý theo đơn vị ngày: chia tổng số giây chênh lệch cho 86400 (24*60*60), làm tròn 2 chữ số
            duration_days = round((resolved_dt - created_dt).total_seconds() / 86400, 2)
            if duration_days < 0:
                continue  # Bỏ qua bản ghi lỗi logic thời gian (ngày đóng sớm hơn ngày tạo)

            # 3. Trích xuất thuộc tính quản trị
            # Lấy tên loại issue (Bug/Improvement/New Feature/Task), mặc định "Other" nếu field bị None
            issue_type = fields.get("issuetype", {}).get("name", "Other") if fields.get("issuetype") else "Other"
            # Lấy mức độ ưu tiên (Blocker/Critical/Major/Minor/Trivial), mặc định "Major" nếu không có
            priority = fields.get("priority", {}).get("name", "Major") if fields.get("priority") else "Major"

            # Lấy thông tin người được giao việc (assignee); nếu chưa gán ai thì đặt "Unassigned"
            assignee_obj = fields.get("assignee")
            assignee_name = assignee_obj.get("displayName", "Unassigned") if assignee_obj else "Unassigned"

            # Lấy tổng số lượt bình luận từ trường `comment.total`, mặc định 0 nếu không có
            num_comments = fields.get("comment", {}).get("total", 0) if fields.get("comment") else 0
            # Lấy danh sách module/component bị ảnh hưởng và đếm số lượng
            components = fields.get("components", [])
            num_components = len(components)

            # 4. Gán nhãn trễ hạn theo ngưỡng chuẩn quản trị
            # Nhãn nhị phân: 1 nếu thời gian xử lý vượt ngưỡng DELAY_THRESHOLD_DAYS (5.0 ngày), ngược lại 0
            is_delayed = 1 if duration_days > DELAY_THRESHOLD_DAYS else 0

            # Đưa bản ghi hoàn chỉnh của task vào danh sách `records`
            records.append({
                "task_key": item.get("key"),                          # Mã định danh duy nhất trên Jira (VD: SPARK-62635)
                "title": clean_title,                                 # Tiêu đề đã làm sạch
                "issue_type": issue_type,                             # Loại task
                "priority": priority,                                 # Độ ưu tiên
                "assignee": assignee_name,                            # Tên người phụ trách
                "num_comments": num_comments,                         # Tổng số comment
                "body_len": body_len,                                 # Độ dài phần mô tả
                "num_components": num_components,                     # Số lượng component liên quan
                "created_at": created_dt.strftime("%Y-%m-%d %H:%M:%S"),   # Chuỗi ngày tạo chuẩn hóa
                "resolved_at": resolved_dt.strftime("%Y-%m-%d %H:%M:%S"), # Chuỗi ngày hoàn thành chuẩn hóa
                "duration_days": duration_days,                       # Số ngày xử lý thực tế
                "is_delayed": is_delayed                              # Nhãn mục tiêu (0 = đúng hạn, 1 = trễ hạn)
            })

        print(f"Đã lấy thành công {len(records)}/{TOTAL_TASKS_TO_FETCH} tasks...")
        start_at += PAGE_SIZE  # Dịch chuyển offset sang trang kế tiếp
        time.sleep(0.3)        # Nghỉ 0.3 giây giữa các request để tôn trọng tài nguyên API

    except Exception as e:
        # Bắt lỗi mạng, timeout hoặc lỗi parse JSON để dừng an toàn mà vẫn lưu phần dữ liệu đã lấy được
        print(f"Lỗi: {e}")
        break

# Xuất ra file CSV hoàn chỉnh
df = pd.DataFrame(records)  # Chuyển danh sách dict thành bảng DataFrame của pandas
output_file = BASE_DIR / "data" / "raw" / "jira_tasks_dataset_refined.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)  # Tự động tạo thư mục `data/raw` nếu chưa tồn tại

# Lưu CSV:
# - index=False: không ghi thêm cột số thứ tự dòng mặc định của pandas
# - encoding="utf-8-sig": thêm BOM UTF-8 để mở trực tiếp bằng Excel không bị lỗi font tiếng Việt
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\n Đã lưu file: {output_file}")
print("--- PHÂN BỐ NHÃN IS_DELAYED ---")
# value_counts(normalize=True) tính tỷ lệ phần trăm từng nhãn (0 và 1), round(3) làm tròn 3 chữ số thập phân
print(df["is_delayed"].value_counts(normalize=True).round(3))
print("\n--- THỐNG KÊ THỜI GIAN THỰC HIỆN (NGÀY) ---")
# describe() in ra các chỉ số thống kê mô tả (count, mean, std, min, 25%, 50%, 75%, max)
print(df["duration_days"].describe().round(2))
