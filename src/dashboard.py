"""Ứng dụng Web Dashboard tương tác cho Hệ thống Hỗ trợ Ra quyết định (DSS) dự báo trễ hạn Sprint.

Tính năng chính:
1. Tổng quan KPI & Điều chỉnh ngưỡng rủi ro trực tiếp (Risk Threshold Slider 0.15 -> 0.75):
   tính lại tức thời Accuracy, Precision, Recall, F1, Confusion Matrix và Ma trận hành động 3 cấp độ.
2. Danh sách & Bộ lọc task kiểm thử thực tế (1.026 task mới sau 26/10/2026):
   tìm kiếm theo mã/tiêu đề, lọc theo loại việc, độ ưu tiên, người phụ trách, cấp độ cảnh báo.
3. Bộ mô phỏng "What-If" điều phối nguồn lực (Live ML Inference):
   chọn 1 task bất kỳ hoặc nhập thông số mới, điều chỉnh tải trọng nhân sự (`assignee_workload`),
   độ chi tiết mô tả (`body_len`), độ ưu tiên... và gọi trực tiếp mô hình Random Forest & Logistic Regression
   (`.joblib`) để xem xác suất trễ hạn thay đổi theo thời gian thực.
4. Tab Phân tích Mô tả (EDA), Ngoại lai (`1.5*IQR`) và Đối chứng 6 thuật toán (`5-Fold CV`).

Chạy server:
    python src/dashboard.py
Mở trình duyệt tại:
    http://127.0.0.1:8501
"""

from __future__ import annotations  # Hỗ trợ cú pháp type annotation hiện đại

import json  # Đọc file báo cáo evaluation_metrics.json
from datetime import datetime  # Lấy giờ/thứ mặc định khi người dùng nhập mới ở What-If Simulator
from pathlib import Path  # Xử lý đường dẫn tệp đa nền tảng

import joblib  # Nạp mô hình Random Forest và Logistic Regression đã huấn luyện
import pandas as pd  # Đọc và ghép nối dữ liệu CSV/Excel
from flask import Flask, jsonify, render_template, request  # Framework web nhẹ chạy giao diện & REST API

# Hỗ trợ chạy cả `python src/dashboard.py` và `python -m src.dashboard`
try:
    from src.train_models import KEYWORDS, PRIORITY_RANK, main as train_all_models
except ImportError:
    from train_models import KEYWORDS, PRIORITY_RANK, main as train_all_models

# --- CẤU HÌNH ĐƯỜNG DẪN GỐC & TỆP DỮ LIỆU ---
BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROC_DIR = BASE_DIR / "data" / "processed"

LR_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
TRAIN_PROC_PATH = DATA_PROC_DIR / "processed_tasks_dataset.csv"
NEW_RAW_PATH = DATA_RAW_DIR / "jira_tasks_after_oct26.csv"
NEW_PRED_PATH = REPORTS_DIR / "new_data_predictions.csv"
METRICS_JSON_PATH = REPORTS_DIR / "evaluation_metrics.json"
BENCHMARK_CSV_PATH = REPORTS_DIR / "model_benchmark_cv.csv"
FEAT_IMP_CSV_PATH = REPORTS_DIR / "feature_importance.csv"
EDA_SUMMARY_CSV_PATH = REPORTS_DIR / "eda_summary.csv"
EDA_OUTLIERS_CSV_PATH = REPORTS_DIR / "eda_outliers.csv"

# Khởi tạo ứng dụng Flask, chỉ định thư mục chứa file HTML template
app = Flask(__name__, template_folder=str(TEMPLATE_DIR))


def ensure_artifacts_ready() -> None:
    """Đảm bảo mô hình `.joblib` và báo cáo dự đoán đã được tạo trước khi khởi động Dashboard."""
    if not (LR_MODEL_PATH.exists() and RF_MODEL_PATH.exists() and NEW_PRED_PATH.exists()):
        print("Chưa có đầy đủ mô hình/dự đoán, đang chạy huấn luyện tự động...")
        train_all_models()


def load_dashboard_state() -> dict[str, object]:
    """Nạp toàn bộ mô hình, bảng dữ liệu và kết quả đánh giá vào bộ nhớ phục vụ truy vấn nhanh."""
    ensure_artifacts_ready()

    lr_model = joblib.load(LR_MODEL_PATH)  # Pipeline(StandardScaler + LogisticRegression)
    rf_model = joblib.load(RF_MODEL_PATH)  # RandomForestClassifier(n_estimators=300, max_depth=8)

    # Lấy đúng danh sách và thứ tự 24 cột đặc trưng đầu vào lúc huấn luyện
    train_df = pd.read_csv(TRAIN_PROC_PATH)
    feature_columns = [c for c in train_df.columns if c != "is_delayed"]

    # Ghép bảng dự đoán chi tiết với bảng dữ liệu thô mới để có đầy đủ `body_len`, `num_comments`, `num_components`
    pred_df = pd.read_csv(NEW_PRED_PATH)
    new_raw_df = pd.read_csv(NEW_RAW_PATH)
    new_raw_df["created_dt"] = pd.to_datetime(new_raw_df["created_at"])
    new_raw_df["created_hour"] = new_raw_df["created_dt"].dt.hour
    new_raw_df["created_dayofweek"] = new_raw_df["created_dt"].dt.dayofweek
    workload_map = new_raw_df["assignee"].fillna("Unassigned").value_counts().to_dict()
    new_raw_df["assignee_workload"] = new_raw_df["assignee"].fillna("Unassigned").map(workload_map).astype(int)

    # Chỉ lấy thêm các cột đặc trưng chưa có trong `pred_df` rồi gộp theo `task_key`
    extra_cols = ["task_key", "num_comments", "body_len", "num_components", "created_hour", "created_dayofweek", "assignee_workload"]
    merged_df = pred_df.merge(new_raw_df[extra_cols], on="task_key", how="left")
    merged_df["title"] = merged_df["title"].fillna("")
    merged_df["assignee"] = merged_df["assignee"].fillna("Unassigned")

    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        eval_metrics = json.load(f)

    benchmark_records = pd.read_csv(BENCHMARK_CSV_PATH).to_dict(orient="records") if BENCHMARK_CSV_PATH.exists() else []
    feat_imp_records = pd.read_csv(FEAT_IMP_CSV_PATH).to_dict(orient="records") if FEAT_IMP_CSV_PATH.exists() else []
    eda_summary = pd.read_csv(EDA_SUMMARY_CSV_PATH).to_dict(orient="records") if EDA_SUMMARY_CSV_PATH.exists() else []
    eda_outliers = pd.read_csv(EDA_OUTLIERS_CSV_PATH).to_dict(orient="records") if EDA_OUTLIERS_CSV_PATH.exists() else []

    return {
        "lr_model": lr_model,
        "rf_model": rf_model,
        "feature_columns": feature_columns,
        "tasks": merged_df.to_dict(orient="records"),
        "eval_metrics": eval_metrics,
        "benchmark": benchmark_records,
        "feature_importance": feat_imp_records,
        "eda_summary": eda_summary,
        "eda_outliers": eda_outliers,
    }


STATE = load_dashboard_state()


def build_feature_row(payload: dict[str, object], feature_columns: list[str]) -> pd.DataFrame:
    """Chuyển đổi dữ liệu đầu vào từ form mô phỏng What-If thành vector 24 đặc trưng khớp lúc huấn luyện.

    Args:
        payload (dict[str, object]): Dữ liệu task do người dùng nhập hoặc điều chỉnh trên UI.
        feature_columns (list[str]): Thứ tự 24 cột đặc trưng của mô hình.

    Returns:
        pd.DataFrame: DataFrame 1 dòng x 24 cột sẵn sàng truyền vào `.predict_proba()`.
    """
    now = datetime.now()
    title = str(payload.get("title", "") or "")
    issue_type = str(payload.get("issue_type", "Bug") or "Bug")
    priority = str(payload.get("priority", "Major") or "Major")
    created_hour = int(payload.get("created_hour", now.hour))
    created_dayofweek = int(payload.get("created_dayofweek", now.weekday()))

    row: dict[str, int] = {
        "num_comments": max(0, int(payload.get("num_comments", 1))),
        "body_len": max(0, int(payload.get("body_len", 300))),
        "num_components": max(1, int(payload.get("num_components", 1))),
        "created_hour": min(23, max(0, created_hour)),
        "created_dayofweek": min(6, max(0, created_dayofweek)),
        "is_created_weekend": 1 if created_dayofweek in (5, 6) else 0,
        "title_len": len(title),
        "title_word_count": len(title.split()),
        "assignee_workload": max(1, int(payload.get("assignee_workload", 15))),
        "priority_level": int(PRIORITY_RANK.get(priority, 3)),
    }

    # Gán 10 cờ từ khóa kỹ thuật trong tiêu đề
    lower_title = title.lower()
    for kw in KEYWORDS:
        row[f"kw_{kw}"] = 1 if kw in lower_title else 0

    # Gán One-Hot Encoding cho loại task
    for t_col in ["type_Bug", "type_Improvement", "type_New Feature", "type_Task"]:
        row[t_col] = 1 if t_col == f"type_{issue_type}" else 0

    # Căn chỉnh đúng thứ tự 24 cột của mô hình
    return pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0)


def classify_action_tier(prob: float, threshold: float, body_len: int, num_components: int, priority: str) -> dict[str, str]:
    """Xác định cấp độ hành động DSS (Cấp 1 Khẩn cấp / Cấp 2 Cân nhắc / Cấp 3 An toàn) theo slide thiết kế.

    Args:
        prob (float): Xác suất dự đoán trễ hạn trong [0, 1].
        threshold (float): Ngưỡng cảnh báo trễ hạn đang chọn (mặc định 0.35).
        body_len (int): Độ dài mô tả task (đại diện độ phức tạp yêu cầu).
        num_components (int): Số module liên quan.
        priority (str): Mức độ ưu tiên trên Jira.

    Returns:
        dict[str, str]: Mã cấp độ, nhãn hiển thị và khuyến nghị hành động cụ thể cho PM/Scrum Master.
    """
    if prob < threshold:
        return {
            "tier": "level3",
            "tier_label": "Cấp độ 3 • An toàn",
            "action": "Duy trì tiến độ phân công ban đầu, theo dõi định kỳ tự động.",
        }

    # Task lớn/cốt lõi: ưu tiên cao (Blocker/Critical/Major) hoặc đụng nhiều component hoặc mô tả chi tiết/phức tạp
    is_major_task = (priority in ("Blocker", "Critical", "Major")) or (num_components >= 2) or (body_len >= 800)
    if is_major_task:
        return {
            "tier": "level1",
            "tier_label": "Cấp độ 1 • Khẩn cấp",
            "action": "Ghép đôi lập trình Senior (Pair Programming) hoặc san sẻ ngay công việc phụ trong Daily Standup.",
        }
    return {
        "tier": "level2",
        "tier_label": "Cấp độ 2 • Cân nhắc",
        "action": "Chủ động cắt giảm phạm vi hoặc dời sang Sprint tiếp theo để bảo vệ mục tiêu cốt lõi.",
    }


@app.route("/")
def index():
    """Render trang HTML giao diện chính của DSS Dashboard."""
    return render_template("dashboard.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    """Trả về toàn bộ dữ liệu task, metadata, benchmark 6 mô hình, MDI và thống kê EDA dưới dạng JSON."""
    return jsonify({
        "eval_metrics": STATE["eval_metrics"],
        "benchmark": STATE["benchmark"],
        "feature_importance": STATE["feature_importance"],
        "eda_summary": STATE["eda_summary"],
        "eda_outliers": STATE["eda_outliers"],
        "tasks": STATE["tasks"],
    })


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """API dự đoán trực tiếp (Live Inference) cho bộ mô phỏng What-If trên Dashboard.

    Nhận JSON thông số task từ trình duyệt, trả về:
    - Xác suất trễ hạn từ cả Random Forest và Logistic Regression.
    - Cấp độ hành động & khuyến nghị DSS theo ngưỡng `threshold`.
    - Kịch bản giả lập nếu giảm tải trọng nhân sự (`assignee_workload`) xuống 50% (tối thiểu 2 task).
    """
    payload = request.get_json(force=True) or {}
    threshold = float(payload.get("threshold", 0.35))
    feature_columns: list[str] = STATE["feature_columns"]

    X_input = build_feature_row(payload, feature_columns)
    rf_prob = float(STATE["rf_model"].predict_proba(X_input)[0, 1])
    lr_prob = float(STATE["lr_model"].predict_proba(X_input)[0, 1])

    # Mô phỏng kịch bản điều phối nguồn lực: san sẻ 50% tải trọng hiện tại (hoặc giao cho người đang rảnh ~ 5 task)
    current_wl = max(1, int(payload.get("assignee_workload", 15)))
    reallocated_wl = max(2, min(5, current_wl // 2)) if current_wl > 5 else max(1, current_wl - 1)
    reallocated_payload = dict(payload)
    reallocated_payload["assignee_workload"] = reallocated_wl
    X_realloc = build_feature_row(reallocated_payload, feature_columns)
    rf_prob_realloc = float(STATE["rf_model"].predict_proba(X_realloc)[0, 1])
    lr_prob_realloc = float(STATE["lr_model"].predict_proba(X_realloc)[0, 1])

    rec = classify_action_tier(
        prob=rf_prob,
        threshold=threshold,
        body_len=int(X_input["body_len"].iloc[0]),
        num_components=int(X_input["num_components"].iloc[0]),
        priority=str(payload.get("priority", "Major")),
    )

    return jsonify({
        "rf_prob": round(rf_prob, 4),
        "lr_prob": round(lr_prob, 4),
        "rf_delayed": rf_prob >= threshold,
        "lr_delayed": lr_prob >= threshold,
        "recommendation": rec,
        "reallocation_simulation": {
            "from_workload": current_wl,
            "to_workload": reallocated_wl,
            "rf_prob_after": round(rf_prob_realloc, 4),
            "lr_prob_after": round(lr_prob_realloc, 4),
        },
    })


if __name__ == "__main__":
    print("Khởi chạy DSS Interactive Dashboard tại: http://127.0.0.1:8501")
    # Chạy Flask server nội bộ ở cổng 8501; đặt use_reloader=False để tránh nạp mô hình 2 lần
    app.run(host="127.0.0.1", port=8501, debug=False, use_reloader=False)
