"""Ứng dụng Web Dashboard tương tác cho Hệ thống Hỗ trợ Ra quyết định (DSS) dự báo trễ hạn Sprint.

Tính năng chính:
1. Tổng quan KPI & Điều chỉnh ngưỡng rủi ro trực tiếp (Risk Threshold Slider 0.15 -> 0.75):
   tính lại tức thời Accuracy, Precision, Recall, F1, Confusion Matrix và Ma trận hành động 3 cấp độ.
2. Danh sách & Bộ lọc task kiểm thử thực tế (1.026 task mới sau 26/10/2026):
   tìm kiếm theo mã/tiêu đề/người làm, lọc theo loại việc, độ ưu tiên, cấp độ cảnh báo.
3. Bộ mô phỏng "What-If" điều phối nguồn lực (Live ML Inference):
   chọn 1 task bất kỳ hoặc nhập thông số mới, điều chỉnh kinh nghiệm/tần suất người làm (`assignee_workload`),
   độ chi tiết mô tả (`body_len`), độ ưu tiên... và gọi trực tiếp mô hình Random Forest & Logistic Regression
   (`.joblib`) để xem xác suất trễ hạn thay đổi theo thời gian thực.
4. Tab Phân tích Mô tả (EDA) và so sánh 2 mô hình chính (Logistic Regression vs Random Forest).

Chạy server:
    python src/dashboard.py
Mở trình duyệt tại:
    http://127.0.0.1:8501
"""

from __future__ import annotations  # Hỗ trợ cú pháp type hints hiện đại

import json  # Đọc file báo cáo JSON và từ điển `workload_map.json`
import re  # Kiểm tra biên từ `\b` cho 10 từ khóa kỹ thuật khớp với `train_models.py`
from datetime import datetime  # Lấy giờ/thứ mặc định nếu payload không truyền thời gian tạo
from pathlib import Path  # Xử lý đường dẫn tệp đa nền tảng

import joblib  # Nạp mô hình `.joblib` đã huấn luyện
import pandas as pd  # Đọc và ghép bảng CSV kết quả
from flask import Flask, jsonify, render_template, request  # Framework web nhẹ chạy giao diện & REST API

# Hỗ trợ import cả khi chạy trực tiếp `python src/dashboard.py` lẫn chạy module `python -m src.dashboard`
try:
    from src.eda import main as run_eda
    from src.train_models import FEATURE_COLUMNS, KEYWORDS, PRIORITY_RANK, main as train_all_models
except ImportError:
    from eda import main as run_eda
    from train_models import FEATURE_COLUMNS, KEYWORDS, PRIORITY_RANK, main as train_all_models

# --- CẤU HÌNH ĐƯỜNG DẪN THƯ MỤC VÀ TỆP ---
BASE_DIR = Path(__file__).resolve().parent.parent               # Thư mục gốc của project
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"    # Thư mục chứa giao diện HTML (`dashboard.html`)
MODELS_DIR = BASE_DIR / "models"                                # Thư mục chứa file `.joblib` và `workload_map.json`
REPORTS_DIR = BASE_DIR / "reports"                              # Thư mục chứa bảng JSON/CSV và biểu đồ
DATA_RAW_DIR = BASE_DIR / "data" / "raw"                        # Thư mục dữ liệu thô

LR_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"       # Đường dẫn mô hình Logistic Regression
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"             # Đường dẫn mô hình Random Forest
WORKLOAD_MAP_PATH = MODELS_DIR / "workload_map.json"            # Từ điển tần suất nhân sự học từ 80% tập Train
NEW_RAW_PATH = DATA_RAW_DIR / "jira_tasks_after_oct26.csv"      # Dữ liệu thô 1.026 task mới (> 26/10)
NEW_PRED_PATH = REPORTS_DIR / "new_data_predictions.csv"        # Bảng dự đoán chi tiết cho từng task mới
METRICS_JSON_PATH = REPORTS_DIR / "evaluation_metrics.json"     # Báo cáo số liệu đánh giá 2 bước
FEAT_IMP_CSV_PATH = REPORTS_DIR / "feature_importance.csv"      # Bảng độ quan trọng đặc trưng MDI
EDA_SUMMARY_CSV_PATH = REPORTS_DIR / "eda_summary.csv"          # Bảng thống kê mô tả EDA

# Khởi tạo đối tượng ứng dụng Flask, trỏ `template_folder` vào `src/templates/`
app = Flask(__name__, template_folder=str(TEMPLATE_DIR))


def ensure_artifacts_ready() -> None:
    """Đảm bảo mô hình `.joblib`, dữ liệu mới và báo cáo EDA/dự đoán đã sẵn sàng trước khi mở Dashboard.

    Nếu clone mới từ GitHub chưa có các tệp sinh tự động (do nằm trong `.gitignore`),
    hàm tự động gọi `train_all_models()` và `run_eda()` để tái tạo đầy đủ trước khi phục vụ giao diện.
    """
    if not (
        LR_MODEL_PATH.exists()
        and RF_MODEL_PATH.exists()
        and WORKLOAD_MAP_PATH.exists()
        and NEW_RAW_PATH.exists()
        and NEW_PRED_PATH.exists()
        and METRICS_JSON_PATH.exists()
    ):
        print("Chưa có đầy đủ mô hình/dữ liệu kiểm thử, đang chạy huấn luyện tự động...")
        train_all_models()
    if not EDA_SUMMARY_CSV_PATH.exists():
        print("Chưa có bảng thống kê mô tả EDA, đang chạy `src/eda.py` tự động...")
        run_eda()


def load_dashboard_state() -> dict[str, object]:
    """Nạp toàn bộ mô hình, dữ liệu task và báo cáo vào bộ nhớ RAM để phản hồi API tức thì.

    Returns:
        dict[str, object]: Từ điển trạng thái gồm `lr_model`, `rf_model`, `workload_map`,
            danh sách `tasks`, `eval_metrics`, `feature_importance` và `eda_summary`.
    """
    ensure_artifacts_ready()

    # Nạp 2 mô hình đã huấn luyện trên 80% tập mẫu cũ (480 task)
    lr_model = joblib.load(LR_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)

    # Nạp từ điển `workload_map` học từ 80% tập Train
    with open(WORKLOAD_MAP_PATH, "r", encoding="utf-8") as f:
        workload_map: dict[str, int] = json.load(f)

    # Đọc bảng dự đoán chi tiết và ghép thêm các cột kỹ thuật từ file thô để lọc/nạp vào Simulator
    pred_df = pd.read_csv(NEW_PRED_PATH)
    new_raw_df = pd.read_csv(NEW_RAW_PATH)
    new_raw_df["created_dt"] = pd.to_datetime(new_raw_df["created_at"])
    new_raw_df["created_hour"] = new_raw_df["created_dt"].dt.hour
    new_raw_df["created_dayofweek"] = new_raw_df["created_dt"].dt.dayofweek

    # Tránh trùng cột `assignee_workload` nếu đã lưu sẵn trong `pred_df`
    if "assignee_workload" not in pred_df.columns:
        pred_df["assignee_workload"] = pred_df["assignee"].fillna("Unassigned").map(workload_map).fillna(1).astype(int)

    extra_cols = ["task_key", "num_comments", "body_len", "num_components", "created_hour", "created_dayofweek"]
    # Ghép trái (`how="left"`) theo `task_key` để giữ toàn bộ bản ghi dự đoán
    merged_df = pred_df.merge(new_raw_df[extra_cols], on="task_key", how="left")
    merged_df["title"] = merged_df["title"].fillna("")
    merged_df["assignee"] = merged_df["assignee"].fillna("Unassigned")

    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        eval_metrics = json.load(f)

    feat_imp_records = pd.read_csv(FEAT_IMP_CSV_PATH).to_dict(orient="records") if FEAT_IMP_CSV_PATH.exists() else []
    eda_summary = pd.read_csv(EDA_SUMMARY_CSV_PATH).to_dict(orient="records") if EDA_SUMMARY_CSV_PATH.exists() else []

    return {
        "lr_model": lr_model,
        "rf_model": rf_model,
        "workload_map": workload_map,
        "tasks": merged_df.to_dict(orient="records"),
        "eval_metrics": eval_metrics,
        "feature_importance": feat_imp_records,
        "eda_summary": eda_summary,
    }


# Nạp toàn bộ trạng thái một lần khi khởi động server
STATE = load_dashboard_state()


def build_feature_row(payload: dict[str, object]) -> pd.DataFrame:
    """Chuyển dữ liệu nhập từ form mô phỏng What-If thành vector 24 đặc trưng khớp lúc huấn luyện.

    Args:
        payload (dict[str, object]): Từ điển thông số task gửi từ frontend (`/api/simulate`).

    Returns:
        pd.DataFrame: Bảng 1 dòng x 24 cột theo đúng thứ tự `FEATURE_COLUMNS`.
    """
    now = datetime.now()
    title = str(payload.get("title", "") or "")
    issue_type = str(payload.get("issue_type", "Bug") or "Bug")
    priority = str(payload.get("priority", "Major") or "Major")
    created_hour = int(payload.get("created_hour", now.hour))
    created_dayofweek = int(payload.get("created_dayofweek", now.weekday()))

    # Khởi tạo giá trị số học thô & dẫn xuất thời gian/tiêu đề
    row: dict[str, int] = {
        "num_comments": max(0, int(payload.get("num_comments", 1))),
        "body_len": max(0, int(payload.get("body_len", 300))),
        "num_components": max(1, int(payload.get("num_components", 1))),
        "created_hour": min(23, max(0, created_hour)),
        "created_dayofweek": min(6, max(0, created_dayofweek)),
        "is_created_weekend": 1 if created_dayofweek in (5, 6) else 0,
        "title_len": len(title),
        "title_word_count": len(title.split()),
        "assignee_workload": max(1, int(payload.get("assignee_workload", 10))),
        "priority_level": int(PRIORITY_RANK.get(priority, 3)),
    }

    # Gán 10 cờ từ khóa kỹ thuật dùng biên từ `\b` giống hệt `train_models.py`
    lower_title = title.lower()
    for kw in KEYWORDS:
        row[f"kw_{kw}"] = 1 if re.search(rf"\b{kw}", lower_title) else 0

    # Gán One-Hot Encoding cho loại công việc (`issue_type`)
    for t_col in ["type_Bug", "type_Improvement", "type_New Feature", "type_Task"]:
        row[t_col] = 1 if t_col == f"type_{issue_type}" else 0

    # Căn chỉnh đúng thứ tự 24 cột của `FEATURE_COLUMNS`
    return pd.DataFrame([row]).reindex(columns=FEATURE_COLUMNS, fill_value=0)


def classify_action_tier(prob: float, threshold: float, body_len: int, num_components: int, priority: str) -> dict[str, str]:
    """Xác định cấp độ hành động DSS (Cấp 1 Khẩn cấp / Cấp 2 Cân nhắc / Cấp 3 An toàn).

    Quy tắc phân tầng hợp lý (tránh dồn 95% cảnh báo vào Cấp độ 1 do `Major` là mức mặc định phổ biến):
    - Cấp độ 3 (An toàn): `prob < threshold`.
    - Cấp độ 1 (Khẩn cấp): `prob >= threshold` VÀ task có độ phức tạp/rủi ro cao
      (`priority` là `Blocker` hoặc `Critical`, HOẶC đụng >= 2 component, HOẶC đặc tả dài `body_len >= 1200`).
    - Cấp độ 2 (Cân nhắc): `prob >= threshold` nhưng là task mức thường/nhỏ (`Major`/`Minor`/`Trivial`, 1 component, `body_len < 1200`).

    Args:
        prob (float): Xác suất dự đoán trễ hạn trong [0, 1].
        threshold (float): Ngưỡng cảnh báo đang chọn (mặc định 0.35).
        body_len (int): Độ dài mô tả task.
        num_components (int): Số module liên quan.
        priority (str): Mức độ ưu tiên trên Jira.

    Returns:
        dict[str, str]: Mã cấp độ (`tier`), nhãn hiển thị (`tier_label`) và hành động khuyến nghị (`action`).
    """
    if prob < threshold:
        return {
            "tier": "level3",
            "tier_label": "Cấp độ 3 • An toàn",
            "action": "Duy trì tiến độ phân công ban đầu, theo dõi định kỳ tự động.",
        }

    is_major_task = (priority in ("Blocker", "Critical")) or (num_components >= 2) or (body_len >= 1200)
    if is_major_task:
        return {
            "tier": "level1",
            "tier_label": "Cấp độ 1 • Khẩn cấp",
            "action": "Ghép đôi lập trình Senior/Core Maintainer hoặc chia nhỏ phạm vi ngay trong Daily Standup.",
        }
    return {
        "tier": "level2",
        "tier_label": "Cấp độ 2 • Cân nhắc",
        "action": "Chủ động cắt giảm phạm vi phụ hoặc chuyển sang Sprint kế tiếp để bảo vệ mục tiêu cốt lõi.",
    }


@app.route("/")
def index():
    """Render trang HTML giao diện chính của DSS Dashboard."""
    return render_template("dashboard.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    """Trả về toàn bộ dữ liệu task mới, chỉ số 2 mô hình, MDI và thống kê EDA dưới dạng JSON."""
    return jsonify({
        "eval_metrics": STATE["eval_metrics"],
        "feature_importance": STATE["feature_importance"],
        "eda_summary": STATE["eda_summary"],
        "tasks": STATE["tasks"],
    })


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """API dự đoán trực tiếp (Live Inference) cho bộ mô phỏng What-If trên Dashboard.

    Ngoài việc trả về xác suất hiện tại, API còn chạy mô phỏng phương án can thiệp thực tế
    dựa trên đặc thù dữ liệu Apache Spark (ghép đôi với Core Maintainer có `assignee_workload = 25`
    và tách nhỏ phạm vi `num_components = 1`) để PM thấy ngay xác suất trễ thay đổi ra sao.
    """
    payload = request.get_json(force=True) or {}
    threshold = float(payload.get("threshold", 0.35))

    # 1. Chấm điểm phương án hiện tại bằng cả 2 mô hình `.joblib`
    X_input = build_feature_row(payload)
    rf_prob = float(STATE["rf_model"].predict_proba(X_input)[0, 1])
    lr_prob = float(STATE["lr_model"].predict_proba(X_input)[0, 1])

    # 2. Mô phỏng phương án can thiệp DSS: ghép đôi Senior/Core Maintainer (kinh nghiệm ~25 task trong tập train)
    #    và giới hạn phạm vi về 1 component để giảm rủi ro phụ thuộc chéo
    current_wl = max(1, int(payload.get("assignee_workload", 10)))
    target_wl = 25 if current_wl < 25 else current_wl
    target_comp = 1
    sim_payload = dict(payload)
    sim_payload["assignee_workload"] = target_wl
    sim_payload["num_components"] = target_comp
    X_sim = build_feature_row(sim_payload)
    rf_prob_after = float(STATE["rf_model"].predict_proba(X_sim)[0, 1])
    lr_prob_after = float(STATE["lr_model"].predict_proba(X_sim)[0, 1])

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
        "intervention_simulation": {
            "from_workload": current_wl,
            "to_workload": target_wl,
            "from_components": int(X_input["num_components"].iloc[0]),
            "to_components": target_comp,
            "rf_prob_after": round(rf_prob_after, 4),
            "lr_prob_after": round(lr_prob_after, 4),
        },
    })


if __name__ == "__main__":
    print("Khởi chạy DSS Interactive Dashboard tại: http://127.0.0.1:8501")
    # Chạy Flask web server nội bộ cổng 8501; đặt use_reloader=False để tránh nạp 2 lần mô hình vào RAM
    app.run(host="127.0.0.1", port=8501, debug=False, use_reloader=False)
