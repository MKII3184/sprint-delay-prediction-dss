"""Huấn luyện mô hình theo quy trình chuẩn 2 giai đoạn KHÔNG rò rỉ dữ liệu (Zero Data Leakage):
1. Đọc tập mẫu cũ (600 task, 24/07–26/10/2026, tỷ lệ 60% đúng hạn / 40% trễ hạn), tách TRƯỚC theo
   tỷ lệ 80% Train (480 task) / 20% Test nội bộ (120 task) phân tầng (`stratify=is_delayed`).
2. Chỉ học từ điển `assignee_workload` (tần suất/kinh nghiệm đảm nhận task của mỗi nhân sự) từ
   tập 80% Train (`train_raw`), sau đó ánh xạ sang 20% Test nội bộ và tập dữ liệu thực tế mới
   (nhân sự chưa từng xuất hiện mặc định = 1). Cách làm này loại bỏ hoàn toàn rò rỉ train/test
   và loại bỏ sự lệch thang đo theo kích thước batch (47 vs 573) khi test dữ liệu mới.
3. Đánh giá 2 bước: Bước 1 trên 20% Test nội bộ (120 task) -> Bước 2 trên 1.026 task thực tế mới
   sau ngày 26/10/2026 (`data/raw/jira_tasks_after_oct26.csv`).

Đầu ra lưu vào `models/` và `reports/`:
- `models/logistic_regression.joblib`, `models/random_forest.joblib`, `models/workload_map.json`
- `reports/evaluation_metrics.json`: đầy đủ chỉ số trên cả 20% Test nội bộ và tập thực tế mới.
- `reports/feature_importance.csv`, `reports/feature_importance.png`
- `reports/roc_comparison.png`: biểu đồ ROC 2 khung (20% Test nội bộ vs Dữ liệu thực tế mới).
- `reports/new_data_predictions.csv`: dự đoán chi tiết từng task trên tập dữ liệu thực tế mới.
"""

from __future__ import annotations  # Hỗ trợ cú pháp type hints hiện đại

import json  # Ghi báo cáo chỉ số và từ điển workload ra file JSON
from pathlib import Path  # Xử lý đường dẫn tệp đa nền tảng

import joblib  # Lưu/tải mô hình scikit-learn hiệu năng cao
import matplotlib.pyplot as plt  # Vẽ đường cong ROC và độ quan trọng đặc trưng
import pandas as pd  # Thư viện xử lý bảng dữ liệu (DataFrame, Series)
from sklearn.ensemble import RandomForestClassifier  # Mô hình Rừng ngẫu nhiên (phi tuyến)
from sklearn.linear_model import LogisticRegression  # Mô hình Hồi quy Logistic (tuyến tính cơ sở)
from sklearn.metrics import (
    accuracy_score,           # Tỷ lệ dự đoán đúng tổng thể: (TP + TN) / Tổng mẫu
    average_precision_score,  # Diện tích dưới đường cong Precision-Recall (PR-AUC)
    confusion_matrix,         # Ma trận nhầm lẫn [[TN, FP], [FN, TP]]
    f1_score,                 # Trung bình điều hòa giữa Precision và Recall
    precision_score,          # Độ chính xác cảnh báo trễ: TP / (TP + FP)
    recall_score,             # Độ phủ bắt đúng task trễ: TP / (TP + FN)
    roc_auc_score,            # Diện tích dưới đường cong ROC
    roc_curve,                # Tọa độ (FPR, TPR) để vẽ đường cong ROC
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # Chia 80/20 phân tầng & 5-Fold CV
from sklearn.pipeline import Pipeline  # Gộp chuẩn hóa + mô hình thành 1 pipeline khép kín
from sklearn.preprocessing import StandardScaler  # Chuẩn hóa Z-score cho Logistic Regression

# Hỗ trợ chạy cả `python src/train_models.py` lẫn `python -m src.train_models`
try:
    from src.crawl_new_tasks import crawl_tasks_after_cutoff
except ImportError:
    from crawl_new_tasks import crawl_tasks_after_cutoff

# --- ĐỊNH NGHĨA ĐƯỜNG DẪN THƯ MỤC VÀ TỆP ---
BASE_DIR = Path(__file__).resolve().parent.parent                                           # Thư mục gốc project
OLD_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_spark_tasks_sample_600.xlsx"             # Dữ liệu thô tập mẫu cũ (600)
NEW_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_tasks_after_oct26.csv"                     # Dữ liệu thô tập mới (> 26/10)
NEW_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_new_tasks_after_oct26.csv"  # Ma trận đặc trưng tập mới
MODELS_DIR = BASE_DIR / "models"                                                            # Thư mục lưu mô hình `.joblib`
REPORTS_DIR = BASE_DIR / "reports"                                                          # Thư mục lưu báo cáo & biểu đồ

# --- THAM SỐ HUẤN LUYỆN & NGƯỠNG QUYẾT ĐỊNH ---
RANDOM_STATE = 42          # Hạt giống ngẫu nhiên cố định giúp tái lập kết quả chia 80/20 và huấn luyện
TEST_SIZE = 0.20           # Tỷ lệ tách tập kiểm thử nội bộ: 20% (120 mẫu), giữ lại 80% (480 mẫu) để train
DEFAULT_THRESHOLD = 0.50   # Ngưỡng phân loại mặc định
DSS_THRESHOLD = 0.35       # Ngưỡng DSS hạ thấp để ưu tiên Recall, giảm bỏ sót rủi ro trễ hạn

# Danh sách 10 từ khóa kỹ thuật trích xuất từ tiêu đề
KEYWORDS = ["fix", "support", "add", "test", "fail", "error", "cleanup", "release", "doc", "sql"]
# Thứ bậc ưu tiên (Ordinal Encoding) từ cao (5) xuống thấp (1)
PRIORITY_RANK = {"Blocker": 5, "Critical": 4, "Major": 3, "Minor": 2, "Trivial": 1}
# Danh sách cố định tên và thứ tự chính xác 24 cột đặc trưng đầu vào của mô hình
FEATURE_COLUMNS = (
    ["num_comments", "body_len", "num_components", "created_hour", "created_dayofweek", "is_created_weekend", "title_len", "title_word_count"]
    + [f"kw_{kw}" for kw in KEYWORDS]
    + ["assignee_workload", "priority_level", "type_Bug", "type_Improvement", "type_New Feature", "type_Task"]
)


def summarize_raw_dataset(df: pd.DataFrame, source_name: str) -> dict[str, object]:
    """Tạo thống kê khoảng thời gian và phân bố nhãn cho một tập dữ liệu thô.

    Args:
        df (pd.DataFrame): Bảng dữ liệu thô chứa `created_at`, `resolved_at` và `is_delayed`.
        source_name (str): Tên tệp nguồn dùng để ghi chú trong báo cáo JSON.

    Returns:
        dict[str, object]: Từ điển chứa tổng số dòng, khoảng thời gian min/max và tỷ lệ nhãn.
    """
    created = pd.to_datetime(df["created_at"])   # Chuyển cột ngày tạo sang kiểu thời gian
    resolved = pd.to_datetime(df["resolved_at"]) # Chuyển cột ngày đóng sang kiểu thời gian
    ratio = df["is_delayed"].value_counts(normalize=True).round(4).to_dict()
    counts = df["is_delayed"].value_counts().to_dict()
    return {
        "source_file": source_name,
        "num_records": int(len(df)),
        "created_at_min": created.min().strftime("%Y-%m-%d %H:%M:%S"),
        "created_at_max": created.max().strftime("%Y-%m-%d %H:%M:%S"),
        "resolved_at_min": resolved.min().strftime("%Y-%m-%d %H:%M:%S"),
        "resolved_at_max": resolved.max().strftime("%Y-%m-%d %H:%M:%S"),
        "label_counts": {str(k): int(v) for k, v in counts.items()},
        "label_ratio": {str(k): float(v) for k, v in ratio.items()},
    }


def build_features(
    raw_df: pd.DataFrame,
    workload_map: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Biến đổi dữ liệu thô thành ma trận 24 đặc trưng số học mà KHÔNG gây rò rỉ giữa Train và Test.

    Args:
        raw_df (pd.DataFrame): Dữ liệu thô (cần đủ `title`, `created_at`, `assignee`, `priority`, `issue_type`,
            `num_comments`, `body_len`, `num_components`, `is_delayed`).
        workload_map (dict[str, int] | None): Từ điển `{tên_nhân_sự: số_task}` học sẵn từ tập Train.
            Nếu truyền `None` (khi xử lý tập Train), hàm tự đếm từ `raw_df` và trả về từ điển đó;
            nếu đã có `workload_map` (khi xử lý Test 20% hoặc tập mới), chỉ ánh xạ từ từ điển của Train
            và điền `1` cho nhân sự mới chưa gặp trong tập Train.

    Returns:
        tuple[pd.DataFrame, pd.Series, dict[str, int]]:
            - `X`: Ma trận đặc trưng số học có đúng 24 cột theo thứ tự `FEATURE_COLUMNS`.
            - `y`: Chuỗi nhãn thực tế `is_delayed` (0 hoặc 1).
            - `workload_map`: Từ điển tần suất nhân sự đã sử dụng.
    """
    df = raw_df.copy()  # Tạo bản sao tránh sửa trực tiếp dữ liệu đầu vào

    # 1. Trích xuất đặc trưng thời gian từ `created_at`
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["created_hour"] = df["created_at"].dt.hour                                # Giờ tạo trong ngày (0..23)
    df["created_dayofweek"] = df["created_at"].dt.dayofweek                      # Thứ trong tuần (0=Thứ 2..6=CN)
    df["is_created_weekend"] = df["created_dayofweek"].isin([5, 6]).astype(int)  # 1 nếu tạo vào Thứ 7 hoặc CN

    # 2. Trích xuất đặc trưng văn bản từ `title`
    titles = df["title"].fillna("").astype(str)
    df["title_len"] = titles.str.len()                               # Tổng số ký tự của tiêu đề
    df["title_word_count"] = titles.apply(lambda x: len(x.split()))  # Tổng số từ trong tiêu đề
    lower_titles = titles.str.lower()                                # Đưa về chữ thường để khớp từ khóa không phân biệt hoa/thường
    for kw in KEYWORDS:
        # Dùng `rf"\b{kw}"` (word boundary ở đầu từ) để không khớp nhầm từ con (VD: `add` trong `address`, `doc` trong `docker`)
        df[f"kw_{kw}"] = lower_titles.str.contains(rf"\b{kw}", regex=True, na=False).astype(int)

    # 3. Ánh xạ tải trọng / kinh nghiệm xử lý (`assignee_workload`) chỉ học từ tập Train
    assignees = df["assignee"].fillna("Unassigned")
    if workload_map is None:
        # Chỉ tính tần suất khi đang xử lý tập huấn luyện (`train_raw`)
        workload_map = {str(k): int(v) for k, v in assignees.value_counts().to_dict().items()}
    # Nhân sự mới chưa xuất hiện trong tập Train được gán giá trị mặc định = 1
    df["assignee_workload"] = assignees.map(workload_map).fillna(1).astype(int)

    # 4. Mã hóa mức ưu tiên (Ordinal) và loại task (One-Hot)
    df["priority_level"] = df["priority"].map(PRIORITY_RANK).fillna(3).astype(int)
    df = pd.get_dummies(df, columns=["issue_type"], prefix="type", dtype=int)

    # 5. Tách nhãn mục tiêu và căn chỉnh ma trận đặc trưng theo đúng 24 cột cố định
    y = df["is_delayed"].astype(int)
    X = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return X, y, workload_map


def evaluate_at_threshold(y_true: pd.Series, probs, threshold: float) -> dict[str, object]:
    """Tính các chỉ số phân loại tại một ngưỡng xác suất xác định.

    Args:
        y_true (pd.Series): Nhãn thực tế (0 = đúng hạn, 1 = trễ hạn).
        probs (array-like): Xác suất dự đoán lớp 1 (trễ hạn) nằm trong [0, 1].
        threshold (float): Ngưỡng cắt phân loại (mẫu có `probs >= threshold` dự đoán là 1).

    Returns:
        dict[str, object]: Từ điển chứa `threshold`, `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`.
    """
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def evaluate_split(y_true: pd.Series, probs) -> dict[str, object]:
    """Đánh giá đầy đủ ROC-AUC, PR-AUC và các chỉ số tại ngưỡng 0.50 & 0.35 cho một tập test.

    Args:
        y_true (pd.Series): Nhãn thực tế của tập kiểm thử.
        probs (array-like): Xác suất dự đoán lớp 1 trên tập kiểm thử đó.

    Returns:
        dict[str, object]: Thống kê cỡ mẫu, tỷ lệ trễ, `roc_auc`, `pr_auc` và kết quả tại 2 ngưỡng `0.50`, `0.35`.
    """
    return {
        "num_records": int(len(y_true)),
        "delayed_count": int(y_true.sum()),
        "delayed_ratio": round(float(y_true.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "mean_predicted_prob": round(float(probs.mean()), 4),
        "threshold_0_50": evaluate_at_threshold(y_true, probs, DEFAULT_THRESHOLD),
        "threshold_0_35": evaluate_at_threshold(y_true, probs, DSS_THRESHOLD),
    }


def save_plots(
    y_test_holdout: pd.Series,
    lr_probs_holdout,
    rf_probs_holdout,
    y_new: pd.Series,
    lr_probs_new,
    rf_probs_new,
    importances: pd.Series,
    output_dir: Path,
) -> None:
    """Lưu biểu đồ ROC so sánh 2 giai đoạn test (20% nội bộ & thực tế mới) và Top 10 Feature Importance.

    Args:
        y_test_holdout (pd.Series): Nhãn thực tế trên tập 20% Test nội bộ (120 mẫu).
        lr_probs_holdout (array-like): Xác suất dự đoán của Logistic Regression trên tập 20% Test nội bộ.
        rf_probs_holdout (array-like): Xác suất dự đoán của Random Forest trên tập 20% Test nội bộ.
        y_new (pd.Series): Nhãn thực tế trên tập dữ liệu thực tế mới (1.026 mẫu).
        lr_probs_new (array-like): Xác suất dự đoán của Logistic Regression trên tập thực tế mới.
        rf_probs_new (array-like): Xác suất dự đoán của Random Forest trên tập thực tế mới.
        importances (pd.Series): Độ quan trọng đặc trưng MDI từ Random Forest đã sắp xếp giảm dần.
        output_dir (Path): Thư mục lưu 2 ảnh `.png` (`reports/`).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Khung trái: ROC trên 20% Test nội bộ (120 mẫu)
    for label, probs, style in [
        ("Random Forest", rf_probs_holdout, "-"),
        ("Logistic Regression", lr_probs_holdout, "--"),
    ]:
        fpr, tpr, _ = roc_curve(y_test_holdout, probs)
        axes[0].plot(fpr, tpr, linestyle=style, linewidth=2, label=f"{label} (AUC = {roc_auc_score(y_test_holdout, probs):.3f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    axes[0].set_title(f"ROC - 20% Test Nội Bộ (n = {len(y_test_holdout)})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    # Khung phải: ROC trên Dữ liệu thực tế mới (1.026 mẫu)
    for label, probs, style in [
        ("Random Forest", rf_probs_new, "-"),
        ("Logistic Regression", lr_probs_new, "--"),
    ]:
        fpr, tpr, _ = roc_curve(y_new, probs)
        axes[1].plot(fpr, tpr, linestyle=style, linewidth=2, label=f"{label} (AUC = {roc_auc_score(y_new, probs):.3f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    axes[1].set_title(f"ROC - Dữ Liệu Thực Tế Mới (n = {len(y_new)})")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.25)

    fig.suptitle("So Sánh Đường Cong ROC: Test Nội Bộ (20%) vs Dữ Liệu Thực Tế Mới", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_comparison.png", dpi=150)
    plt.close(fig)

    # Biểu đồ Top 10 đặc trưng quan trọng nhất của Random Forest (huấn luyện trên 80% Train = 480 mẫu)
    top_imp = importances.head(10).sort_values(ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(top_imp.index, top_imp.values * 100, color="#0284c7")
    plt.xlabel("Feature Importance (%)")
    plt.title("Top 10 Random Forest Feature Importances (80% Train = 480 Tasks)")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


def main() -> None:
    """Chạy quy trình: tách 80/20 trước -> fit feature trên 80% Train -> đánh giá 20% nội bộ & 1.026 thực tế mới."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Đọc dữ liệu thô mẫu cũ (600 dòng) và tách 80% Train / 20% Test nội bộ TRƯỚC KHI tạo biến workload
    old_raw_df = pd.read_excel(OLD_RAW_PATH)
    train_raw_df, test20_raw_df = train_test_split(
        old_raw_df,
        test_size=TEST_SIZE,                    # Tách 20% (120 dòng) làm tập kiểm thử nội bộ
        random_state=RANDOM_STATE,              # Cố định hạt giống để tái lập kết quả chia
        stratify=old_raw_df["is_delayed"],      # Giữ đúng tỷ lệ 60% đúng hạn / 40% trễ hạn ở cả Train và Test
    )

    # Học từ điển `workload_map` CHỈ từ 80% tập Train (480 dòng), sau đó ánh xạ sang Test 20%
    X_train, y_train, workload_map = build_features(train_raw_df, workload_map=None)
    X_test_holdout, y_test_holdout, _ = build_features(test20_raw_df, workload_map=workload_map)

    # Lưu từ điển `workload_map` sang `models/` để Dashboard và hệ thống suy luận dùng đúng cùng thang đo
    with open(MODELS_DIR / "workload_map.json", "w", encoding="utf-8") as f:
        json.dump(workload_map, f, ensure_ascii=False, indent=2)

    # 2. Nạp tập dữ liệu thực tế mới sau ngày 26/10/2026 và ánh xạ bằng chính `workload_map` của tập Train 80%
    if NEW_RAW_PATH.exists():
        new_raw_df = pd.read_csv(NEW_RAW_PATH)
    else:
        new_raw_df = crawl_tasks_after_cutoff()

    X_new, y_new, _ = build_features(new_raw_df, workload_map=workload_map)

    # Lưu ma trận đặc trưng đã xử lý của tập thực tế mới để phục vụ kiểm tra/đối chiếu
    processed_new_df = X_new.copy()
    processed_new_df.insert(3, "is_delayed", y_new)
    NEW_PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed_new_df.to_csv(NEW_PROCESSED_PATH, index=False, encoding="utf-8-sig")

    # 3. Khởi tạo 2 mô hình phân loại của hệ thống DSS
    models = {
        # Mô hình 1: Logistic Regression kèm chuẩn hóa Z-score (`StandardScaler`) trong Pipeline (fit riêng trên tập Train)
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        # Mô hình 2: Random Forest (300 cây quyết định Gini, giới hạn độ sâu max_depth=8 chống quá khớp)
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            random_state=RANDOM_STATE,
        ),
    }

    old_meta = summarize_raw_dataset(old_raw_df, OLD_RAW_PATH.name)
    new_meta = summarize_raw_dataset(new_raw_df, NEW_RAW_PATH.name)

    results: dict[str, object] = {
        "train_dataset": old_meta,
        "split_config": {
            "train_size": int(len(X_train)),
            "train_ratio": 0.8,
            "internal_test_size": int(len(X_test_holdout)),
            "internal_test_ratio": 0.2,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "leak_free_workload_mapping": True,
        },
        "test_new_dataset": new_meta,
        "features_count": int(X_train.shape[1]),
        "models": {},
    }

    # 4. Đánh giá 5-Fold CV trên 80% Train (480), fit trên 80% Train, sau đó test 2 bước (20% nội bộ -> thực tế mới)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    probs_holdout_map: dict[str, object] = {}
    probs_new_map: dict[str, object] = {}

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train, y_train)

        probs_holdout = model.predict_proba(X_test_holdout)[:, 1]
        probs_new = model.predict_proba(X_new)[:, 1]
        probs_holdout_map[name] = probs_holdout
        probs_new_map[name] = probs_new

        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

        results["models"][name] = {
            "cv_5fold_train80_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_5fold_train80_roc_auc_std": round(float(cv_scores.std()), 4),
            "internal_test_20pct": evaluate_split(y_test_holdout, probs_holdout),
            "new_real_data": evaluate_split(y_new, probs_new),
        }

    # 5. Độ quan trọng đặc trưng (Mean Decrease in Impurity - MDI) từ Random Forest
    rf_model: RandomForestClassifier = models["random_forest"]
    importances = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    imp_df = importances.reset_index()
    imp_df.columns = ["feature", "importance"]
    imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)
    imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")

    # 6. Lưu file dự đoán chi tiết cho từng task trên tập thực tế mới (kèm `assignee_workload` đã ánh xạ sạch)
    pred_df = new_raw_df[
        ["task_key", "title", "issue_type", "priority", "assignee", "created_at", "duration_days", "is_delayed"]
    ].copy()
    pred_df = pred_df.rename(columns={"is_delayed": "actual_is_delayed"})
    pred_df["assignee_workload"] = X_new["assignee_workload"].values
    pred_df["lr_prob"] = probs_new_map["logistic_regression"].round(4)
    pred_df["lr_pred_0_50"] = (probs_new_map["logistic_regression"] >= DEFAULT_THRESHOLD).astype(int)
    pred_df["lr_pred_0_35"] = (probs_new_map["logistic_regression"] >= DSS_THRESHOLD).astype(int)
    pred_df["rf_prob"] = probs_new_map["random_forest"].round(4)
    pred_df["rf_pred_0_50"] = (probs_new_map["random_forest"] >= DEFAULT_THRESHOLD).astype(int)
    pred_df["rf_pred_0_35"] = (probs_new_map["random_forest"] >= DSS_THRESHOLD).astype(int)
    pred_df.to_csv(REPORTS_DIR / "new_data_predictions.csv", index=False, encoding="utf-8-sig")

    # 7. Vẽ biểu đồ ROC (2 khung) và Top 10 Feature Importance
    save_plots(
        y_test_holdout=y_test_holdout,
        lr_probs_holdout=probs_holdout_map["logistic_regression"],
        rf_probs_holdout=probs_holdout_map["random_forest"],
        y_new=y_new,
        lr_probs_new=probs_new_map["logistic_regression"],
        rf_probs_new=probs_new_map["random_forest"],
        importances=importances,
        output_dir=REPORTS_DIR,
    )

    # 8. Lưu báo cáo JSON
    with open(REPORTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 9. In tóm tắt kết quả ra màn hình console
    print("=== CHIA TẬP MẪU CŨ (600 DÒNG, TỶ LỆ 60/40) ===")
    print(f"Train (80%): {len(X_train)} dòng | Test nội bộ (20%): {len(X_test_holdout)} dòng | Đặc trưng: {X_train.shape[1]}")

    print("\n=== BƯỚC 1: KẾT QUẢ TRÊN 20% TEST NỘI BỘ (120 TASK) ===")
    for name, metrics in results["models"].items():
        m = metrics["internal_test_20pct"]
        t50, t35 = m["threshold_0_50"], m["threshold_0_35"]
        print(f"- {name}: CV_80%={metrics['cv_5fold_train80_roc_auc_mean']:.4f}±{metrics['cv_5fold_train80_roc_auc_std']:.4f} | Test20% ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}")
        print(f"  + Ngưỡng 0.50: Acc={t50['accuracy']:.4f}, Prec={t50['precision']:.4f}, Recall={t50['recall']:.4f}, F1={t50['f1']:.4f}, CM={t50['confusion_matrix']}")
        print(f"  + Ngưỡng 0.35: Acc={t35['accuracy']:.4f}, Prec={t35['precision']:.4f}, Recall={t35['recall']:.4f}, F1={t35['f1']:.4f}, CM={t35['confusion_matrix']}")

    print(f"\n=== BƯỚC 2: KẾT QUẢ TRÊN DỮ LIỆU THỰC TẾ MỚI ({new_meta['num_records']} TASK SAU 26/10/2026) ===")
    for name, metrics in results["models"].items():
        m = metrics["new_real_data"]
        t50, t35 = m["threshold_0_50"], m["threshold_0_35"]
        print(f"- {name}: New ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}")
        print(f"  + Ngưỡng 0.50: Acc={t50['accuracy']:.4f}, Prec={t50['precision']:.4f}, Recall={t50['recall']:.4f}, F1={t50['f1']:.4f}, CM={t50['confusion_matrix']}")
        print(f"  + Ngưỡng 0.35: Acc={t35['accuracy']:.4f}, Prec={t35['precision']:.4f}, Recall={t35['recall']:.4f}, F1={t35['f1']:.4f}, CM={t35['confusion_matrix']}")

    print("\n=== TOP 8 ĐẶC TRƯNG QUAN TRỌNG (RANDOM FOREST MDI - TRAIN 80%) ===")
    print(imp_df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
