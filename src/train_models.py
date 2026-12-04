"""Huấn luyện trên 100% dữ liệu mẫu cũ (60% đúng hạn / 40% trễ hạn) và kiểm thử trên dữ liệu Jira mới sau 26/10/2026.

Luồng thực thi chính:
1. Đọc toàn bộ 600 bản ghi đã xử lý từ `data/processed/processed_tasks_dataset.csv` làm tập huấn luyện (100%, không cắt test nội bộ).
2. Đọc tập dữ liệu mới sau ngày 26/10/2026 từ `data/raw/jira_tasks_after_oct26.csv` (tự động cào nếu chưa có),
   áp dụng cùng quy trình kỹ nghệ đặc trưng và căn chỉnh đúng 24 cột của tập huấn luyện.
3. Huấn luyện 2 mô hình: Logistic Regression (kèm StandardScaler) và Random Forest (`n_estimators=300, max_depth=8`).
4. Đánh giá trên tập dữ liệu mới theo ROC-AUC, PR-AUC và tại 2 ngưỡng xác suất:
   - Ngưỡng mặc định `0.50`
   - Ngưỡng DSS `0.35` (ưu tiên tăng Recall để giảm bỏ sót task trễ)
5. Xuất mô hình (`.joblib`), bảng dự đoán chi tiết, báo cáo JSON/CSV và biểu đồ PNG vào `models/` và `reports/`.
"""

from __future__ import annotations  # Hỗ trợ đánh giá kiểu trả về (type hints) linh hoạt

import json  # Dùng để ghi báo cáo kết quả đánh giá ra file JSON có cấu trúc
from pathlib import Path  # Xử lý đường dẫn tệp tin độc lập hệ điều hành

import joblib  # Thư viện lưu/tải mô hình scikit-learn hiệu năng cao dưới dạng file `.joblib`
import matplotlib.pyplot as plt  # Thư viện vẽ biểu đồ đường cong ROC và độ quan trọng đặc trưng
import pandas as pd  # Thư viện xử lý dữ liệu bảng (DataFrame, Series)
from sklearn.calibration import CalibratedClassifierCV                # Hiệu chỉnh xác suất cho SVM theo chuẩn sklearn mới
from sklearn.ensemble import RandomForestClassifier  # Mô hình phân loại Rừng ngẫu nhiên (phi tuyến)
from sklearn.linear_model import LogisticRegression  # Mô hình Hồi quy Logistic (tuyến tính cơ sở)
from sklearn.metrics import (
    accuracy_score,           # Tỷ lệ dự đoán đúng tổng thể: (TP + TN) / Tổng mẫu
    average_precision_score,  # Diện tích dưới đường cong Precision-Recall (PR-AUC), hữu ích khi nhãn mới lệch (14.9% trễ)
    confusion_matrix,         # Ma trận nhầm lẫn [[TN, FP], [FN, TP]]
    f1_score,                 # Trung bình điều hòa giữa Precision và Recall
    precision_score,          # Độ chính xác cảnh báo trễ: TP / (TP + FP)
    recall_score,             # Độ phủ bắt đúng task trễ: TP / (TP + FN) - chỉ số trọng tâm của DSS
    roc_auc_score,            # Diện tích dưới đường cong ROC (đo khả năng xếp hạng rủi ro mọi ngưỡng)
    roc_curve,                # Tính cặp tọa độ (FPR, TPR) qua các ngưỡng xác suất để vẽ đường ROC
)
from sklearn.model_selection import StratifiedKFold, cross_val_score  # Kiểm định chéo phân tầng k-Fold (DS09)
from sklearn.naive_bayes import GaussianNB                            # Bộ phân loại Naïve Bayes (DS09)
from sklearn.neighbors import KNeighborsClassifier                    # Bộ phân loại Lazy Learner k-NN (DS09)
from sklearn.pipeline import Pipeline  # Gộp nhiều bước tiền xử lý + mô hình thành 1 pipeline thống nhất
from sklearn.preprocessing import StandardScaler  # Chuẩn hóa đặc trưng về trung bình 0, độ lệch chuẩn 1 cho Logistic Regression
from sklearn.svm import SVC                                           # Máy vector hỗ trợ SVM (DS09)
from sklearn.tree import DecisionTreeClassifier                       # Cây quyết định đơn lẻ CART/Gini (DS09)

# Hỗ trợ import cả khi chạy trực tiếp `python src/train_models.py` lẫn chạy dạng module `python -m src.train_models`
try:
    from src.crawl_new_tasks import crawl_tasks_after_cutoff
except ImportError:
    from crawl_new_tasks import crawl_tasks_after_cutoff

# --- ĐỊNH NGHĨA ĐƯỜNG DẪN THƯ MỤC VÀ TỆP DỮ LIỆU ---
BASE_DIR = Path(__file__).resolve().parent.parent                                           # Thư mục gốc project
OLD_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_spark_tasks_sample_600.xlsx"             # Dữ liệu thô tập cũ (600 task)
OLD_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_tasks_dataset.csv"        # Ma trận đặc trưng tập cũ
NEW_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_tasks_after_oct26.csv"                     # Dữ liệu thô tập mới (> 26/10)
NEW_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_new_tasks_after_oct26.csv"  # Ma trận đặc trưng tập mới
MODELS_DIR = BASE_DIR / "models"                                                            # Thư mục lưu file mô hình `.joblib`
REPORTS_DIR = BASE_DIR / "reports"                                                          # Thư mục lưu báo cáo, CSV dự đoán và ảnh

# --- HẰNG SỐ CẤU HÌNH MÔ HÌNH & ĐẶC TRƯNG ---
RANDOM_STATE = 42          # Hạt giống ngẫu nhiên cố định giúp kết quả huấn luyện tái lập giống nhau qua mỗi lần chạy
DEFAULT_THRESHOLD = 0.50   # Ngưỡng phân loại nhị phân mặc định của các thuật toán xác suất
DSS_THRESHOLD = 0.35       # Ngưỡng quyết định hạ thấp cho DSS nhằm tối đa hóa Recall (giảm bỏ sót rủi ro trễ)

# Danh sách 10 từ khóa kỹ thuật trích xuất từ tiêu đề (giống hệt `src/dataprocess.py`)
KEYWORDS = ["fix", "support", "add", "test", "fail", "error", "cleanup", "release", "doc", "sql"]
# Bảng ánh xạ thứ bậc ưu tiên từ cao xuống thấp (giống hệt `src/dataprocess.py`)
PRIORITY_RANK = {"Blocker": 5, "Critical": 4, "Major": 3, "Minor": 2, "Trivial": 1}


def summarize_raw_dataset(df: pd.DataFrame, source_name: str) -> dict[str, object]:
    """Tạo thống kê khoảng thời gian và phân bố nhãn cho một tập dữ liệu thô.

    Args:
        df (pd.DataFrame): Bảng dữ liệu thô chứa tối thiểu các cột `created_at`, `resolved_at`, `is_delayed`.
        source_name (str): Tên tệp nguồn dùng để ghi chú trong báo cáo JSON.

    Returns:
        dict[str, object]: Từ điển gồm số lượng bản ghi, khoảng thời gian min/max của `created_at` và `resolved_at`,
            số lượng và tỷ lệ phần trăm từng nhãn `is_delayed`.
    """
    created = pd.to_datetime(df["created_at"])   # Chuyển cột thời gian tạo về kiểu datetime
    resolved = pd.to_datetime(df["resolved_at"]) # Chuyển cột thời gian đóng về kiểu datetime
    # Tính tỷ lệ phân bố nhãn (0 và 1), làm tròn 4 chữ số thập phân
    ratio = df["is_delayed"].value_counts(normalize=True).round(4).to_dict()
    # Đếm số lượng tuyệt đối từng nhãn
    counts = df["is_delayed"].value_counts().to_dict()
    return {
        "source_file": source_name,
        "num_records": int(len(df)),
        "created_at_min": created.min().strftime("%Y-%m-%d %H:%M:%S"),
        "created_at_max": created.max().strftime("%Y-%m-%d %H:%M:%S"),
        "resolved_at_min": resolved.min().strftime("%Y-%m-%d %H:%M:%S"),
        "resolved_at_max": resolved.max().strftime("%Y-%m-%d %H:%M:%S"),
        # Ép key về `str` và value về `int`/`float` chuẩn Python để `json.dump` không gặp lỗi kiểu NumPy
        "label_counts": {str(k): int(v) for k, v in counts.items()},
        "label_ratio": {str(k): float(v) for k, v in ratio.items()},
    }


def preprocess_raw_tasks(raw_df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Áp dụng cùng pipeline kỹ nghệ đặc trưng như `dataprocess.py` và căn chỉnh đúng cột huấn luyện.

    Args:
        raw_df (pd.DataFrame): DataFrame dữ liệu thô của tập mới (`jira_tasks_after_oct26.csv`).
        feature_columns (list[str]): Danh sách chính xác tên và thứ tự 24 cột đặc trưng của tập huấn luyện.

    Returns:
        tuple[pd.DataFrame, pd.Series]:
            - `X_new`: Ma trận đặc trưng số học có đúng 24 cột khớp `feature_columns`.
            - `y_new`: Chuỗi nhãn thực tế `is_delayed` (0 hoặc 1).
    """
    df = raw_df.copy()  # Tạo bản sao tránh sửa trực tiếp dữ liệu gốc `raw_df`

    # 1. Trích xuất đặc trưng thời gian từ `created_at`
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["created_hour"] = df["created_at"].dt.hour                                # Giờ trong ngày (0..23)
    df["created_dayofweek"] = df["created_at"].dt.dayofweek                      # Thứ trong tuần (0=Thứ 2..6=CN)
    df["is_created_weekend"] = df["created_dayofweek"].isin([5, 6]).astype(int)  # 1 nếu tạo vào cuối tuần

    # 2. Trích xuất đặc trưng văn bản từ `title`
    titles = df["title"].fillna("").astype(str)  # Thay giá trị thiếu (nếu có) bằng chuỗi rỗng trước khi xử lý chuỗi
    df["title_len"] = titles.str.len()           # Số ký tự tiêu đề
    df["title_word_count"] = titles.apply(lambda x: len(x.split()))  # Số từ tách theo khoảng trắng
    lower_titles = titles.str.lower()            # Chuyển thường một lần để tái sử dụng cho 10 từ khóa
    for kw in KEYWORDS:
        # `regex=False` tìm kiếm chuỗi con nguyên văn (nhanh hơn và an toàn hơn biểu thức chính quy)
        df[f"kw_{kw}"] = lower_titles.str.contains(kw, regex=False).astype(int)

    # 3. Tính tải trọng nhân sự (`assignee_workload`) trong tập dữ liệu
    assignees = df["assignee"].fillna("Unassigned")        # Nếu thiếu tên người làm thì gán "Unassigned"
    workload_dict = assignees.value_counts().to_dict()     # Đếm tổng số task của từng người
    df["assignee_workload"] = assignees.map(workload_dict).astype(int)

    # 4. Mã hóa mức ưu tiên (Ordinal) và loại task (One-Hot)
    df["priority_level"] = df["priority"].map(PRIORITY_RANK).fillna(3).astype(int)
    # One-Hot cột `issue_type` với tiền tố `type_` và kiểu số nguyên 0/1
    df = pd.get_dummies(df, columns=["issue_type"], prefix="type", dtype=int)

    # 5. Tách nhãn mục tiêu và căn chỉnh ma trận đặc trưng
    y_new = df["is_delayed"].astype(int)
    # `.reindex(columns=feature_columns, fill_value=0)` đảm bảo:
    # - Thứ tự cột giống hệt tập train
    # - Nếu tập mới thiếu một loại task (VD: không có `type_New Feature`), tự điền 0
    # - Nếu tập mới có loại lạ (VD: `type_Other`), tự động bỏ qua để không lỗi khi `predict_proba`
    X_new = df.reindex(columns=feature_columns, fill_value=0)
    return X_new, y_new


def evaluate_at_threshold(y_true: pd.Series, probs, threshold: float) -> dict[str, object]:
    """Tính các chỉ số phân loại tại một ngưỡng quyết định xác suất.

    Args:
        y_true (pd.Series): Nhãn thực tế (0 = đúng hạn, 1 = trễ hạn).
        probs (array-like): Mảng xác suất dự đoán lớp 1 (trễ hạn) do mô hình trả về, nằm trong [0, 1].
        threshold (float): Ngưỡng cắt xác suất; mẫu có `probs >= threshold` được dự đoán là 1 (trễ hạn).

    Returns:
        dict[str, object]: Từ điển chứa `threshold`, `accuracy`, `precision`, `recall`, `f1`,
            và `confusion_matrix` dạng `[[TN, FP], [FN, TP]]`.
    """
    # Biến xác suất liên tục thành nhãn dự đoán nhị phân 0/1 theo ngưỡng `threshold`
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        # `zero_division=0`: trả về 0.0 thay vì báo cảnh báo nếu mô hình không dự đoán mẫu dương nào
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def save_plots(
    y_test: pd.Series,
    lr_probs,
    rf_probs,
    importances: pd.Series,
    output_dir: Path,
) -> None:
    """Lưu biểu đồ đường cong ROC trên tập dữ liệu mới và top đặc trưng quan trọng.

    Args:
        y_test (pd.Series): Nhãn thực tế của tập kiểm thử mới.
        lr_probs (array-like): Xác suất dự đoán trễ hạn của Logistic Regression trên tập mới.
        rf_probs (array-like): Xác suất dự đoán trễ hạn của Random Forest trên tập mới.
        importances (pd.Series): Chuỗi độ quan trọng đặc trưng (MDI) đã sắp xếp giảm dần theo index tên cột.
        output_dir (Path): Thư mục đích để lưu 2 file ảnh `.png` (`reports/`).
    """
    # Tính tọa độ (False Positive Rate, True Positive Rate) cho đường cong ROC của từng mô hình
    # Giá trị trả về thứ 3 là mảng ngưỡng `_` (không dùng trực tiếp khi vẽ nên đặt là `_`)
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)

    # --- Biểu đồ 1: So sánh đường cong ROC ---
    plt.figure(figsize=(7, 5))  # Khởi tạo khung hình kích thước 7x5 inch
    # Vẽ đường ROC cho Random Forest (nét liền, độ dày 2)
    plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {roc_auc_score(y_test, rf_probs):.3f})", linewidth=2)
    # Vẽ đường ROC cho Logistic Regression (nét đứt `--`, độ dày 2)
    plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {roc_auc_score(y_test, lr_probs):.3f})", linewidth=2, linestyle="--")
    # Vẽ đường chéo tham chiếu của bộ phân loại ngẫu nhiên (AUC = 0.5)
    plt.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    plt.xlabel("False Positive Rate")               # Nhãn trục hoành: Tỷ lệ cảnh báo nhầm
    plt.ylabel("True Positive Rate (Recall)")       # Nhãn trục tung: Tỷ lệ bắt đúng task trễ
    plt.title("ROC Curve on New Jira Tasks (After 2026-10-26)")
    plt.legend(loc="lower right")                   # Đặt hộp chú thích ở góc dưới bên phải
    plt.grid(alpha=0.25)                            # Hiển thị lưới mờ với độ trong suốt 25%
    plt.tight_layout()                              # Tự động căn lề để không bị cắt nhãn
    plt.savefig(output_dir / "roc_comparison.png", dpi=150)  # Xuất ảnh PNG độ phân giải 150 DPI
    plt.close()                                     # Đóng figure giải phóng bộ nhớ RAM

    # --- Biểu đồ 2: Top 10 đặc trưng quan trọng nhất của Random Forest ---
    # Lấy 10 đặc trưng đầu bảng rồi đảo thứ tự tăng dần để cột quan trọng nhất nằm trên cùng khi vẽ `barh`
    top_imp = importances.head(10).sort_values(ascending=True)
    plt.figure(figsize=(8, 5))
    # Vẽ biểu đồ thanh ngang (`barh`), nhân 100 để hiển thị theo đơn vị phần trăm (%)
    plt.barh(top_imp.index, top_imp.values * 100, color="#0284c7")
    plt.xlabel("Feature Importance (%)")
    plt.title("Top 10 Random Forest Feature Importances (Trained on 100% Old Data)")
    plt.grid(axis="x", alpha=0.25)                  # Chỉ kẻ lưới dọc theo trục X để dễ so sánh độ dài thanh
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


def main() -> None:
    """Hàm điều phối toàn bộ quy trình huấn luyện, kiểm thử ngoài thời gian và xuất báo cáo."""
    # Tạo sẵn thư mục lưu mô hình (`models/`) và báo cáo (`reports/`) nếu chưa tồn tại
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Nạp 100% tập dữ liệu mẫu cũ đã tiền xử lý làm tập huấn luyện
    train_df = pd.read_csv(OLD_PROCESSED_PATH)
    X_train = train_df.drop(columns=["is_delayed"])  # Ma trận 24 đặc trưng đầu vào (600 dòng)
    y_train = train_df["is_delayed"].astype(int)     # Vector nhãn mục tiêu (60% = 0, 40% = 1)

    # 2. Nạp tập dữ liệu mới sau ngày 26/10/2026; nếu chưa có file CSV cục bộ thì gọi API cào trực tiếp
    if NEW_RAW_PATH.exists():
        new_raw_df = pd.read_csv(NEW_RAW_PATH)
    else:
        new_raw_df = crawl_tasks_after_cutoff()

    # Tiền xử lý tập mới theo đúng 24 cột và thứ tự của `X_train`
    X_new, y_new = preprocess_raw_tasks(new_raw_df, X_train.columns.tolist())

    # Lưu bản ma trận đặc trưng đã xử lý của tập mới để phục vụ kiểm tra/đối chiếu
    processed_new_df = X_new.copy()
    processed_new_df.insert(3, "is_delayed", y_new)  # Chèn cột nhãn tại vị trí index 3 giống `processed_tasks_dataset.csv`
    NEW_PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed_new_df.to_csv(NEW_PROCESSED_PATH, index=False, encoding="utf-8-sig")

    # 3. Khởi tạo cấu hình 2 mô hình phân loại
    models = {
        # Mô hình 1: Logistic Regression kèm bước chuẩn hóa StandardScaler trong Pipeline
        # - StandardScaler(): đưa các đặc trưng khác thang đo (như body_len ~ hàng nghìn vs kw_* là 0/1) về cùng thang đo
        # - max_iter=1000: tăng số vòng lặp tối đa của bộ tối ưu L-BFGS để đảm bảo hội tụ hoàn toàn
        # - random_state=42: cố định tính ngẫu nhiên
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        # Mô hình 2: Random Forest (mô hình phi tuyến lõi của DSS)
        # - n_estimators=300: xây dựng rừng gồm 300 cây quyết định độc lập rồi bỏ phiếu mềm (Soft Voting)
        # - max_depth=8: giới hạn độ sâu tối đa mỗi cây là 8 tầng để chống học vẹt (overfitting) trên 600 mẫu
        # - random_state=42: cố định tập con bootstrap & thuộc tính chọn ở mỗi nút chia
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            random_state=RANDOM_STATE,
        ),
    }

    # Tổng hợp thông tin metadata (số dòng, khoảng thời gian, tỷ lệ nhãn) của tập train cũ và tập test mới
    old_meta = (
        summarize_raw_dataset(pd.read_excel(OLD_RAW_PATH), OLD_RAW_PATH.name)
        if OLD_RAW_PATH.exists()
        else {"num_records": int(len(train_df))}
    )
    new_meta = summarize_raw_dataset(new_raw_df, NEW_RAW_PATH.name)

    # Từ điển tổng hợp toàn bộ kết quả đánh giá để xuất ra `reports/evaluation_metrics.json`
    results: dict[str, object] = {
        "train_dataset": old_meta,
        "test_new_dataset": new_meta,
        "features_count": int(X_train.shape[1]),
        "models": {},
    }

    # 4. Đánh giá đối chứng đa thuật toán theo giáo trình DS08 & DS09
    # Kết hợp Stratified 5-Fold CV trên 600 mẫu cũ và kiểm thử ngoài thời gian trên 1.026 mẫu mới
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    benchmark_models = {
        "Logistic Regression": models["logistic_regression"],
        "Random Forest": models["random_forest"],
        "Decision Tree (max_depth=6)": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Gaussian Naive Bayes": GaussianNB(),
        "k-NN (k=11)": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=11))]),
        "SVM (RBF Kernel)": Pipeline([("scaler", StandardScaler()), ("clf", CalibratedClassifierCV(SVC(kernel="rbf", random_state=RANDOM_STATE), cv=3))]),
    }

    benchmark_rows: list[dict[str, object]] = []
    cv_stats_core: dict[str, tuple[float, float]] = {}
    for b_name, b_model in benchmark_models.items():
        # Đánh giá Stratified 5-Fold Cross-Validation trên tập mẫu cũ (600 dòng) theo chuẩn DS09
        cv_auc = cross_val_score(b_model, X_train, y_train, cv=cv, scoring="roc_auc")
        b_model.fit(X_train, y_train)
        b_probs = b_model.predict_proba(X_new)[:, 1]
        b_preds_50 = (b_probs >= DEFAULT_THRESHOLD).astype(int)
        b_preds_35 = (b_probs >= DSS_THRESHOLD).astype(int)

        cv_mean = round(float(cv_auc.mean()), 4)
        cv_std = round(float(cv_auc.std()), 4)
        if b_name == "Logistic Regression":
            cv_stats_core["logistic_regression"] = (cv_mean, cv_std)
        elif b_name == "Random Forest":
            cv_stats_core["random_forest"] = (cv_mean, cv_std)

        benchmark_rows.append({
            "model": b_name,
            "cv_5fold_roc_auc_mean": cv_mean,
            "cv_5fold_roc_auc_std": cv_std,
            "new_data_roc_auc": round(float(roc_auc_score(y_new, b_probs)), 4),
            "new_data_pr_auc": round(float(average_precision_score(y_new, b_probs)), 4),
            "new_recall_0_50": round(float(recall_score(y_new, b_preds_50, zero_division=0)), 4),
            "new_recall_0_35": round(float(recall_score(y_new, b_preds_35, zero_division=0)), 4),
            "new_accuracy_0_35": round(float(accuracy_score(y_new, b_preds_35)), 4),
        })

    benchmark_df = pd.DataFrame(benchmark_rows).sort_values(by="new_data_roc_auc", ascending=False)
    benchmark_df.to_csv(REPORTS_DIR / "model_benchmark_cv.csv", index=False, encoding="utf-8-sig")

    # 5. Huấn luyện từng mô hình lõi trên 100% tập cũ và dự đoán trên tập mới
    probs_map: dict[str, object] = {}  # Lưu xác suất dự đoán lớp 1 của từng mô hình để xuất CSV và vẽ đồ thị
    for name, model in models.items():
        model.fit(X_train, y_train)  # Huấn luyện mô hình trên toàn bộ 600 mẫu cũ
        # `predict_proba(X_new)` trả về mảng 2 cột [P(y=0), P(y=1)]; lấy `[:, 1]` là xác suất trễ hạn
        probs = model.predict_proba(X_new)[:, 1]
        probs_map[name] = probs

        # Lưu mô hình đã huấn luyện xuống đĩa dạng `.joblib` để tái sử dụng cho suy luận (inference)
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

        # Tính và lưu đầy đủ các chỉ số đánh giá trên dữ liệu mới kèm điểm 5-fold CV trên tập cũ
        cv_mean, cv_std = cv_stats_core[name]
        results["models"][name] = {
            "cv_5fold_roc_auc_mean": cv_mean,
            "cv_5fold_roc_auc_std": cv_std,
            "new_data_roc_auc": round(float(roc_auc_score(y_new, probs)), 4),
            "new_data_pr_auc": round(float(average_precision_score(y_new, probs)), 4),
            "mean_predicted_prob": round(float(probs.mean()), 4),
            "threshold_0_50": evaluate_at_threshold(y_new, probs, DEFAULT_THRESHOLD),
            "threshold_0_35": evaluate_at_threshold(y_new, probs, DSS_THRESHOLD),
        }

    # 5. Trích xuất độ quan trọng đặc trưng (Mean Decrease in Impurity - MDI) từ Random Forest
    rf_model: RandomForestClassifier = models["random_forest"]
    importances = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    imp_df = importances.reset_index()  # Đưa tên cột đặc trưng từ index thành cột bình thường
    imp_df.columns = ["feature", "importance"]
    imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)  # Quy đổi sang phần trăm (%) làm tròn 2 chữ số
    imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")

    # 6. Xuất bảng dự đoán chi tiết cho từng task mới để đối chiếu thủ công từng ca
    pred_df = new_raw_df[
        ["task_key", "title", "issue_type", "priority", "assignee", "created_at", "duration_days", "is_delayed"]
    ].copy()
    pred_df = pred_df.rename(columns={"is_delayed": "actual_is_delayed"})  # Đổi tên rõ ràng nhãn thực tế
    pred_df["lr_prob"] = probs_map["logistic_regression"].round(4)
    pred_df["lr_pred_0_50"] = (probs_map["logistic_regression"] >= DEFAULT_THRESHOLD).astype(int)
    pred_df["lr_pred_0_35"] = (probs_map["logistic_regression"] >= DSS_THRESHOLD).astype(int)
    pred_df["rf_prob"] = probs_map["random_forest"].round(4)
    pred_df["rf_pred_0_50"] = (probs_map["random_forest"] >= DEFAULT_THRESHOLD).astype(int)
    pred_df["rf_pred_0_35"] = (probs_map["random_forest"] >= DSS_THRESHOLD).astype(int)
    pred_df.to_csv(REPORTS_DIR / "new_data_predictions.csv", index=False, encoding="utf-8-sig")

    # 7. Vẽ biểu đồ ROC và Top 10 Feature Importance lưu vào `reports/`
    save_plots(
        y_test=y_new,
        lr_probs=probs_map["logistic_regression"],
        rf_probs=probs_map["random_forest"],
        importances=importances,
        output_dir=REPORTS_DIR,
    )

    # 8. Ghi file báo cáo JSON (`ensure_ascii=False` giữ nguyên tiếng Việt có dấu, `indent=2` thụt lề dễ đọc)
    with open(REPORTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 9. In tóm tắt kết quả ra màn hình console
    print("=== TẬP HUẤN LUYỆN (100% DỮ LIỆU MẪU CŨ) ===")
    print(f"Số dòng: {len(X_train)} | Số đặc trưng: {X_train.shape[1]} | Tỷ lệ nhãn: {old_meta.get('label_ratio')}")
    if "created_at_min" in old_meta:
        print(f"Thời gian created_at: {old_meta['created_at_min']} -> {old_meta['created_at_max']}")

    print("\n=== TẬP KIỂM THỬ THỰC TẾ (DỮ LIỆU MỚI SAU 26/10/2026) ===")
    print(f"Nguồn: {new_meta['source_file']} | Số dòng: {new_meta['num_records']} | Tỷ lệ nhãn: {new_meta['label_ratio']}")
    print(f"Thời gian created_at: {new_meta['created_at_min']} -> {new_meta['created_at_max']}")

    print("\n=== KẾT QUẢ DỰ ĐOÁN TRÊN DỮ LIỆU MỚI ===")
    for name, metrics in results["models"].items():
        t50 = metrics["threshold_0_50"]
        t35 = metrics["threshold_0_35"]
        print(
            f"- {name}: ROC-AUC={metrics['new_data_roc_auc']:.4f} | PR-AUC={metrics['new_data_pr_auc']:.4f} | "
            f"Mean Prob={metrics['mean_predicted_prob']:.4f}"
        )
        print(
            f"  + Ngưỡng 0.50: Acc={t50['accuracy']:.4f}, Prec={t50['precision']:.4f}, "
            f"Recall={t50['recall']:.4f}, F1={t50['f1']:.4f}, CM={t50['confusion_matrix']}"
        )
        print(
            f"  + Ngưỡng 0.35: Acc={t35['accuracy']:.4f}, Prec={t35['precision']:.4f}, "
            f"Recall={t35['recall']:.4f}, F1={t35['f1']:.4f}, CM={t35['confusion_matrix']}"
        )

    print("\n=== ĐỐI CHỨNG ĐA THUẬT TOÁN (STRATIFIED 5-FOLD CV & TẬP MỚI) ===")
    print(benchmark_df.to_string(index=False))

    print("\n=== TOP 8 ĐẶC TRƯNG QUAN TRỌNG (RANDOM FOREST MDI) ===")
    print(imp_df.head(8).to_string(index=False))
    print(f"\nĐã lưu file dự đoán chi tiết: {REPORTS_DIR / 'new_data_predictions.csv'}")


if __name__ == "__main__":
    # Điểm vào (entry point) khi chạy trực tiếp script từ terminal hoặc Visual Studio
    main()
