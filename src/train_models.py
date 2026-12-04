"""Huấn luyện trên 100% dữ liệu mẫu cũ (60% đúng hạn / 40% trễ hạn) và kiểm thử trên dữ liệu Jira mới sau 26/10/2026."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.crawl_new_tasks import crawl_tasks_after_cutoff
except ImportError:
    from crawl_new_tasks import crawl_tasks_after_cutoff

BASE_DIR = Path(__file__).resolve().parent.parent
OLD_RAW_PATH = BASE_DIR / "data" / "raw" / "github_tasks_dataset.xlsx"
OLD_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_tasks_dataset.csv"
NEW_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_tasks_after_oct26.csv"
NEW_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_new_tasks_after_oct26.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50
DSS_THRESHOLD = 0.35

KEYWORDS = ["fix", "support", "add", "test", "fail", "error", "cleanup", "release", "doc", "sql"]
PRIORITY_RANK = {"Blocker": 5, "Critical": 4, "Major": 3, "Minor": 2, "Trivial": 1}


def summarize_raw_dataset(df: pd.DataFrame, source_name: str) -> dict[str, object]:
    """Tạo thống kê khoảng thời gian và phân bố nhãn cho một tập dữ liệu thô."""
    created = pd.to_datetime(df["created_at"])
    resolved = pd.to_datetime(df["resolved_at"])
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


def preprocess_raw_tasks(raw_df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Áp dụng cùng pipeline kỹ nghệ đặc trưng như dataprocess.py và căn chỉnh đúng cột huấn luyện."""
    df = raw_df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["created_hour"] = df["created_at"].dt.hour
    df["created_dayofweek"] = df["created_at"].dt.dayofweek
    df["is_created_weekend"] = df["created_dayofweek"].isin([5, 6]).astype(int)

    titles = df["title"].fillna("").astype(str)
    df["title_len"] = titles.str.len()
    df["title_word_count"] = titles.apply(lambda x: len(x.split()))
    lower_titles = titles.str.lower()
    for kw in KEYWORDS:
        df[f"kw_{kw}"] = lower_titles.str.contains(kw, regex=False).astype(int)

    workload_dict = df["assignee"].fillna("Unassigned").value_counts().to_dict()
    df["assignee_workload"] = df["assignee"].fillna("Unassigned").map(workload_dict).astype(int)

    df["priority_level"] = df["priority"].map(PRIORITY_RANK).fillna(3).astype(int)
    df = pd.get_dummies(df, columns=["issue_type"], prefix="type", dtype=int)

    y_new = df["is_delayed"].astype(int)
    X_new = df.reindex(columns=feature_columns, fill_value=0)
    return X_new, y_new


def evaluate_at_threshold(y_true: pd.Series, probs, threshold: float) -> dict[str, object]:
    """Tính các chỉ số phân loại tại một ngưỡng quyết định xác suất."""
    preds = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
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
    """Lưu biểu đồ đường cong ROC trên tập dữ liệu mới và top đặc trưng quan trọng."""
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)

    plt.figure(figsize=(7, 5))
    plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {roc_auc_score(y_test, rf_probs):.3f})", linewidth=2)
    plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {roc_auc_score(y_test, lr_probs):.3f})", linewidth=2, linestyle="--")
    plt.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve on New Jira Tasks (After 2026-10-26)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_comparison.png", dpi=150)
    plt.close()

    top_imp = importances.head(10).sort_values(ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(top_imp.index, top_imp.values * 100, color="#0284c7")
    plt.xlabel("Feature Importance (%)")
    plt.title("Top 10 Random Forest Feature Importances (Trained on 100% Old Data)")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(OLD_PROCESSED_PATH)
    X_train = train_df.drop(columns=["is_delayed"])
    y_train = train_df["is_delayed"].astype(int)

    if NEW_RAW_PATH.exists():
        new_raw_df = pd.read_csv(NEW_RAW_PATH)
    else:
        new_raw_df = crawl_tasks_after_cutoff()

    X_new, y_new = preprocess_raw_tasks(new_raw_df, X_train.columns.tolist())
    processed_new_df = X_new.copy()
    processed_new_df.insert(3, "is_delayed", y_new)
    processed_new_df.to_csv(NEW_PROCESSED_PATH, index=False, encoding="utf-8-sig")

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            random_state=RANDOM_STATE,
        ),
    }

    old_meta = (
        summarize_raw_dataset(pd.read_excel(OLD_RAW_PATH), OLD_RAW_PATH.name)
        if OLD_RAW_PATH.exists()
        else {"num_records": int(len(train_df))}
    )
    new_meta = summarize_raw_dataset(new_raw_df, NEW_RAW_PATH.name)

    results: dict[str, object] = {
        "train_dataset": old_meta,
        "test_new_dataset": new_meta,
        "features_count": int(X_train.shape[1]),
        "models": {},
    }

    probs_map: dict[str, object] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_new)[:, 1]
        probs_map[name] = probs

        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        results["models"][name] = {
            "new_data_roc_auc": round(float(roc_auc_score(y_new, probs)), 4),
            "new_data_pr_auc": round(float(average_precision_score(y_new, probs)), 4),
            "mean_predicted_prob": round(float(probs.mean()), 4),
            "threshold_0_50": evaluate_at_threshold(y_new, probs, DEFAULT_THRESHOLD),
            "threshold_0_35": evaluate_at_threshold(y_new, probs, DSS_THRESHOLD),
        }

    rf_model: RandomForestClassifier = models["random_forest"]
    importances = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    imp_df = importances.reset_index()
    imp_df.columns = ["feature", "importance"]
    imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)
    imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")

    pred_df = new_raw_df[["task_key", "title", "issue_type", "priority", "assignee", "created_at", "duration_days", "is_delayed"]].copy()
    pred_df = pred_df.rename(columns={"is_delayed": "actual_is_delayed"})
    pred_df["lr_prob"] = probs_map["logistic_regression"].round(4)
    pred_df["lr_pred_0_50"] = (probs_map["logistic_regression"] >= DEFAULT_THRESHOLD).astype(int)
    pred_df["lr_pred_0_35"] = (probs_map["logistic_regression"] >= DSS_THRESHOLD).astype(int)
    pred_df["rf_prob"] = probs_map["random_forest"].round(4)
    pred_df["rf_pred_0_50"] = (probs_map["random_forest"] >= DEFAULT_THRESHOLD).astype(int)
    pred_df["rf_pred_0_35"] = (probs_map["random_forest"] >= DSS_THRESHOLD).astype(int)
    pred_df.to_csv(REPORTS_DIR / "new_data_predictions.csv", index=False, encoding="utf-8-sig")

    save_plots(
        y_test=y_new,
        lr_probs=probs_map["logistic_regression"],
        rf_probs=probs_map["random_forest"],
        importances=importances,
        output_dir=REPORTS_DIR,
    )

    with open(REPORTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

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

    print("\n=== TOP 8 ĐẶC TRƯNG QUAN TRỌNG (RANDOM FOREST MDI) ===")
    print(imp_df.head(8).to_string(index=False))
    print(f"\nĐã lưu file dự đoán chi tiết: {REPORTS_DIR / 'new_data_predictions.csv'}")


if __name__ == "__main__":
    main()
