"""Phân tích dữ liệu khám phá (EDA), thống kê mô tả và phát hiện ngoại lai (Outlier Analysis).

Bám sát giáo trình:
- `DS07-DM04-DescriptiveAnalysis-NoBA.ppt`: Xu hướng trung tâm (Mean, Median), độ phân tán
  (Std, Quartiles Q1/Q3, IQR), độ lệch (Skewness, Kurtosis), Histogram, Boxplot, Bar Chart, Scatter/Correlation.
- `DM08-Outlier.ppt`: Phát hiện điểm ngoại lai theo quy tắc Boxplot (`1.5 * IQR`) và phương pháp
  thống kê Z-score (`|z| > 3` theo giả định phân phối chuẩn).
- `DS04-DM03-DataPreProcess.ppt`: Kiểm tra chất lượng dữ liệu (missing values, duplicates, tương quan).

Đầu ra lưu vào thư mục `reports/`:
- `eda_summary.csv`: Bảng thống kê mô tả chi tiết cho tập cũ (600) và tập mới (1.026).
- `eda_outliers.csv`: Thống kê số lượng và tỷ lệ ngoại lai theo quy tắc 1.5*IQR và |Z| > 3.
- `eda_correlation_with_target.csv`: Hệ số tương quan Pearson của từng đặc trưng với biến mục tiêu `is_delayed`.
- `eda_distribution_boxplot.png`: Biểu đồ Histogram & Boxplot của `duration_days` và `body_len`.
- `eda_correlation_heatmap.png`: Bản đồ nhiệt ma trận tương quan các đặc trưng số học chính.
- `eda_delay_by_category.png`: Biểu đồ tỷ lệ trễ hạn theo `issue_type` và `priority`.
"""

from __future__ import annotations  # Hỗ trợ cú pháp type hints hiện đại

from pathlib import Path  # Xử lý đường dẫn tệp đa nền tảng

import matplotlib.pyplot as plt  # Thư viện vẽ biểu đồ Histogram, Boxplot, Bar Chart và Heatmap
import numpy as np  # Thư viện tính toán mảng số học phục vụ vẽ trục và heatmap
import pandas as pd  # Thư viện đọc Excel/CSV và tính các chỉ số thống kê mô tả

# Xác định đường dẫn gốc project (lùi 2 cấp từ `src/eda.py`)
BASE_DIR = Path(__file__).resolve().parent.parent
OLD_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_spark_tasks_sample_600.xlsx"       # Tập dữ liệu mẫu cũ (600 task)
NEW_RAW_PATH = BASE_DIR / "data" / "raw" / "jira_tasks_after_oct26.csv"              # Tập kiểm thử mới (1.026 task)
OLD_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_tasks_dataset.csv" # Ma trận đặc trưng đã xử lý (600 x 25)
REPORTS_DIR = BASE_DIR / "reports"                                                   # Thư mục lưu bảng và ảnh EDA

# Các cột số học gốc cần kiểm tra phân phối và ngoại lai
RAW_NUMERIC_COLS = ["duration_days", "body_len", "num_comments", "num_components"]


def compute_descriptive_and_outliers(df: pd.DataFrame, dataset_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tính bảng thống kê mô tả (DS07) và thống kê ngoại lai (DM08) cho một DataFrame thô.

    Args:
        df (pd.DataFrame): Bảng dữ liệu thô chứa các cột số trong `RAW_NUMERIC_COLS`, cộng `title` và `assignee`.
        dataset_label (str): Tên định danh tập dữ liệu (VD: "old_sample_600" hoặc "new_after_oct26").

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - `summary_df`: Bảng thống kê Mean, Std, Min, Q1, Median, Q3, IQR, Max, Skewness, Kurtosis.
            - `outlier_df`: Bảng thống kê ngưỡng Tukey (`1.5 * IQR`) và Z-score (`|z| > 3`).
    """
    work_df = df.copy()  # Tạo bản sao tránh sửa bảng gốc
    # Tạo thêm 2 biến dẫn xuất ngay khi phân tích mô tả để đánh giá độ dài tiêu đề và tải trọng người làm
    work_df["title_len"] = work_df["title"].fillna("").astype(str).str.len()
    workload_map = work_df["assignee"].fillna("Unassigned").value_counts().to_dict()
    work_df["assignee_workload"] = work_df["assignee"].fillna("Unassigned").map(workload_map)

    cols_to_analyze = RAW_NUMERIC_COLS + ["title_len", "assignee_workload"]
    summary_rows: list[dict[str, object]] = []
    outlier_rows: list[dict[str, object]] = []

    for col in cols_to_analyze:
        series = pd.to_numeric(work_df[col], errors="coerce").dropna()  # Ép kiểu số và loại NaN nếu có
        q1 = float(series.quantile(0.25))     # Tứ phân vị thứ nhất (25th percentile)
        median = float(series.quantile(0.50)) # Trung vị (50th percentile)
        q3 = float(series.quantile(0.75))     # Tứ phân vị thứ ba (75th percentile)
        iqr = q3 - q1                         # Khoảng tứ phân vị (Inter-Quartile Range = Q3 - Q1)
        mean_val = float(series.mean())       # Trung bình cộng
        std_val = float(series.std(ddof=1))   # Độ lệch chuẩn mẫu (`ddof=1` chia cho n - 1)

        summary_rows.append({
            "dataset": dataset_label,
            "feature": col,
            "count": int(len(series)),
            "missing": int(work_df[col].isna().sum()),
            "mean": round(mean_val, 3),
            "std": round(std_val, 3),
            "min": round(float(series.min()), 3),
            "q1_25pct": round(q1, 3),
            "median_50pct": round(median, 3),
            "q3_75pct": round(q3, 3),
            "iqr": round(iqr, 3),
            "max": round(float(series.max()), 3),
            "skewness": round(float(series.skew()), 3),     # Hệ số bất đối xứng (> 0 là lệch phải)
            "kurtosis": round(float(series.kurtosis()), 3), # Độ nhọn phân phối (excess kurtosis)
        })

        # Quy tắc Boxplot / Tukey Fence (DS07 slide 24): ngoại lai nằm ngoài [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        iqr_outliers = int(((series < lower_fence) | (series > upper_fence)).sum())

        # Quy tắc Z-score (DM08 slide 16): |x - mean| / std > 3 (chỉ tính nếu std > 0)
        if std_val > 0:
            z_scores = (series - mean_val) / std_val
            z_outliers = int((z_scores.abs() > 3.0).sum())
        else:
            z_outliers = 0

        outlier_rows.append({
            "dataset": dataset_label,
            "feature": col,
            "iqr_lower_fence": round(lower_fence, 3),
            "iqr_upper_fence": round(upper_fence, 3),
            "iqr_outlier_count": iqr_outliers,
            "iqr_outlier_pct": round(iqr_outliers / len(series) * 100, 2),
            "zscore_gt3_count": z_outliers,
            "zscore_gt3_pct": round(z_outliers / len(series) * 100, 2),
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(outlier_rows)


def plot_distribution_and_boxplots(old_df: pd.DataFrame, output_path: Path) -> None:
    """Vẽ Histogram và Boxplot cho 2 biến lệch mạnh nhất (`duration_days` và `body_len`) trên tập mẫu cũ.

    Args:
        old_df (pd.DataFrame): Dữ liệu thô 600 task mẫu cũ.
        output_path (Path): Đường dẫn file ảnh PNG đầu ra.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))  # Lưới 2 hàng x 2 cột (trên: Histogram, dưới: Boxplot)

    # --- Hàng 1, Cột 1: Histogram của `duration_days` ---
    dur = old_df["duration_days"]
    axes[0, 0].hist(dur, bins=30, color="#0284c7", edgecolor="white", alpha=0.85)
    # Vẽ đường đứng màu đỏ đánh dấu ngưỡng trễ hạn nghiệp vụ (5 ngày)
    axes[0, 0].axvline(5.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Ngưỡng trễ (5 ngày)")
    axes[0, 0].axvline(dur.median(), color="#f59e0b", linestyle="-.", linewidth=1.6, label=f"Median = {dur.median():.2f}d")
    axes[0, 0].set_title("Phân bố thời gian xử lý (duration_days)")
    axes[0, 0].set_xlabel("Số ngày xử lý")
    axes[0, 0].set_ylabel("Số lượng task")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    # --- Hàng 1, Cột 2: Histogram của `body_len` ---
    blen = old_df["body_len"]
    axes[0, 1].hist(blen, bins=30, color="#0ea5e9", edgecolor="white", alpha=0.85)
    axes[0, 1].axvline(blen.median(), color="#f59e0b", linestyle="-.", linewidth=1.6, label=f"Median = {blen.median():.0f} ký tự")
    axes[0, 1].set_title("Phân bố độ dài mô tả (body_len)")
    axes[0, 1].set_xlabel("Số ký tự mô tả")
    axes[0, 1].set_ylabel("Số lượng task")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    # --- Hàng 2, Cột 1: Boxplot ngang của `duration_days` (hiển thị outlier > 1.5*IQR) ---
    axes[1, 0].boxplot(dur, orientation="horizontal", patch_artist=True, boxprops={"facecolor": "#bae6fd", "color": "#0369a1"})
    axes[1, 0].set_title("Boxplot duration_days (Nhận diện Outlier > 1.5×IQR)")
    axes[1, 0].set_xlabel("Số ngày xử lý")
    axes[1, 0].grid(axis="x", alpha=0.25)

    # --- Hàng 2, Cột 2: Boxplot ngang của `body_len` ---
    axes[1, 1].boxplot(blen, orientation="horizontal", patch_artist=True, boxprops={"facecolor": "#bae6fd", "color": "#0369a1"})
    axes[1, 1].set_title("Boxplot body_len (Nhận diện Outlier > 1.5×IQR)")
    axes[1, 1].set_xlabel("Số ký tự mô tả")
    axes[1, 1].grid(axis="x", alpha=0.25)

    fig.suptitle("Phân Tích Mô Tả & Ngoại Lai Tập Mẫu Huấn Luyện (n = 600)", fontsize=13, fontweight="bold")
    plt.tight_layout()  # Tự động điều chỉnh khoảng cách giữa các ô biểu đồ tránh chồng chữ
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(processed_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Tính tương quan Pearson và vẽ Heatmap cho các đặc trưng số học chính + biến mục tiêu `is_delayed`.

    Args:
        processed_df (pd.DataFrame): Bảng ma trận đặc trưng đã xử lý (`processed_tasks_dataset.csv`).
        output_path (Path): Đường dẫn lưu ảnh Heatmap PNG.

    Returns:
        pd.DataFrame: Bảng hệ số tương quan của tất cả đặc trưng với `is_delayed`, sắp xếp giảm dần theo |r|.
    """
    # Tính hệ số tương quan Pearson của mọi cột với nhãn mục tiêu `is_delayed`
    target_corr = (
        processed_df.corr(numeric_only=True)["is_delayed"]
        .drop(labels=["is_delayed"])
        .to_frame(name="pearson_r")
    )
    target_corr["abs_r"] = target_corr["pearson_r"].abs()
    target_corr = target_corr.sort_values(by="abs_r", ascending=False).round(4)

    # Chọn 10 cột tiêu biểu nhất (8 cột tương quan mạnh nhất với `is_delayed` + `assignee_workload` + `is_delayed`)
    selected_cols = list(dict.fromkeys(["is_delayed", "assignee_workload", "body_len", "title_len", "priority_level"] + target_corr.head(6).index.tolist()))
    corr_matrix = processed_df[selected_cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    # Dùng bảng màu phân kỳ `coolwarm` trong khoảng [-1, 1] để phân biệt tương quan âm (xanh) và dương (đỏ)
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Hệ số tương quan Pearson (r)")

    labels = corr_matrix.columns.tolist()
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    # Ghi giá trị số cụ thể vào từng ô của ma trận
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_matrix.values[i, j]
            text_color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title("Ma Trận Tương Quan Pearson Các Đặc Trưng Chính (n = 600)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    return target_corr.reset_index().rename(columns={"index": "feature"})


def plot_delay_by_category(old_df: pd.DataFrame, output_path: Path) -> None:
    """Vẽ biểu đồ cột so sánh tỷ lệ trễ hạn theo `issue_type` và `priority` (DS07).

    Args:
        old_df (pd.DataFrame): Bảng dữ liệu thô 600 task mẫu cũ.
        output_path (Path): Đường dẫn lưu ảnh PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # --- Cột trái: Tỷ lệ trễ hạn theo loại task (`issue_type`) ---
    type_rate = (old_df.groupby("issue_type")["is_delayed"].mean() * 100).sort_values(ascending=False)
    bars1 = axes[0].bar(type_rate.index, type_rate.values, color="#0284c7", alpha=0.9)
    axes[0].set_title("Tỷ lệ trễ hạn theo Loại Task (issue_type)")
    axes[0].set_ylabel("Tỷ lệ trễ hạn (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(axis="y", alpha=0.25)
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9)

    # --- Cột phải: Tỷ lệ trễ hạn theo độ ưu tiên (`priority`) ---
    prio_order = ["Blocker", "Critical", "Major", "Minor", "Trivial"]
    prio_rate = (old_df.groupby("priority")["is_delayed"].mean() * 100).reindex(prio_order).dropna()
    bars2 = axes[1].bar(prio_rate.index, prio_rate.values, color="#0369a1", alpha=0.9)
    axes[1].set_title("Tỷ lệ trễ hạn theo Độ Ưu Tiên (priority)")
    axes[1].set_ylabel("Tỷ lệ trễ hạn (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", alpha=0.25)
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9)

    fig.suptitle("Phân Tích Mô Tả Tỷ Lệ Trễ Hạn Theo Nhóm Thuộc Tính (n = 600)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Chạy toàn bộ quy trình EDA: kiểm tra chất lượng dữ liệu, thống kê mô tả, ngoại lai và vẽ biểu đồ."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)  # Đảm bảo thư mục `reports/` tồn tại

    old_df = pd.read_excel(OLD_RAW_PATH)
    processed_df = pd.read_csv(OLD_PROCESSED_PATH)

    # Tính thống kê mô tả & ngoại lai cho tập mẫu cũ (600 task)
    old_summary, old_outliers = compute_descriptive_and_outliers(old_df, "old_sample_600")
    summaries = [old_summary]
    outliers = [old_outliers]

    # Nếu đã có tập dữ liệu mới (> 26/10), tính thêm để đối chiếu Data Drift giữa hai giai đoạn
    if NEW_RAW_PATH.exists():
        new_df = pd.read_csv(NEW_RAW_PATH)
        new_summary, new_outliers = compute_descriptive_and_outliers(new_df, "new_after_oct26")
        summaries.append(new_summary)
        outliers.append(new_outliers)

    summary_all = pd.concat(summaries, ignore_index=True)
    outliers_all = pd.concat(outliers, ignore_index=True)

    # Lưu 2 bảng thống kê ra CSV
    summary_all.to_csv(REPORTS_DIR / "eda_summary.csv", index=False, encoding="utf-8-sig")
    outliers_all.to_csv(REPORTS_DIR / "eda_outliers.csv", index=False, encoding="utf-8-sig")

    # Sinh 3 biểu đồ EDA và bảng tương quan với `is_delayed`
    plot_distribution_and_boxplots(old_df, REPORTS_DIR / "eda_distribution_boxplot.png")
    corr_df = plot_correlation_heatmap(processed_df, REPORTS_DIR / "eda_correlation_heatmap.png")
    corr_df.to_csv(REPORTS_DIR / "eda_correlation_with_target.csv", index=False, encoding="utf-8-sig")
    plot_delay_by_category(old_df, REPORTS_DIR / "eda_delay_by_category.png")

    print("=== KIỂM TRA CHẤT LƯỢNG DỮ LIỆU TẬP MẪU CŨ ===")
    print(f"Số dòng: {len(old_df)} | Trùng task_key: {old_df['task_key'].duplicated().sum()} | Tổng giá trị null: {int(old_df.isna().sum().sum())}")
    print("\n=== THỐNG KÊ MÔ TẢ & NGOẠI LAI (TẬP MẪU CŨ) ===")
    print(old_summary[["feature", "mean", "median_50pct", "iqr", "skewness", "max"]].to_string(index=False))
    print("\n=== PHÁT HIỆN NGOẠI LAI (1.5*IQR & |Z| > 3) ===")
    print(old_outliers[["feature", "iqr_outlier_count", "iqr_outlier_pct", "zscore_gt3_count"]].to_string(index=False))
    print("\n=== TOP 8 ĐẶC TRƯNG TƯƠNG QUAN VỚI IS_DELAYED ===")
    print(corr_df.head(8).to_string(index=False))
    print(f"\nĐã lưu toàn bộ bảng & biểu đồ EDA vào: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
