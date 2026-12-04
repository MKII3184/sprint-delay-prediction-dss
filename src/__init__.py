"""Gói mã nguồn `src` cho Hệ thống Hỗ trợ Ra quyết định (DSS) dự báo trễ hạn Sprint.

Bao gồm 6 module chính:
- `crawl_tasks.py`: Thu thập 600 task mới nhất từ Apache Spark Jira REST API.
- `crawl_new_tasks.py`: Thu thập các task phát sinh sau ngày 26/10/2026 để kiểm thử ngoài thời gian.
- `dataprocess.py`: Tiền xử lý và kỹ nghệ đặc trưng (Feature Engineering) từ dữ liệu thô.
- `eda.py`: Phân tích mô tả (Mean, Median, IQR, Skewness, Heatmap) và phát hiện ngoại lai (1.5*IQR, Z-score).
- `train_models.py`: Huấn luyện Logistic Regression & Random Forest trên 100% tập mẫu cũ và đánh giá trên tập mới.
- `dashboard.py`: Ứng dụng Flask Web Dashboard tương tác hỗ trợ PM điều phối Sprint & mô phỏng What-If.
"""
