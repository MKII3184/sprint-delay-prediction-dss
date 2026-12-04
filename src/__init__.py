"""Gói mã nguồn `src` cho Hệ thống Hỗ trợ Ra quyết định (DSS) dự báo trễ hạn Sprint.

Bao gồm 4 module chính:
- `crawl_tasks.py`: Thu thập 600 task mới nhất từ Apache Spark Jira REST API.
- `crawl_new_tasks.py`: Thu thập các task phát sinh sau ngày 26/10/2026 để kiểm thử ngoài thời gian.
- `dataprocess.py`: Tiền xử lý và kỹ nghệ đặc trưng (Feature Engineering) từ dữ liệu thô.
- `train_models.py`: Huấn luyện Logistic Regression & Random Forest trên 100% tập mẫu cũ và đánh giá trên tập mới.
"""
