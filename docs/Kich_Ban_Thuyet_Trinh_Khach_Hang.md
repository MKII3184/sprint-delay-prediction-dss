# Kịch Bản Thuyết Trình & Live Demo Với Khách Hàng

> **Bối cảnh buổi trình bày:** Bạn đang đóng vai **Trưởng nhóm Giải pháp Khoa học Dữ liệu (Data Science Lead)** trình bày giải pháp **Hệ thống Hỗ trợ Ra quyết định (DSS) Dự báo Nguy cơ Trễ hạn Sprint & Điều phối Nguồn lực** cho khách hàng (**Giám đốc Kỹ thuật / Delivery Director / Project Manager** của doanh nghiệp phát triển phần mềm dùng Jira).
>
> **Thời lượng dự kiến:** 10–12 phút (6 phút slide + 3 phút Live Demo Dashboard + 2–3 phút Q&A).

---

## Phần 1: Mở đầu & Chốt vấn đề (Slides 1 – 2 | ~1.5 phút)

### Slide 1 — Trang bìa
> *"Kính chào anh/chị Ban Giám Đốc và các anh/chị Quản lý Dự án. Trong các dự án Agile chạy theo chu kỳ Sprint 1–2 tuần, có một tình huống chúng ta gặp rất thường xuyên: đến ngày gần cuối Sprint mới phát hiện một vài task cốt lõi bị nghẽn, kéo theo vỡ tiến độ cả đợt phát hành và ảnh hưởng cam kết với khách hàng.*
>
> *Hôm nay, nhóm em xin giới thiệu giải pháp **DSS Dự báo Nguy cơ Trễ hạn Sprint & Điều phối Nguồn lực**. Hệ thống được xây dựng bài bản theo quy trình **Zero Data Leakage** trên **600 task thực tế từ Jira** (`24/07/2026 – 26/10/2026`, chia **80% Train = 480 / 20% Test = 120** đạt **ROC-AUC 0.791**), sau đó tiếp tục kiểm chứng trên **1.026 task thực tế phát sinh mới** với chỉ số **ROC-AUC đạt 0.838 – 0.866**."*

### Slide 2 — Bản chất bài toán ra quyết định bán cấu trúc
> *"Tại sao việc dự báo trễ hạn không thể chỉ dựa vào cảm tính hay một công thức cứng nhắc? Bởi đây là bài toán ra quyết định bán cấu trúc gồm 3 nút thắt:*
> 1. *Quản lý cần nhìn thấy nguy cơ **ngay khi lập kế hoạch Sprint hoặc giữa chu kỳ**, chứ không phải chờ cuối Sprint mới tổng kết.*
> 2. *Task dễ trễ thường đến từ **đặc tả yêu cầu dài, liên quan nhiều module phức tạp** hoặc được giao cho nhân sự **chưa quen thuộc hệ thống lõi**.*
> 3. *Mục tiêu của hệ thống không phải thay thế anh/chị PM, mà là đưa ra **cảnh báo sớm** để PM kịp ghép đôi Core Maintainer hoặc san sẻ phạm vi. Chúng em chuẩn hóa định nghĩa trễ hạn theo ngưỡng Agile: task mất **trên 5 ngày làm việc** để hoàn tất được gắn nhãn `1` (Trễ hạn)."*

---

## Phần 2: Dữ liệu & Đường ống chống rò rỉ thông tin (Slides 3 – 6 | ~1.5 phút)

### Slide 3 & 4 — Dữ liệu thô Jira & 5 bước xử lý
> *"Để giải pháp chạy được trong thực tế tại doanh nghiệp của anh/chị, nguyên tắc sống còn là **tuyệt đối không gian lận dữ liệu tương lai**.*
> *Trên dữ liệu Jira thô (600 task mẫu, tỷ lệ 60% đúng hạn / 40% trễ hạn), chúng em lọc bỏ các Sub-task phân mảnh và đi qua 5 bước tự động:*
> - ***Bước 1 (Khử rò rỉ):** Loại bỏ hoàn toàn ngày đóng task (`resolved_at`) và tổng số ngày làm (`duration_days`) khỏi tập đầu vào.*
> - ***Bước 2–5:** Trích xuất giờ tạo, thứ/cuối tuần (`is_created_weekend`), quét 10 từ khóa kỹ thuật bằng biên từ regex chính xác (`\bfix`, `\badd`, `\bdoc`...), học từ điển **tần suất đảm nhận việc (`workload_map`) chỉ từ 80% tập Train** rồi ánh xạ sang Test, và mã hóa toàn bộ về **ma trận 24 đặc trưng số học 100%**."*

### Slide 5 & 6 — Ma trận chuẩn hóa & Giá trị nghiệp vụ
> *"Như anh/chị thấy ở Slide 5–6, dữ liệu đầu vào hoàn toàn sạch (`0` giá trị khuyết thiếu) và chia thành 3 nhóm trực quan mà PM nào cũng hiểu được: **Tần suất & Lịch biểu**, **Độ chi tiết & Phức tạp yêu cầu**, và **Ngữ nghĩa & Mức độ ưu tiên**. Trong đó `num_comments` đóng vai trò biến đại diện (proxy) cho trao đổi kỹ thuật giữa Sprint."*

---

## Phần 3: Lựa chọn mô hình & Tư duy kinh doanh phía sau (Slides 7 – 11 | ~2 phút)

### Slide 7 & 8 — Tại sao dùng cả Logistic Regression & Random Forest?
> *"Chúng em không dùng một mô hình hộp đen duy nhất. Cả hai mô hình đều được huấn luyện trên **80% tập mẫu (`480` task)** và kiểm thử trước trên **20% tập giữ lại (`120` task)**:*
> - ***Hồi quy Logistic (Baseline):** Giải thích rõ chiều tác động tuyến tính dựa trên hàm Sigmoid và Log-Loss — đạt **AUC 0.784** trên 20% test nội bộ và **0.866** trên tập thực tế mới.*
> - ***Random Forest (Mô hình lõi DSS):** Tổng hợp bỏ phiếu mềm (Soft Voting) từ 300 cây quyết định dùng **Chỉ số bất thuần Gini (Gini Impurity)** và **Bootstrap (~63.2% mẫu duy nhất/cây)** giúp giảm quá khớp — đạt **AUC 0.791** trên 20% test nội bộ và **0.838** trên 1.026 task thực tế mới."*

### Slide 9 — Yếu tố nào chi phối mạnh nhất? (XAI)
> *"Khách hàng thường hỏi: 'Vì sao AI lại cảnh báo task này trễ?'. Từ phân tích độ quan trọng đặc trưng (MDI) của Random Forest trên 80% Train, Top 4 biến quan trọng nhất là:*
> 1. ***Tần suất đảm nhận việc (`assignee_workload`): `18.85%`** *(tương quan âm `r = -0.283`: trong dự án mã nguồn mở Apache Spark, các Core Maintainer quen luồng xử lý rất nhiều task nên tỷ lệ trễ thấp hơn hẳn người mới/nhận ít task).*
> 2. ***Độ dài phần mô tả yêu cầu (`body_len`): `14.89%`** *(tương quan dương `r = +0.155`: mô tả càng dài cho thấy bài toán càng nhiều chi tiết phức tạp/trường hợp biên, dễ kéo dài thời gian xử lý).*
> 3. ***Độ dài tiêu đề (`title_len`): `11.57%`***
> 4. ***Giờ khởi tạo task (`created_hour`): `9.63%`** *(cùng `title_word_count` `8.25%` và `priority_level` `7.99%`)*
> *Đây là phát hiện rất giá trị cho PM: task mô tả dài, độ phức tạp cao nhưng lại giao cho nhân sự ít kinh nghiệm hệ thống sẽ có xác suất trễ cao — cần ghép đôi (pair) với Core Maintainer ngay."*

### Slide 10 & 11 — Tại sao chọn ngưỡng `0.35` thay vì `0.50`?
> *"Đây là điểm quan trọng nhất về mặt bài toán kinh doanh cho doanh nghiệp của anh/chị:*
> - *Nếu bỏ sót 1 task trễ thực tế (**False Negative**), cả Sprint có nguy cơ vỡ tiến độ và trễ cam kết với đối tác — **thiệt hại rất lớn**.*
> - *Ngược lại, nếu mô hình cảnh báo nhầm 1 task (**False Positive**), PM chỉ mất **2–3 phút hỏi thăm tình hình trong buổi Daily Standup** — **chi phí rất nhỏ**.*
>
> *Vì vậy, thay vì giữ ngưỡng mặc định `0.50`, chúng em hạ ngưỡng cảnh báo xuống **`0.35`**:*
> - *Trên **20% Test nội bộ (`120` task)**: Recall của Random Forest tăng từ **`64.6%` lên `85.4%`**.*
> - *Trên **1.026 task thực tế mới**: Recall tăng từ **`43.1%` lên `84.3%`** (bắt được **`129/153`** ca trễ, chỉ sót `24` ca; các ca bắt được có thời gian trễ trung bình `11.7` ngày), đồng thời tách rõ 3 cấp độ hành động: **Cấp độ 1 • Khẩn cấp (`189`)**, **Cấp độ 2 • Cân nhắc (`160`)**, **Cấp độ 3 • An toàn (`677`)**."*

---

## Phần 4: Kiểm chứng 2 bước & Live Demo Dashboard (Slides 12 – 14 | ~4 phút)

### Slide 12 & 13 — Quy trình kiểm chứng 2 bước & Lộ trình mở rộng
> *"Để chứng minh mô hình không học vẹt và chạy tốt ngoài thực tế, chúng em kiểm thử qua 2 bước:*
> 1. ***Bước 1 (20% Test nội bộ — 120 task):** Random Forest đạt **ROC-AUC 0.791**, **Recall@0.35 = 85.4%**.*
> 2. ***Bước 2 (1.026 task thực tế mới từ 26/10 đến 04/12/2026):** Giai đoạn này tỷ lệ trễ thực tế chỉ còn **14.9%**, nhưng **Logistic Regression đạt AUC 0.866** còn **Random Forest đạt AUC 0.838, Recall@0.35 = 84.3%** (`129/153` ca trễ), lọc ra `34.0%` tổng số task (`349/1.026`) để PM rà soát trọng điểm trong Standup."*

### Slide 14 — Kịch bản Live Demo Dashboard (Thao tác trực tiếp cho khách hàng xem)
Chuyển sang cửa sổ trình duyệt đang mở **`http://127.0.0.1:8501`** (chạy bằng lệnh `python src/dashboard.py`):

1. **Bước 1 — Demo điều chỉnh khẩu vị rủi ro (Tab 1: Điều Phối Tiến Độ Sprint):**
   - Chỉ vào **thanh trượt Ngưỡng cảnh báo** đang ở `0.35`: *"Hiện ở ngưỡng `0.35`, hệ thống lọc ra `349` task cần chú ý (`34.0%` tổng số task), bắt được **`84.3%` (`129/153`)** task trễ thực tế và chỉ sót `24` ca."*
   - Bấm thử nút **`0.50 (Mặc định)`**: *"Nếu giữ ngưỡng mặc định `0.50`, Recall tụt xuống chỉ còn `43.1%`, bỏ sót tới `87` ca trễ."*
   - Bấm lại **`0.35 (DSS Khuyến nghị)`** để khôi phục.
2. **Bước 2 — Demo lọc việc cho buổi Daily Standup (Tab 1):**
   - Bấm trực tiếp vào thẻ **Cấp độ 1 • Khẩn cấp (`189` task)**: *"Hệ thống tự tách 349 cảnh báo thành `189` ca Cấp độ 1 (task `Blocker`/`Critical`, `≥2` module hoặc mô tả dài `≥1.200` ký tự) và `160` ca Cấp độ 2 (task thường/nhỏ). Mỗi sáng, Scrum Master chỉ cần bấm vào thẻ Cấp độ 1 để ưu tiên ghép đôi Senior."*
3. **Bước 3 — Demo Mô phỏng What-If (Tab 2: Mô Phỏng What-If Live AI):**
   - Bấm vào 1 dòng task rủi ro cao trong bảng (hoặc giữ preset mặc định: Random Forest `43.4%` — Cấp độ 1).
   - Bấm nút **"Áp dụng ghép đôi Senior & tách 1 module"**: *"Hệ thống gọi trực tiếp mô hình `.joblib` qua `/api/simulate`, mô phỏng việc ghép cho Core Maintainer quen hệ thống (`workload = 25`) và tách phạm vi về `1` module — ngay lập tức xác suất trễ của Random Forest giảm từ `43.4%` xuống `25.2%` (`-18.2%`), chuyển task về trạng thái **Cấp độ 3 • An toàn**."*
4. **Bước 4 — Chốt giá trị & Lộ trình tích hợp (Tab 3 + Slide 12):**
   - Mở nhanh Tab 3 cho khách hàng thấy bảng **Phân tích Mô tả (EDA)**, biểu đồ **MDI**, và bảng so sánh đối chứng **20% Test nội bộ vs 1.026 Task thực tế mới**.
   - Chốt: *"Hiện tại giải pháp đã chạy hoàn chỉnh dưới dạng Flask Dashboard kết nối trực tiếp mô hình AI; ở giai đoạn Production (Slide 12), kiến trúc này có thể mở rộng thêm Jira Webhook để tự động chấm điểm khi có ticket mới, còn quyền phê duyệt điều phối cuối cùng luôn thuộc về anh/chị PM."*

---

## Phần 5: Bộ Câu Hỏi Phản Biện (Q&A Khách Hàng & Giảng Viên)

1. **Khách hàng hỏi: *"Nếu Accuracy trên tập mới là 76.2% (220 cảnh báo nhầm FP), liệu team có bị phiền vì báo động giả không?"***
   - **Trả lời:** Trong `349` cảnh báo, `189` ca là **Cấp độ 1** ưu tiên kiểm tra trước — chia theo ngày trong chu kỳ >1 tháng thực chất chỉ vài task trọng điểm mỗi buổi Daily Standup (2–3 phút hỏi thăm). Ngược lại, chỉ cần cứu được vài ca lõi khỏi trễ trung bình `11.7` ngày đã bù đắp rất lớn chi phí kiểm tra. PM hoàn toàn chủ động kéo thanh trượt trên Dashboard lên `0.40` hoặc `0.45` nếu muốn siết số lượng cảnh báo.
2. **Khách hàng / Giảng viên hỏi: *"Tại sao dữ liệu train tỷ lệ trễ là 40%, sang dữ liệu mới lại chỉ còn 14.9%? Mô hình có bị tụt mạnh do Data Drift không?"***
   - **Trả lời:** Nhóm đã giải quyết triệt để vấn đề **Data Drift ở thang đo `assignee_workload`** bằng cách chỉ học `workload_map` trên **80% Train (`480` task)** và ánh xạ cố định sang Test (`unseen = 1`), không đếm lại theo kích thước file mới (`1.026` vs `600`). Nhờ đó Random Forest không bị lệch thang đo từ `max 47 → 573`, giữ vững **ROC-AUC = 0.838** và **Recall@0.35 = 84.3%** dù *Label Shift* giảm từ 40% xuống 14.9%. Khi triển khai Production lâu dài, nhóm đề xuất dùng cửa sổ trượt 7–14 ngày và hiệu chỉnh xác suất định kỳ.
3. **Giảng viên hỏi: *"Biến `num_comments` và `assignee_workload` có bị Data Leakage không nếu lấy từ dữ liệu đã đóng?"***
   - **Trả lời:** Không có Data Leakage giữa Train/Test và không dùng biến tương lai `resolved_at`, `duration_days`: (i) `workload_map` chỉ được học từ 80% Train; (ii) riêng `num_comments` trên snapshot lịch sử là tổng bình luận khi đóng task, nên được định nghĩa rõ là biến *proxy* cho mức độ tranh luận kỹ thuật khi dự báo **giữa Sprint** (nếu dự báo tại thời điểm vừa mở ticket, set `num_comments = 0`).
4. **Giảng viên hỏi: *"Vì sao trong Slide 9 và Mô phỏng What-If, tăng `assignee_workload` lại làm GIẢM xác suất trễ?"***
   - **Trả lời:** Vì trong dự án mã nguồn mở Apache Spark, phân tích tương quan Pearson trên `eda_correlation_with_target.csv` cho thấy `assignee_workload` có tương quan âm mạnh nhất với `is_delayed` (`r = -0.2833`). Thực tế là những **Core Maintainer / Committer kỳ cựu** tham gia xử lý nhiều task quen thuộc nên giải quyết nhanh hơn rất nhiều so với contributor vãng lai chỉ làm 1–2 task. Mô hình nắm bắt đúng quy luật dữ liệu thực tế đó, nên can thiệp "ghép đôi Core Maintainer (`workload = 25`)" làm giảm rủi ro trễ.
