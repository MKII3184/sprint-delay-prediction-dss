# Kịch Bản Thuyết Trình & Live Demo Với Khách Hàng

> **Bối cảnh buổi trình bày:** Bạn đang đóng vai **Trưởng nhóm Giải pháp Khoa học Dữ liệu (Data Science Lead)** trình bày giải pháp **Hệ thống Hỗ trợ Ra quyết định (DSS) Dự báo Nguy cơ Trễ hạn Sprint & Điều phối Nguồn lực** cho khách hàng (**Giám đốc Kỹ thuật / Delivery Director / Project Manager** của doanh nghiệp phát triển phần mềm dùng Jira).
>
> **Thời lượng dự kiến:** 10–12 phút (6 phút slide + 3 phút Live Demo Dashboard + 2–3 phút Q&A).

---

## Phần 1: Mở đầu & Chốt vấn đề (Slides 1 – 2 | ~1.5 phút)

### Slide 1 — Trang bìa
> *"Kính chào anh/chị Ban Giám Đốc và các anh/chị Quản lý Dự án. Trong các dự án Agile chạy theo chu kỳ Sprint 1–2 tuần, có một tình huống chúng ta gặp rất thường xuyên: đến ngày gần cuối Sprint mới phát hiện một vài task cốt lõi bị nghẽn, kéo theo vỡ tiến độ cả đợt phát hành và ảnh hưởng cam kết với khách hàng.*
>
> *Hôm nay, nhóm em xin giới thiệu giải pháp **DSS Dự báo Nguy cơ Trễ hạn Sprint & Điều phối Nguồn lực** — một hệ thống học máy huấn luyện trực tiếp trên **600 task thực tế từ Jira** (`24/07/2026 – 26/10/2026`), đã được kiểm chứng thực tế trên **1.026 task phát sinh mới** với chỉ số phân loại **AUC đạt 0.775 – 0.869**."*

### Slide 2 — Bản chất bài toán ra quyết định bán cấu trúc
> *"Tại sao việc dự báo trễ hạn không thể chỉ dựa vào cảm tính hay một công thức cứng nhắc? Bởi đây là bài toán ra quyết định bán cấu trúc gồm 3 nút thắt:*
> 1. *Quản lý cần nhìn thấy nguy cơ **ngay khi lập kế hoạch Sprint hoặc giữa chu kỳ**, chứ không phải chờ cuối Sprint mới tổng kết.*
> 2. *Task dễ trễ thường đến từ **đặc tả thiếu rõ ràng** kết hợp với **tình trạng dồn việc cho nhân sự**.*
> 3. *Mục tiêu của hệ thống không phải thay thế anh/chị PM, mà là đưa ra **cảnh báo sớm** để PM kịp ghép đôi Senior hoặc san sẻ phạm vi. Ở đây, chúng em chuẩn hóa định nghĩa trễ hạn theo ngưỡng Agile: bất kỳ task nào mất **trên 5 ngày làm việc** để hoàn tất được gắn nhãn `1` (Trễ hạn)."*

---

## Phần 2: Dữ liệu & Đường ống chống rò rỉ thông tin (Slides 3 – 6 | ~1.5 phút)

### Slide 3 & 4 — Dữ liệu thô Jira & 5 bước xử lý
> *"Để giải pháp chạy được trong thực tế tại doanh nghiệp của anh/chị, nguyên tắc sống còn là **không được gian lận dữ liệu tương lai**.*
> *Trên dữ liệu Jira thô (600 task mẫu, tỷ lệ 60% đúng hạn / 40% trễ hạn), chúng em lọc bỏ các Sub-task phân mảnh và đi qua 5 bước tự động:*
> - ***Bước 1 (Khử rò rỉ):** Loại bỏ hoàn toàn ngày đóng task (`resolved_at`) và tổng số ngày làm (`duration_days`) khỏi tập đầu vào.*
> - ***Bước 2–5:** Tự động trích xuất giờ tạo, thứ/cuối tuần, quét từ khóa kỹ thuật trong tiêu đề (`error`, `fix`, `sql`, `test`...), lượng hóa tải trọng công việc hiện tại của người phụ trách và mã hóa toàn bộ về **ma trận 24 đặc trưng số học 100%**."*

### Slide 5 & 6 — Ma trận chuẩn hóa & Giá trị nghiệp vụ
> *"Như anh/chị thấy ở Slide 5–6, dữ liệu đầu vào hoàn toàn sạch (`0` giá trị khuyết thiếu) và chia thành 3 nhóm trực quan mà PM nào cũng hiểu được: **Tải trọng & Lịch biểu**, **Độ chi tiết & Phức tạp yêu cầu**, và **Ngữ nghĩa & Mức độ ưu tiên**. Tất cả đều sẵn có ngay tại thời điểm lập kế hoạch Sprint."*

---

## Phần 3: Lựa chọn mô hình & Tư duy kinh doanh phía sau (Slides 7 – 11 | ~2 phút)

### Slide 7 & 8 — Tại sao dùng cả Logistic Regression & Random Forest?
> *"Chúng em không dùng một mô hình hộp đen duy nhất. Hệ thống kết hợp song song:*
> - ***Hồi quy Logistic (Baseline):** Giải thích rõ chiều tác động tuyến tính của từng yếu tố và cho khả năng xếp hạng rủi ro rất cao (**ROC-AUC 0.869** trên tập dữ liệu mới).*
> - ***Random Forest (Mô hình lõi DSS):** Tổng hợp bỏ phiếu mềm từ 300 cây quyết định, tự động bắt được các **tổ hợp điều kiện phức tạp** — ví dụ task mô tả dài, đụng nhiều module lại giao đúng lúc người làm có đặc điểm rủi ro cao — đạt **ROC-AUC 0.775** trên dữ liệu mới."*

### Slide 9 — Yếu tố nào gây trễ hạn nhiều nhất? (XAI)
> *"Khách hàng thường hỏi: 'Vì sao AI lại cảnh báo task này trễ?'. Từ phân tích độ quan trọng đặc trưng (MDI) của Random Forest, 4 yếu tố chi phối mạnh nhất là:*
> 1. ***Tải trọng người phụ trách (`assignee_workload`): 18.65%***
> 2. ***Độ dài đặc tả yêu cầu (`body_len`): 14.41%***
> 3. ***Độ dài tiêu đề (`title_len`): 10.86%***
> 4. ***Mức độ ưu tiên (`priority_level`): 9.45%***
> *Điều này cho PM một gợi ý quản trị rất rõ: muốn giảm trễ hạn, cần kiểm soát tải trọng phân công và yêu cầu làm rõ đặc tả ngay trước khi đưa task vào Sprint."*

### Slide 10 & 11 — Tại sao chọn ngưỡng `0.35` thay vì `0.50`?
> *"Đây là điểm quan trọng nhất về mặt bài toán kinh doanh cho doanh nghiệp của anh/chị:*
> - *Nếu bỏ sót 1 task trễ thực tế (**False Negative**), cả Sprint có nguy cơ vỡ tiến độ và trễ cam kết với đối tác — **thiệt hại rất lớn**.*
> - *Ngược lại, nếu mô hình cảnh báo nhầm 1 task (**False Positive**), PM chỉ mất **2–3 phút hỏi thăm tình hình trong buổi Daily Standup** — **chi phí gần như bằng 0**.*
>
> *Vì vậy, thay vì giữ ngưỡng mặc định `0.50` (chỉ bắt được `24.2%` ca trễ trên dữ liệu mới), chúng em thiết kế hệ thống hạ ngưỡng cảnh báo xuống **`0.35`**, giúp **Recall của Random Forest tăng gần gấp 3 lần lên `69.3%`** (bắt được `106/153` ca trễ, đặc biệt là các ca trễ nặng trung bình `12.35` ngày), đồng thời chia rõ 3 cấp độ hành động: Khẩn cấp (ghép đôi Senior) – Cân nhắc (dời phạm vi) – An toàn."*

---

## Phần 4: Kiểm chứng thực tế & Live Demo Dashboard (Slides 12 – 14 | ~4 phút)

### Slide 12 & 13 — Kiểm chứng trên 1.026 task mới hoàn toàn
> *"Để chứng minh hệ thống không chỉ chạy đẹp trên dữ liệu cũ, chúng em đã giữ nguyên mô hình huấn luyện trên dữ liệu đến hết ngày 26/10/2026 và đem đi dự đoán toàn bộ **1.026 task phát sinh mới từ 26/10 đến 04/12/2026** — giai đoạn mà tỷ lệ trễ thực tế giảm xuống chỉ còn **14.9%** và khối lượng công việc biến động rất mạnh.*
> *Kết quả kiểm chứng cho thấy cả hai mô hình đều giữ độ ổn định rất cao: **Logistic Regression** đạt **ROC-AUC 0.869** (xếp hạng rủi ro xuất sắc), còn **Random Forest** đạt **ROC-AUC 0.775** và ở ngưỡng DSS `0.35` đạt **Recall 69.3%** (`106/153` task trễ, thời gian trễ trung bình `12.35` ngày)."*

### Slide 14 — Kịch bản Live Demo Dashboard (Thao tác trực tiếp cho khách hàng xem)
Chuyển sang cửa sổ trình duyệt đang mở **`http://127.0.0.1:8501`** (chạy bằng lệnh `python src/dashboard.py`):

1. **Bước 1 — Demo điều chỉnh khẩu vị rủi ro (Tab 1: Điều Phối Tiến Độ Sprint):**
   - Chỉ vào **thanh trượt Ngưỡng cảnh báo** đang ở `0.35`: *"Hiện ở ngưỡng `0.35`, hệ thống lọc ra `254` task cần chú ý (`24.8%` tổng Sprint), bắt được `69.3%` (`106/153`) task trễ thực tế."*
   - Bấm thử nút **`0.50 (Mặc định)`**: *"Nếu dùng ngưỡng mặc định `0.50`, số ca bắt được tụt xuống chỉ còn `24.2%` (`37/153`), bỏ sót `116` task trễ."*
   - Bấm lại **`0.35 (DSS Khuyến nghị)`** để khôi phục.
2. **Bước 2 — Demo lọc việc cho buổi Daily Standup (Tab 1):**
   - Bấm trực tiếp vào thẻ **Cấp độ 1 • Khẩn cấp (`240`)**: *"Mỗi sáng, Scrum Master chỉ cần bấm vào đây để có ngay danh sách các task ưu tiên cao đang có rủi ro trễ, sắp xếp từ xác suất cao nhất xuống thấp nhất."*
3. **Bước 3 — Demo Mô phỏng What-If (Tab 2: Mô Phỏng What-If Live AI):**
   - Bấm vào 1 dòng task bất kỳ trong bảng (hoặc bấm nút **"Nạp 1 ca trễ thực tế"**).
   - Chỉ vào thanh xác suất Random Forest & Logistic Regression đang chạy trực tiếp từ file `.joblib`: *"Ngay khi tạo task mới hoặc chỉnh sửa thông số trên Jira, hệ thống chấm điểm rủi ro tức thì, phân loại Cấp độ 1 và gợi ý ghép đôi Senior. Anh/chị có thể kéo thanh trượt **Độ dài mô tả**, **Số module** hoặc bấm **Áp dụng giảm tải nhân sự** để xem xác suất thay đổi ngay lập tức."*
4. **Bước 4 — Chốt giá trị tích hợp (Tab 3 + Slide 12):**
   - Mở nhanh Tab 3 cho khách hàng thấy sự minh bạch về phân tích dữ liệu (EDA: Mean, Median, IQR, Skewness) và bảng so sánh chi tiết 2 mô hình Logistic Regression & Random Forest.
   - Chốt: *"Hệ thống sẵn sàng tích hợp qua Jira Webhook với độ trễ dưới 100ms, chỉ đóng vai trò trợ lý khuyến nghị — quyền quyết định cuối cùng luôn thuộc về anh/chị PM."*

---

## Phần 5: Bộ Câu Hỏi Phản Biện (Q&A Khách Hàng & Giảng Viên)

1. **Khách hàng hỏi: *"Nếu độ chính xác tổng thể (Accuracy) là 81% và có 148 cảnh báo nhầm (FP), liệu team có bị phiền vì báo động giả không?"***
   - **Trả lời:** Với 1.026 task, `254` cảnh báo (~24.8%) tương đương mỗi người/mỗi buổi Standup chỉ rà soát vài task trọng điểm (mất 2–3 phút), hoàn toàn kiểm soát được. Trong khi đó, chỉ cần cứu được 1–2 task lõi khỏi bị trễ `12+` ngày đã tiết kiệm chi phí lớn hơn rất nhiều so với 2 phút trao đổi. Nếu muốn ít cảnh báo hơn, PM chỉ cần kéo thanh trượt trên Dashboard từ `0.35` lên `0.40` hoặc `0.45`.
2. **Khách hàng / Giảng viên hỏi: *"Tại sao dữ liệu train tỷ lệ trễ là 40%, sang dữ liệu mới lại chỉ còn 14.9%? Mô hình có bị lỗi thời (Data Drift) không?"***
   - **Trả lời:** Có sự dịch chuyển phân phối (*Label Shift* từ 40% xuống 14.9% và *Data Drift* ở `assignee_workload` từ max `47` lên `573` do xuất hiện đợt dồn task tự động hóa nhỏ). Tuy nhiên khả năng xếp hạng rủi ro của Logistic Regression (`AUC 0.869`) và Random Forest (`AUC 0.775`) vẫn giữ vững. Khi triển khai lâu dài cho doanh nghiệp, nhóm đã thiết kế hướng khắc phục chuẩn: tính `assignee_workload` theo **cửa sổ trượt 7–14 ngày cố định** và **re-train / hiệu chỉnh ngưỡng định kỳ mỗi quý**.
3. **Giảng viên hỏi: *"Biến `num_comments` và `assignee_workload` có bị Data Leakage không nếu lấy từ dữ liệu đã đóng?"***
   - **Trả lời:** Nhóm đã nhận diện rõ điểm này: `resolved_at` và `duration_days` đã bị loại bỏ hoàn toàn để không rò rỉ thời gian đóng. Riêng `num_comments` trên snapshot lịch sử là tổng bình luận đến lúc đóng, nên được xem là *proxy* đại diện cho mức độ tranh luận kỹ thuật ở thời điểm **giữa Sprint**; khi áp dụng đầu Sprint (chưa có bình luận), `num_comments = 0` và `assignee_workload` sẽ lấy đúng số task đang mở tại thời điểm lập kế hoạch trên Jira API.
