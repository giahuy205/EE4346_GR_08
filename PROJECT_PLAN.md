# Kế hoạch Project Giữa kỳ: Feature Extraction vs. Fine-tuning in Transfer Learning

- **Học phần:** EE4346 – Thị giác máy tính (Computer Vision)
- **Mục tiêu chuẩn đầu ra (CLOs):** CLO1, CLO3, CLO4 (Chương 10.7.2: Transfer learning và fine-tuning)
- **Tài liệu tham khảo chính:** [Transfer Learning – Phạm Đình Kháng](https://phamdinhkhanh.github.io/2020/04/15/TransferLearning.html)
- **Quy mô:** Nhóm 2 người | **Thời gian:** 7 ngày
- **Sản phẩm đầu ra:** Code thực nghiệm (Google Colab / PyTorch) + Báo cáo ngắn (Word/PDF) + Slide thuyết trình + Demo trực tiếp (Gradio + Grad-CAM)

---

## 1. Cấu hình kỹ thuật & Ma trận thực nghiệm

- **Framework & Hạ tầng:** PyTorch trên Google Colab Free (GPU T4, lưu checkpoint & log lên Google Drive để tránh mất dữ liệu khi ngắt phiên).
- **Backbone:** `ResNet-50` (chính) + `MobileNetV2` (đối chiếu nhẹ nếu dư thời gian ở Ngày 4).
- **2 Bộ dữ liệu đối chứng:**
  1. **Miền gần ImageNet:** `Oxford-IIIT Pet` (lọc **20 giống chó/mèo phổ biến**: 12 giống chó như Pug, Phốc sóc/Pomeranian, Chihuahua, Samoyed, Shiba, Beagle, Bulldog, Boxer, Yorkshire Terrier... và 8 giống mèo như Anh lông ngắn, Ba Tư, Xiêm, Ragdoll, Bengal, Maine Coon, Russian Blue, Sphynx).
  2. **Miền khác ImageNet:** `ASL Alphabet` (Kaggle `grassknoted/asl-alphabet`, ảnh màu RGB 200×200; tải vào `/content/` của Colab và lấy **đủ 26 chữ cái A–Z**, mỗi lớp 400 ảnh = 10.400 ảnh ~130 MB — vừa nhẹ, train nhanh, vừa hỗ trợ demo Webcam cực mượt).
- **Ma trận 4 kịch bản so sánh (trên mỗi dataset):**
  1. **Train from Scratch (Baseline):** Khởi tạo ngẫu nhiên (`pretrained=False`), train toàn mạng.
  2. **Feature Extraction (Đóng băng toàn bộ backbone):** Trích xuất vector đặc trưng 2048 chiều từ `ResNet-50` (`requires_grad=False`), chỉ train lớp `Linear` (có thể đối chiếu thêm `SVM / LogisticRegression`).
  3. **Fine-tuning (Toàn phần / Một phần):** Mở khóa khối cuối (`layer4` + `fc`) hoặc toàn mạng với **Differential Learning Rate** (backbone LR nhỏ $10^{-4}$ – $10^{-5}$, classifier LR lớn hơn $10^{-3}$).
  4. **Biến thiên kích thước dữ liệu (10% vs. 100% tập train):** Kiểm chứng ma trận *Kích thước dữ liệu × Độ tương đồng miền ImageNet*.

---

## 2. Phân công vai trò (2 người)

- **Người 1 (Code & Thực nghiệm):** Thiết kế pipeline PyTorch trên Colab, chạy 2 bộ dữ liệu, lưu log/biểu đồ (Accuracy, Macro-F1, Loss curves, Confusion Matrix, thời gian train/epoch), xây dựng **Grad-CAM** và **Gradio Demo**.
- **Người 2 (Lý thuyết, Phân tích & Tài liệu):** Tổng hợp lý thuyết (CNN, Transfer Learning, Feature Extraction vs. Fine-tuning theo đề cương & blog), thiết kế khung Báo cáo (Word/PDF) và Slide thuyết trình, tiếp nhận số liệu/biểu đồ từ Người 1 để viết phần phân tích, nhận xét theo chuẩn **CLO4**.

---

## 3. Lộ trình chi tiết 7 ngày

| Ngày | Người 1 (Code & Thực nghiệm) | Người 2 (Lý thuyết, Báo cáo & Slide) | Điểm kiểm tra (Checkpoint) |
| :--- | :--- | :--- | :--- |
| **Ngày 1**<br>*Khởi tạo & Khung lý thuyết* | - Tạo Colab Notebook chuẩn hóa + kết nối Google Drive.<br>- Viết `DataLoader` (resize 224×224, ImageNet normalization, data augmentation cơ bản theo Mục 10.7.1) cho **Dataset 1** và **Dataset 2**.<br>- Chia sẵn tập con **10% dữ liệu** (stratified split). | - Đọc kỹ blog Phạm Đình Kháng & Chương 8–10 đề cương.<br>- Chốt dàn ý Báo cáo & Slide.<br>- Viết **Phần 1 & 2 Báo cáo**: Đặt vấn đề, Cơ sở lý thuyết (CNN, Transfer Learning, sơ đồ 2 chiến lược FE vs. FT). | Cả 2 thống nhất xong khung dữ liệu, metrics (Accuracy, Macro-F1, Train Time) & dàn ý báo cáo. |
| **Ngày 2**<br>*Thực nghiệm Dataset 1 (Gần ImageNet)* | - Chạy 3 phương pháp (Scratch, Feature Extraction, Fine-tuning) trên **Dataset 1 (100% và 10%)** với `ResNet-50` (~15–20 epochs/run, dùng `AMP fp16` để chạy nhanh trên T4).<br>- Xuất CSV metrics, vẽ Learning Curves & Confusion Matrix. | - Vẽ các sơ đồ minh họa kiến trúc (Freeze vs. Unfreeze, Differential Learning Rate) bằng Draw.io/Canva.<br>- Viết **Phần 3 Báo cáo**: Mô tả 2 bộ dữ liệu, thiết lập thực nghiệm, hyperparameters. | Có đủ bảng số liệu & biểu đồ cho Dataset 1. |
| **Ngày 3**<br>*Thực nghiệm Dataset 2 (Khác ImageNet)* | - Chạy 3 phương pháp trên **Dataset 2 (100% và 10%)** với `ResNet-50`.<br>- Lưu best weights (`.pth`) của mô hình Feature Extraction và Fine-tuning lên Drive. | - Nhận số liệu Ngày 2 từ Người 1.<br>- Bắt đầu viết **Phần 4 (Kết quả & Phân tích Dataset 1)**.<br>- Tạo khung Slide (khoảng 12–14 slides) và điền phần Lý thuyết + Thiết lập. | Có đủ bảng số liệu & biểu đồ cho Dataset 2. |
| **Ngày 4**<br>*Mở rộng & Trực quan hóa (Grad-CAM)* | - Tích hợp **Grad-CAM** để trực quan hóa vùng ảnh mô hình chú ý (so sánh Feature Extraction vs. Fine-tuning nhìn vào ngón tay/bàn tay hay nền ở ASL Alphabet, và phần mặt/tai ở Oxford-IIIT Pet).<br>- *(Tùy chọn nếu GPU còn quota)*: Chạy thêm 1 run `MobileNetV2` trên Dataset 2 để so sánh tốc độ/tham số. | - Tổng hợp số liệu Dataset 2 + vẽ biểu đồ so sánh tổng hợp (Bar chart so sánh 4 kịch bản: *Ít/Nhiều dữ liệu × Gần/Khác ImageNet*).<br>- Hoàn thiện **Phần 4 Báo cáo**. | Có ảnh Grad-CAM đối chiếu trực quan và biểu đồ tổng hợp. |
| **Ngày 5**<br>*Xây dựng Demo Gradio* | - Viết giao diện **Gradio** ngay trong Colab (`share=True`), hỗ trợ cả **Upload ảnh từ máy** (Chó/Mèo) và **Webcam laptop** (Ngôn ngữ ký hiệu).<br>- Tích hợp **MediaPipe Hands** tự động cắt vùng bàn tay từ ảnh webcam trước khi đưa vào `ResNet-50` để giảm nhiễu nền.<br>- Hiển thị so sánh song song: Top-3 nhãn dự đoán, độ tin cậy (%) và ảnh **Grad-CAM** của 2 mô hình (FE vs. FT).<br>- Đóng gói sạch code Notebook (comment rõ ràng, chạy lại từ đầu không lỗi). | - Viết **Phần 5 (Kết luận & Hướng dẫn chọn chiến lược)** dựa trên ma trận 4 góc phần tư.<br>- Đổ toàn bộ kết quả, biểu đồ, ảnh Grad-CAM vào Slide thuyết trình. | Demo Gradio chạy mượt trên Colab (cả upload & webcam); bản nháp đầu của Báo cáo & Slide hoàn tất. |
| **Ngày 6**<br>*Rà soát & Chỉnh sửa chéo* | - Hỗ trợ rà soát tính chính xác kỹ thuật trong Báo cáo & Slide.<br>- Chuẩn bị sẵn 4–5 ảnh test mẫu (gồm cả ca dễ và ca mô hình FE đoán sai nhưng FT đoán đúng) để demo. | - Chuẩn hóa định dạng Báo cáo (mục lục, tài liệu tham khảo, trích dẫn nguồn Phạm Đình Kháng & sách đề cương), xuất PDF.<br>- Tối ưu Slide (ít chữ, nhiều biểu đồ, font rõ ràng). | Đóng băng Báo cáo PDF, Slide và Notebook. |
| **Ngày 7**<br>*Tập thuyết trình & Dự phòng* | - Quay video ngắn backup màn hình chạy Demo Gradio (phòng trường hợp mất mạng/hết GPU lúc lên lớp).<br>- Tập chạy phần trình bày kỹ thuật + Demo. | - Tập thuyết trình phần Lý thuyết + Phân tích kết quả.<br>- Cả 2 cùng hỏi đáp thử các câu hỏi phản biện thường gặp của giảng viên. | Sẵn sàng 100% cho buổi báo cáo giữa kỳ. |

---

## 4. Cấu trúc Slide thuyết trình gợi ý (12–14 slides, ~10–12 phút)

1. **Slide 1:** Tên đề tài, mã học phần EE4346, tên 2 thành viên.
2. **Slide 2:** Đặt vấn đề (Tại sao không train CNN từ đầu? Khái niệm Transfer Learning – CLO1).
3. **Slide 3:** Cơ chế **Feature Extraction** vs. **Fine-tuning** (sơ đồ đóng băng/mở khóa tầng & Differential LR – CLO3).
4. **Slide 4:** Ma trận quyết định lý thuyết (Kích thước dữ liệu × Độ tương đồng miền).
5. **Slide 5:** Thiết lập thực nghiệm (PyTorch, Colab T4, ResNet-50, 2 Datasets đối chứng, Data Augmentation).
6. **Slide 6–7:** Kết quả **Dataset 1 (Gần ImageNet)** – Accuracy, Loss curves, 10% vs 100% data.
7. **Slide 8–9:** Kết quả **Dataset 2 (Khác ImageNet – Ngôn ngữ ký hiệu bàn tay)** – Accuracy, F1, Confusion Matrix, 10% vs 100% data.
8. **Slide 10:** Trực quan hóa **Grad-CAM** (Tại sao Fine-tuning thắng ở miền khác ImageNet?).
9. **Slide 11:** Bảng tổng hợp so sánh (Độ chính xác, Thời gian train, Số tham số cập nhật – CLO4).
10. **Slide 12:** **Demo trực tiếp** trên Gradio (hoặc video backup).
11. **Slide 13:** Kết luận & Quy tắc chọn phương pháp thực tế.
