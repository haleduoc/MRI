Huệ: Module 3 và 4

- Module 3: trong notebooks/buoi4_module3_4.ipynb, lost_pos_slices bằng 15 dù phần kiểm tra ghi "bắt buộc = 0". Xem lại 15 lát này. Nếu giữ, sửa lọc và thêm assert lost_pos_slices == 0; nếu vẫn loại, ghi lý do cạnh số lát trong báo cáo. Khi quy tắc đổi, cập nhật manifest và kết quả liên quan.
- Module 4: train_one_experiment chấm test cho mọi mô hình, sau đó còn vòng chấm test theo từng ROI của M3 và M6. Chọn mô hình bằng validation, liệt kê hai chỗ đã xem test và thêm cột "đã xem test: có/không" vào bảng kết quả. Không cần chạy lại chỉ để thêm cột này; nếu manifest Module 3 đổi thì kiểm tra kết quả phụ thuộc.
- Sửa kết luận “tiền xử lý cải thiện CNN”: M6 không hơn baseline M0 trên test. Đánh dấu hai script R/S/C cũ ở Module 3–4 là bản lưu để tránh chạy nhầm.
- Module 3–4 đang có code ở cả script và notebooks/buoi4_module3_4.ipynb. Chốt bản nào là nơi sửa chính; khi đổi logic, cập nhật bản còn lại để hai bên không lệch nhau.

Mai: Module 5 và 6

- Module 5: gửi kèm kết quả test, checkpoint, ngưỡng và cấu hình tương ứng từ backup cho modules/module5/Module5.ipynb.
- Module 6: ưu tiên chốt một cách resize mask/GT dùng cho A và B, rồi đếm số voxel lệch trên vài ca. Hiện adaptive_mask_resize có 5 bản khác nhau trong Module 5–6; preprocess_B có 4 bản ở Module 5 và 1 bản ở Module 6. Chỉ rõ bản preprocess_B đang dùng cho nhánh B; không cần gom mọi hàm trùng.
- Bảng Module 6 đã có hai cột raw_global_Dice và post_global_Dice. Giữ riêng khi tổng hợp, không ghi đè một giá trị lên giá trị kia. Bốn bản dice_score cho cùng quy tắc mask rỗng trên dữ liệu nhị phân nên chưa phải chỗ cần ưu tiên sửa.
- Ghi tên dataset backup trên Kaggle và ngày tạo ở đầu modules/module6/Module6.ipynb.
- Module 5–6: đặt đường dẫn Kaggle và số lát/bệnh nhân kỳ vọng ở đầu mỗi notebook. Module 6 hiện ghi không nên Run All; đánh dấu các cell cần chạy theo thứ tự, tách khỏi các cell chỉ dùng để kiểm tra lỗi.

Ngọc: Module 7

- Rà CELL 14A, CELL 14B và phần kết luận về test. Module 4 đã xem test, nên chỉ nói test chưa dùng trong giai đoạn Module 7 nếu có bằng chứng cho phạm vi đó.
- E7A và E7B cần cùng công thức Dice từ TP/FP/FN. e7_calculate_metrics tính theo lát, còn calculate_standard_metrics tổng hợp theo bệnh nhân và tập; không gộp hai hàm này. Hai tỷ lệ bỏ sót lát WT dương và báo dương trên lát WT âm đã có trong bảng test, hãy đặt chúng cạnh Dice ở bảng trình bày.
- Module 7 đã có lệnh xuất Test_All_Slice_Metrics.csv cho metric theo lát. Bổ sung một CSV kết quả tích hợp, mỗi lát một dòng: dự đoán CNN, có WT hay không, bounding box, đường dẫn overlay và cờ nhất quán. Định nghĩa cờ trong notebook; lưu seed, ngưỡng và checkpoint vào config.json cạnh CSV trong modules/module7/module7.ipynb.
- Module 7: gom đường dẫn và số lát/bệnh nhân kỳ vọng vào phần cấu hình đầu notebook. Thêm vài dòng Markdown chỉ đường chạy chính; tách các cell đánh giá và đóng gói quá dài thành các bước dễ kiểm tra.

sửa cho toàn bộ từ module 3 đến 7:
- sao chép cách viết markdown của module 1 và 2 bao gồm toàn bộ mọi thứ sau đó áp dụng cho các file .ipynb của module 3 đến module 7
- kiểm tra venv311 xem đã có đủ thư viện để chạy các file .ipynb từ module 1 đến module 7 chưa, nếu thiếu thì cài bổ sung vào trong venv311
