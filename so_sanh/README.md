# So sánh U-Net: dữ liệu Module 2 và pipeline hiện có

`U_Net_du_lieu_goc_Module2.ipynb` huấn luyện baseline U-Net trên ảnh FLAIR gốc theo split của Module 2, không dùng tiền xử lý Module 3, rồi đối chiếu với kết quả E7B đã lưu của Module 7. Notebook tải BraTS gốc bằng KaggleHub; không cần tải cả folder MRI lên Colab.

## Chạy trên Colab T4

1. Mở `U_Net_du_lieu_goc_Module2.ipynb` trong Colab và chọn Runtime > Change runtime type > T4 GPU.
2. Chạy notebook từ trên xuống. Ở cell đầu, tải lên đúng hai CSV trong `inputs/`: `module2_slice_manifest.csv` và `pipeline_e7b_test_reference.csv`.
3. Cell đầu cài `nibabel` và `kagglehub` nếu thiếu, rồi tải dataset public `awsaf49/brats20-dataset-training-validation` trực tiếp qua KaggleHub. Nếu Kaggle yêu cầu đăng nhập hoặc chấp thuận điều khoản, thêm Colab Secrets tên `KAGGLE_USERNAME` và `KAGGLE_KEY`.
4. Kết quả được lưu tạm ở Colab. Cell cuối đóng gói và tự tải file `so_sanh_results.zip`; giải nén nội dung vào `so_sanh/results/` trong project.

Hai CSV metadata hiện khoảng 2.4 MB tổng cộng; không cần upload ảnh, folder `results/` hay mã nguồn `.py` của project. Cache train/validation khoảng 1.6 GB nằm riêng ở ổ Colab để tăng tốc. Nếu runtime bị reset, cache phải dựng lại; nên tải zip kết quả về máy sau khi notebook chạy xong.

## Phạm vi kết quả

Baseline dùng 39.990 lát train, 8.525 lát validation và 8.525 lát test theo Module 2. So sánh chính ghép baseline với E7B theo patient ID và slice index trên 7.344 lát chung; 1.181 lát baseline-only được ghi trong `Coverage_Audit.csv`. Test đã được xem ở các module cũ, vì vậy đây là so sánh hồi cứu, không phải holdout độc lập.

Notebook đã được kiểm tra cú pháp cell và cấu trúc metadata cục bộ; chưa chạy huấn luyện hoặc tải dataset trên Colab.
