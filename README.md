<h1 align="center">MRI Brain Tumor Segmentation Pipeline</h1>

<p align="center">
  <strong>Pipeline xử lý ảnh MRI não BraTS2020 từ kiểm kê và chuẩn hóa dữ liệu,<br>chia tập theo bệnh nhân, tiền xử lý và huấn luyện mô hình,<br>đến đánh giá phân đoạn và so sánh các phương pháp.</strong>
</p>

<p align="center">
  <sub>Built and maintained by <a href="https://github.com/haleduoc">haleduoc</a></sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/MRI-BraTS2020-6A5ACD?style=for-the-badge" alt="MRI BraTS2020">
  <img src="https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch U-Net">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebooks">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Workflow-7_Modules-teal?style=flat-square" alt="Seven modules">
  <img src="https://img.shields.io/badge/Split-Patient--level-orange?style=flat-square" alt="Patient-level split">
  <img src="https://img.shields.io/badge/Task-Whole_Tumor_Segmentation-blue?style=flat-square" alt="Whole Tumor Segmentation">
</p>

<p align="center">
  <a href="#tổng-quan">Tổng quan</a> ·
  <a href="#kiến-trúc">Kiến trúc</a> ·
  <a href="#điểm-chính">Điểm chính</a> ·
  <a href="#các-giai-đoạn">Các giai đoạn</a> ·
  <a href="#bắt-đầu">Bắt đầu</a> ·
  <a href="#cấu-trúc-dự-án">Cấu trúc dự án</a>
</p>

---

## Tổng quan

Dự án xây dựng quy trình xử lý ảnh MRI não từ dữ liệu BraTS2020 để tạo nhãn Whole Tumor (WT), chuẩn bị lát cắt 2D, huấn luyện và đánh giá các mô hình phân đoạn. Workflow được chia thành bảy module: Module 1–2 kiểm tra dữ liệu và tạo split theo bệnh nhân; Module 3–4 khảo sát tiền xử lý và CNN; Module 5–6 huấn luyện U-Net, hậu xử lý và đánh giá; Module 7 so sánh U-Net với các phương pháp baseline.

Mã nguồn Module 1–4 nằm trong các script Python và notebook tại `notebooks/`. Module 5–7 được tổ chức dưới dạng notebook. Các notebook Module 5–7 có cấu hình và đường dẫn đầu vào dành cho Kaggle; cần chuẩn bị dataset, backup và checkpoint theo các cell cấu hình tương ứng trước khi chạy.

---

## Kiến trúc

```text
┌──────────────────────────────┐
│ BraTS2020 TrainingData       │  data/archive/BraTS2020_TrainingData/...
└──────────────┬───────────────┘
               │ [Module 1] Kiểm kê, QA FLAIR/segmentation, chuẩn hóa RAS,
               │            tạo mask WT và báo cáo chất lượng
               ▼
┌──────────────────────────────┐
│ Patient manifest + WT data   │  results/module1/
└──────────────┬───────────────┘
               │ [Module 2] Chia train/validation/test theo bệnh nhân,
               │            kiểm tra volume, tạo nhãn và chỉ mục lát axial
               ▼
┌──────────────────────────────┐
│ Split and slice manifests    │  results/module2/
└──────────────┬───────────────┘
               │ [Module 3] Khảo sát và áp dụng tiền xử lý FLAIR,
               │            lọc lát và tạo ROI
               ▼
┌──────────────────────────────┐
│ Preprocessed slice data      │  results/module3/
└──────────────┬───────────────┘
               │ [Module 4] Thực nghiệm CNN phân loại lát và CAM
               ▼
┌──────────────────────────────┐
│ U-Net A/B segmentation       │  Module 5: training and checkpoints
└──────────────┬───────────────┘
               │ [Module 6] Hậu xử lý, định vị khối u,
               │            phân tích lỗi và đánh giá
               ▼
┌──────────────────────────────┐
│ Baseline and U-Net comparison│  Module 7: E1–E7 experiments
└──────────────────────────────┘

Module 1–4: chạy cục bộ hoặc trong Jupyter theo đường dẫn cấu hình.
Module 5–7: notebook Kaggle; đầu vào và checkpoint được khai báo trong notebook.
```

---

## Điểm chính

- **Chia theo bệnh nhân:** tạo train, validation và test trước khi lập chỉ mục lát, giúp tránh cùng bệnh nhân xuất hiện ở nhiều tập.
- **Kiểm tra dữ liệu có thể truy vết:** Module 1 tạo manifest, báo cáo kiểm tra cặp FLAIR/segmentation, thông tin hướng ảnh và mask WT.
- **Nhiều bước tiền xử lý:** Module 3 lưu cấu hình và kết quả các bước xử lý lát cắt, đồng thời có nhánh khảo sát mẫu và áp dụng trên toàn bộ dữ liệu.
- **Tách bài toán theo module:** CNN ở Module 4 khảo sát phân loại lát; U-Net ở Module 5 thực hiện phân đoạn WT; Module 6 đánh giá hậu xử lý và định vị.
- **So sánh phương pháp:** Module 7 tổng hợp baseline cổ điển, SVM/CNN và U-Net E7 cùng các kiểm tra về khả năng so sánh.
- **Kết quả theo module:** artifact và báo cáo được tổ chức dưới `results/module1/` đến `results/module7/`.

---

## Phương pháp xử lý ảnh

### Tiền xử lý FLAIR và mask WT

- **Chuẩn hóa cường độ:** baseline Min–Max; các nhánh thử nghiệm khác cắt cường độ theo percentile `[P1, P99]` trước khi đưa ảnh về kích thước đầu vào.
- **Khử nhiễu:** khảo sát Bilateral Filter ở cấu hình thấp, chuẩn và cao; script khảo sát Module 3 cũng có Non-Local Means (NLM). Cấu hình chuẩn dùng `d=5`, `sigmaColor=25`, `sigmaSpace=3`.
- **Tăng tương phản:** CLAHE với `clipLimit` 0.5, 2.0 và 8.0 trong khảo sát; cấu hình dùng trong một số nhánh là 2.0 với lưới `8×8`.
- **Cắt vùng và đổi kích thước:** xác định/cắt ROI vùng não rồi resize ảnh về `128×128` bằng Bilinear. Mask WT dùng Nearest-Neighbor để giữ nhãn rời rạc.
- **Lọc lát:** loại lát có quá ít pixel não dựa trên FLAIR; quy tắc này không dùng nhãn WT để quyết định lát bị loại.

### Phân đoạn và so sánh

Module 7 tổ chức các phương pháp thành các thực nghiệm riêng: **E1 Otsu**, **E2 tiền xử lý + Otsu**, **E3 Watershed**, **E4 morphology + ROI**, **E5 SVM + morphology + ROI**, **E6 CNN + morphology + ROI**, và **E7 U-Net**. Module 5 huấn luyện hai nhánh U-Net A/B; Module 6 kiểm tra tương thích tiền xử lý, hậu xử lý và đánh giá kết quả của hai nhánh.

Các cấu hình Bilateral, CLAHE và nhánh tiền xử lý là những biến thể được khảo sát hoặc dùng theo từng nhánh; không phải mọi phép biến đổi đều được áp dụng nối tiếp cho mọi mô hình.

---

## Các giai đoạn

- **Module 1 — Kiểm kê và chuẩn hóa:** tìm file NIfTI, kiểm tra cặp FLAIR/segmentation, chuẩn hóa hướng ảnh và tạo mask WT.
- **Module 2 — Chia dữ liệu và lập chỉ mục:** kiểm tra volume, chia bệnh nhân thành train/validation/test, tạo nhãn lát axial và manifest lát.
- **Module 3 — Tiền xử lý:** khảo sát tham số trên lát đại diện, sau đó áp dụng cấu hình cho các lát trong split.
- **Module 4 — CNN và CAM:** thực nghiệm CNN trên các biến thể đầu vào, chọn/đánh giá mô hình và tạo biểu đồ giải thích CAM.
- **Module 5 — U-Net:** chuẩn bị dữ liệu và huấn luyện hai nhánh U-Net A/B cho phân đoạn WT; notebook phụ thuộc checkpoint và dữ liệu đầu vào được cấu hình trong notebook.
- **Module 6 — Hậu xử lý và định vị:** kiểm tra tương thích dữ liệu, đánh giá đầu ra A/B, phân tích lỗi và tổng hợp kết quả định vị.
- **Module 7 — So sánh:** đánh giá các baseline E1–E6 và U-Net E7; notebook có các bước audit, chuẩn hóa metric và đánh giá cuối.

---

## Bắt đầu

### 1. Lấy mã nguồn và cài các thư viện cơ bản

```bash
git clone https://github.com/haleduoc/MRI.git
cd MRI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` liệt kê các thư viện ảnh và dữ liệu cơ bản. Một số notebook còn dùng PyTorch, scikit-learn và các thư viện khác; cài thêm dependency phù hợp với notebook và môi trường phần cứng trước khi chạy. Các phiên bản dependency hiện chưa được khóa trong file requirements.

### 2. Đặt dữ liệu BraTS2020

Đặt TrainingData theo cấu trúc được Module 1 mặc định tìm:

```text
data/
└── archive/
    └── BraTS2020_TrainingData/
        └── MICCAI_BraTS2020_TrainingData/
            └── ... NIfTI patient files ...
```

Thư mục `data/` được Git bỏ qua. Tải dữ liệu BraTS2020 riêng và tuân thủ điều khoản phân phối của nguồn dữ liệu. Nếu đặt dữ liệu ở vị trí khác, Module 1 hỗ trợ truyền đường dẫn bằng `--data-root`.

### 3. Chạy các bước đầu

Chạy kiểm kê dữ liệu:

```bash
python "modules/module 1/01: Kiểm kê dataset.py"
```

Sau khi kiểm tra các artifact đầu ra, chạy lần lượt các script Module 1–2 hoặc dùng `notebooks/module1.ipynb` và `notebooks/module2.ipynb`. Các bước sau phụ thuộc kết quả đã tạo ở bước trước. Notebook gộp Module 3–4 là `notebooks/buoi4_module3_4.ipynb`; script riêng cũng có trong `modules/module 3/` và `modules/module 4/`.

### 4. Module 5–7

Mở `modules/module5/Module5.ipynb`, `modules/module6/Module6.ipynb` và `modules/module7/module7.ipynb` trong môi trường tương ứng. Các notebook này tham chiếu dataset và backup Kaggle, và có thể yêu cầu GPU, checkpoint hoặc artifact do module trước tạo. Kiểm tra cell cấu hình đầu notebook và chạy theo thứ tự được ghi trong notebook; không giả định các đường dẫn `/kaggle/input` tồn tại trên máy cục bộ.

---

## Cấu trúc dự án

```text
MRI/
├── data/                         # Dataset cục bộ; không được Git theo dõi
├── docs/                         # Báo cáo PDF và DOCX
├── modules/
│   ├── module 1/                 # Kiểm kê, QA, chuẩn hóa và tạo WT
│   ├── module 2/                 # Chia bệnh nhân, tạo nhãn và chỉ mục lát
│   ├── module 3/                 # Khảo sát và áp dụng tiền xử lý
│   ├── module 4/                 # CNN phân loại lát và CAM
│   ├── module5/Module5.ipynb     # Huấn luyện U-Net A/B
│   ├── module6/Module6.ipynb     # Hậu xử lý, định vị và đánh giá
│   └── module7/module7.ipynb     # Baseline, E7 U-Net và so sánh
├── notebooks/
│   ├── module1.ipynb
│   ├── module2.ipynb
│   └── buoi4_module3_4.ipynb
├── results/
│   ├── module1/                  # Manifest, QA, WT và ảnh kiểm tra
│   ├── module2/                  # Split và chỉ mục lát
│   ├── module3/                  # Tiền xử lý và thống kê split
│   ├── module4/                  # Kết quả CNN
│   ├── module5/                  # Cấu hình, checkpoint và đánh giá
│   ├── module6/                  # Audit, metric và localization
│   └── module7/                  # Kết quả thực nghiệm và so sánh
├── .gitignore
├── feedback.md                  # Ghi chú rà soát dự án
└── requirements.txt             # Thư viện ảnh và dữ liệu cơ bản
```

---
