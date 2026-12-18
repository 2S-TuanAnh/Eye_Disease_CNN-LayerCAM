# DATN: Eye_Disease_CNN-LayerCAM
## 1. Code Verilog
## 2. Code Python
| STT | Python | Mục đích sử dụng |
|---|---|---|
| 1 | `CNN_Search_BN.py` | Tìm kiến trúc CNN, huấn luyện FP32, QAT và xuất INT8 cho Hospital_A và Hospital_B. Xuất thêm file mem cho FPGA. |
| 2 | `cam_best_cnn_v3.py` | Tính LayerCAM FP32 và INT8 cho CNN tốt nhất. Xuất tham số LayerCAM cho phần cứng. |
| 3 | `pack_sd_image.py` | Đóng gói tham số của 2 CNN và LayerCAM thành `sd_image.bin` để nạp vào SD để cấu hình mạng trên FPGA. |
| 4 | `make_test_images.py` | Tạo ảnh test 64x64 và kết quả mong đợi theo từng lớp, theo cascade và theo CAM. Dùng mô hình numpy bit-exact. |
| 5 | `host_gui.py` | Giao diện trên PC. Gửi ảnh cho FPGA qua UART, nhận kết quả phân loại và hiện bản đồ nhiệt LayerCAM. |
