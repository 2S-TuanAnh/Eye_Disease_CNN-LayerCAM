# DATN: "Thiết kế và triển khai bộ tăng tốc mạng nơ-ron tích chập (CNN) trên nền tảng FPGA để phân loại bệnh về mắt"
## 1. Code Verilog
## File Verilog

### 1.1. Cấp hệ thống

| STT | Verilog | Mục đích |
|---|---|---|
| 1 | `TOP_CNN.v` | Module trên cùng, điều phối toàn bộ hệ thống. Chạy mạng CNN 1 trước; nếu kết quả là "Unknown" thì chạy tiếp CNN 2. Khi kết quả không phải "Unknown" hoặc "Normal", hệ thống chạy thêm LayerCAM để tạo bản đồ vùng ảnh ảnh hưởng đến kết quả. Cuối cùng gửi kết quả về máy tính. |
| 2 | `RESET_SYNCHRONIZER.v` | Xử lý tín hiệu reset để mạch khởi động ổn định. Đổi reset tích cực thấp thành tích cực cao, kích hoạt ngay khi nhấn nhưng chỉ nhả theo nhịp clock thông qua 2 flip-flop. |
| 3 | `TOP_CNN.ucf` | Tệp ràng buộc, không phải Verilog: gán chân vật lý của FPGA và khai báo clock 50 MHz. |

### 1.2. Nạp tham số lúc khởi động

Tham số của 2 mạng CNN được lưu trên thẻ SD. Khi khởi động, SD_LOADER chép chúng sang SDRAM một lần duy nhất. Trong quá trình chạy, CNN_RUNNER đọc tham số từ SDRAM.

| STT | Verilog | Mục đích |
|---|---|---|
| 4 | `SD_LOADER.v` | Đọc tham số từ thẻ SD loại SDHC qua giao tiếp SPI và ghi vào SDRAM. Kiểm tra dấu hiệu nhận dạng "FCNN" để chắc chắn thẻ chứa đúng dữ liệu, và báo mã lỗi nếu có sự cố. |
| 5 | `SDRAM_CONTROLLER.v` | Điều khiển chip SDRAM: khởi tạo, làm tươi dữ liệu định kỳ gọi là refresh, đọc và ghi từng từ 16 bit. |
| 6 | `SDRAM_SIM_MODEL.v` | Mô hình giả lập SDRAM dùng khi mô phỏng trên máy tính, thay cho bộ điều khiển và chip thật. Dữ liệu được nạp từ tệp hex. |

### 1.3. Giao tiếp với PC

| STT | Verilog | Mục đích |
|---|---|---|
| 7 | `UART_RECEIVER.v` | Nhận dữ liệu từ máy tính qua cổng nối tiếp UART, với 8 bit dữ liệu, không kiểm tra chẵn lẻ, 1 bit dừng. Xuất ra từng byte. |
| 8 | `HOST_INTERFACE.v` | Quản lý giao thức trao đổi với máy tính. Nhận ảnh 12288 byte sau byte báo hiệu 0xA5. Gửi lại các gói tin: sẵn sàng READY, lỗi ERROR, kết quả phân loại, và bản đồ CAM 16x16 nếu có. |
| 9 | `UART_TRANSMITTER.v` | Gửi từng byte về máy tính qua UART. |

### 1.4. Bộ xử lý CNN

CNN_RUNNER thực hiện toàn bộ mạng gồm 5 lớp tích chập conv, lớp gộp trung bình toàn cục GAP và lớp kết nối đầy đủ FC. Với mỗi lớp, ba khối phối hợp: PARAMETER_FETCHER nạp tham số, CONV_CONTROLLER điều khiển trình tự, COMPUTE_CORE thực hiện phép tính và thu gọn kết quả về 8 bit. LayerCAM tái sử dụng CONV_CONTROLLER và COMPUTE_CORE để chạy hai lớp conv theo chiều ngược. Chỉ số lớp trong thiết kế: 0–4 là conv, 5 là FC, 6–7 là conv ngược của LayerCAM.

| STT | Verilog | Mục đích |
|---|---|---|
| 10 | `CNN_RUNNER.v` | Khối chạy trọn vẹn một mạng CNN: xử lý ảnh qua các lớp và chọn lớp dự đoán. Khi được yêu cầu, chạy thêm LayerCAM. Chứa các bộ nhớ lưu kết quả trung gian của từng lớp. |
| 11 | `PARAMETER_FETCHER.v` | Lấy tham số từ SDRAM đưa vào bên trong chip, gồm: thông tin đầu file như nhận dạng, lớp Unknown/Normal, hệ số thu gọn kết quả; bảng tra ảnh đầu vào; bảng tham số LayerCAM; hệ số bias và trọng số chia theo nhóm 8 kênh; hàng trọng số FC cho LayerCAM. |
| 12 | `LAYER_CONFIG_ROM.v` | Bộ nhớ chỉ đọc chứa cấu hình của 8 lớp: kích thước, số kênh, có gộp pool hay không, số nhóm kênh, vị trí tham số. |
| 13 | `CONV_CONTROLLER.v` | Điều khiển việc tính một lớp: yêu cầu nạp trọng số theo từng nhóm, xác định vị trí dữ liệu cần đọc, xử lý phần viền padding, điều phối cộng dồn, gộp, thu gọn kết quả và ghi lại. |
| 14 | `COMPUTE_CORE.v` | Lõi tính toán gồm 8 đơn vị xử lý PE chạy song song. Mỗi PE thực hiện phép nhân-cộng dồn số nguyên 8 bit INT8 và có bộ nhớ trọng số riêng. Thực hiện gộp cực đại 2x2 gọi là max pool và chứa khối REQUANTIZER. |
| 15 | `REQUANTIZER.v` | Thu gọn kết quả tính 32 bit về 8 bit để tiết kiệm bộ nhớ, xử lý lần lượt từng kênh: nhân hệ số M0, dịch phải, cộng điểm không zero point, rồi giới hạn trong khoảng CLAMP_LOWER đến 255. |
| 16 | `LAYERCAM_CONTROLLER.v` | Điều khiển việc tạo bản đồ LayerCAM, cho biết vùng nào của ảnh ảnh hưởng nhiều nhất đến kết quả. Gồm các bước: tính gradient từ hàng FC, chạy hai lớp conv ngược là conv 5 và conv 4, rồi tạo bản đồ 16x16. |
| 17 | `REQUANTIZER_SERIAL.v` | Phiên bản thu gọn 32 bit về 8 bit dành cho LayerCAM, xử lý từng giá trị một. Không cộng zero point, giới hạn kết quả trong khoảng 0 đến 255. |

### 1.5. Bộ nhớ dùng chung

| STT | Verilog | Mục đích |
|---|---|---|
| 18 | `SIMPLE_DUAL_PORT_RAM.v` | Bộ nhớ RAM hai cổng: một cổng để ghi, một cổng để đọc theo nhịp clock. Dùng làm bộ nhớ ảnh, bộ nhớ kết quả trung gian, bộ nhớ trọng số và các bộ nhớ khác. |
## 2. Code Python
| STT | Python | Mục đích sử dụng |
|---|---|---|
| 1 | `CNN_Search_BN.py` | Tìm kiến trúc CNN, huấn luyện FP32, QAT và xuất INT8 cho Hospital_A và Hospital_B. Xuất thêm file mem cho FPGA. |
| 2 | `cam_best_cnn_v3.py` | Tính LayerCAM FP32 và INT8 cho CNN tốt nhất. Xuất tham số LayerCAM cho phần cứng. |
| 3 | `pack_sd_image.py` | Đóng gói tham số của 2 CNN và LayerCAM thành `sd_image.bin` để nạp vào SD để cấu hình mạng trên FPGA. |
| 4 | `make_test_images.py` | Tạo ảnh test 64x64 và kết quả mong đợi theo từng lớp, theo cascade và theo CAM. Dùng mô hình numpy bit-exact. |
| 5 | `host_gui.py` | Giao diện trên PC. Gửi ảnh cho FPGA qua UART, nhận kết quả phân loại và hiện bản đồ nhiệt LayerCAM. |

## 3. Kết quả

Hình dưới đây là kết quả chạy trên FPGA cho 7 loại bệnh về mắt. Mỗi ảnh gồm hai phần: bên trái là ảnh đáy mắt đầu vào, bên phải là bản đồ nhiệt LayerCAM chồng lên ảnh. Vùng màu đỏ và vàng là vùng ảnh ảnh hưởng nhiều nhất đến kết quả phân loại.
| STT | Bệnh | Ảnh gốc và bản đồ LayerCAM |
|---|---|---|
| 1 | Cataract (đục thủy tinh thể) | ![Cataract](Result/Cataract_0853_cam.png) |
| 2 | Disc Edema (phù gai thị) | ![Disc Edema](Result/Disc_Edema_0956_cam.png) |
| 3 | Glaucoma (tăng nhãn áp) | ![Glaucoma](Result/Glaucoma_0921_cam.png) |
| 4 | Macular Scar (sẹo hoàng điểm) | ![Macular Scar](Result/Macular_Scar_0854_cam.png) |
| 5 | Myopia (cận thị) | ![Myopia](Result/Myopia_0985_cam.png) |
| 6 | Retinal Detachment (bong võng mạc) | ![Retinal Detachment](Result/Retinal_Detachment_1048_cam.png) |
| 7 | Retinitis Pigmentosa (viêm võng mạc sắc tố) | ![Retinitis Pigmentosa](Result/Retinitis_Pigmentosa_0937_cam.png) |

### 4. Tài liệu tham khảo
Tài liệu tham khảo: [GG Drive](https://drive.google.com/drive/folders/1mOy0b1BFljITcmMilCEZlqIpLzcXy4iq?usp=sharing)
