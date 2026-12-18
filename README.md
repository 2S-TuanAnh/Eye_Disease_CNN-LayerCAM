# DATN: Eye_Disease_CNN-LayerCAM
## 1. Code Verilog
### 1.1. Cấp hệ thống
 
TOP_CNN nối tất cả các khối và điều khiển cascade. RESET_SYNCHRONIZER cấp reset sạch cho toàn hệ thống.
 
| STT | File | Mục đích | Kết nối |
|---|---|---|---|
| 1 | `TOP_CNN.v` | Module top. Điều khiển cascade: chạy CNN 1, nếu ra Unknown thì chạy CNN 2, sau đó gửi kết quả về PC. | Cha: không có. Con: các module còn lại. Cổng ngoài: UART, SD SPI, SDRAM, CLK, RESET_N. |
| 2 | `RESET_SYNCHRONIZER.v` | Đồng bộ reset với clock bằng 2 flip-flop. Tránh lỗi metastability. | Cha: TOP_CNN. Vào: RESET_N. Ra: RST. |
 
### 1.2. Nạp tham số lúc khởi động
 
Thẻ SD chứa tham số của 2 CNN. SD_LOADER đọc thẻ và ghi vào SDRAM qua SDRAM_CONTROLLER. Sau đó CNN_RUNNER đọc tham số từ SDRAM.
 
| STT | File | Mục đích | Kết nối |
|---|---|---|---|
| 3 | `SD_LOADER.v` | Khởi tạo thẻ SD qua SPI, đọc 256 sector và ghi vào SDRAM. Chạy một lần lúc khởi động. | Cha: TOP_CNN. Vào: SD_MISO. Ra: SD_CS_N, SD_CLK, SD_MOSI và yêu cầu ghi SDRAM. |
| 4 | `SDRAM_CONTROLLER.v` | Điều khiển chip SDRAM. Khởi tạo, refresh và đọc ghi từng từ 16 bit. | Cha: TOP_CNN. Vào: yêu cầu đọc ghi từ SD_LOADER hoặc CNN_RUNNER. Ra: dữ liệu đọc và tín hiệu chân SDRAM. |
| 5 | `SDRAM_SIM_MODEL.v` | Mô hình SDRAM chỉ dùng khi mô phỏng. Nạp dữ liệu từ file hex. | Cha: testbench. Cùng giao diện chân SDRAM với chip thật. |
 
### 1.3. Giao tiếp với PC
 
PC gửi ảnh qua UART. HOST_INTERFACE ghi ảnh vào RAM ảnh. Khi CNN chạy xong, HOST_INTERFACE gửi kết quả về PC.
 
| STT | File | Mục đích | Kết nối |
|---|---|---|---|
| 6 | `UART_RECEIVER.v` | Nhận bit nối tiếp UART 8N1 và xuất từng byte. | Cha: TOP_CNN. Vào: chân RX. Ra: RX_BYTE và RX_BYTE_VALID tới HOST_INTERFACE. |
| 7 | `HOST_INTERFACE.v` | Xử lý giao thức với PC. Nhận ảnh 12288 byte sau byte 0xA5. Gửi gói READY, ERROR, kết quả phân loại và bản đồ CAM. | Cha: TOP_CNN. Vào: RX_BYTE, kết quả từ CNN_RUNNER. Ra: ghi RAM ảnh, TX_BYTE. |
| 8 | `UART_TRANSMITTER.v` | Nhận từng byte và gửi ra UART 8N1. | Cha: TOP_CNN. Vào: TX_BYTE từ HOST_INTERFACE. Ra: chân TX. |
 
### 1.4. Bộ xử lý CNN
 
CNN_RUNNER điều phối cả bộ xử lý. Mỗi lớp chạy theo chuỗi: PARAMETER_FETCHER nạp tham số, CONV_CONTROLLER điều khiển, COMPUTE_CORE tính, REQUANTIZER đưa về 8 bit. LayerCAM chạy sau khi có kết quả phân loại.
 
| STT | File | Mục đích | Kết nối |
|---|---|---|---|
| 9 | `CNN_RUNNER.v` | Chạy một CNN hoàn chỉnh gồm 5 lớp conv, GAP và FC, rồi chạy LayerCAM. Chứa các RAM đặc trưng. | Cha: TOP_CNN. Vào: START_CNN, dữ liệu ảnh, dữ liệu SDRAM. Ra: logit, lớp dự đoán, CAM. |
| 10 | `PARAMETER_FETCHER.v` | Đọc tham số từ SDRAM vào bộ nhớ trong chip. Gồm header, hệ số requantize, LUT đầu vào, bias, trọng số và hàng FC. | Cha: CNN_RUNNER. Vào: dữ liệu SDRAM. Ra: ghi bias và trọng số vào COMPUTE_CORE, ghi LUT đầu vào. |
| 11 | `LAYER_CONFIG_ROM.v` | ROM tra cứu cấu hình theo chỉ số lớp. Cho biết kích thước, số kênh, bật tắt pool và vị trí tham số. | Cha: CONV_CONTROLLER. Vào: LAYER_INDEX. Ra: tham số cấu hình lớp. |
| 12 | `CONV_CONTROLLER.v` | FSM điều khiển một lớp. Sinh địa chỉ đọc ảnh và trọng số, xử lý padding, điều khiển cộng dồn và pool, ghi kết quả. | Cha: CNN_RUNNER. Vào: START_LAYER. Ra: địa chỉ đọc, tín hiệu điều khiển COMPUTE_CORE, ghi RAM đặc trưng. |
| 13 | `COMPUTE_CORE.v` | Lõi tính toán gồm 8 PE. Mỗi PE nhân cộng dồn INT8 và có RAM trọng số riêng. Thực hiện max pool 2x2. | Cha: CNN_RUNNER. Vào: pixel, trọng số, tín hiệu điều khiển. Ra: tổng cộng dồn tới REQUANTIZER. |
| 14 | `REQUANTIZER.v` | Đưa 8 giá trị 32 bit về 8 bit song song. Nhân M0, dịch phải, cộng zero point, giới hạn 0 đến 255. | Cha: COMPUTE_CORE. Vào: 8 giá trị cộng dồn 32 bit. Ra: REQUANT_BYTE 8 bit. |
| 15 | `LAYERCAM_CONTROLLER.v` | FSM tính LayerCAM. Tính gradient ngược qua lớp 5 và lớp 4, sau đó tạo bản đồ CAM 16x16. | Cha: CNN_RUNNER. Vào: START_LAYERCAM, đặc trưng và vị trí max pool. Ra: gradient và CAM_WRITE_DATA. |
| 16 | `REQUANTIZER_SERIAL.v` | Requantize từng giá trị bằng nhân dịch cộng, tốn ít tài nguyên. Không cộng zero point. | Cha: LAYERCAM_CONTROLLER. Vào: ACCUMULATOR_INPUT 32 bit. Ra: REQUANT_BYTE 8 bit. |
 
### 1.5. Bộ nhớ dùng chung
 
| STT | File | Mục đích | Kết nối |
|---|---|---|---|
| 17 | `SIMPLE_DUAL_PORT_RAM.v` | RAM hai cổng, một cổng ghi và một cổng đọc. Dùng cho RAM ảnh, RAM đặc trưng, RAM trọng số và các RAM khác. | Cha: TOP_CNN, CNN_RUNNER, COMPUTE_CORE. Cổng ghi và cổng đọc độc lập. |
## 2. Code Python
| STT | Python | Mục đích sử dụng |
|---|---|---|
| 1 | `CNN_Search_BN.py` | Tìm kiến trúc CNN, huấn luyện FP32, QAT và xuất INT8 cho Hospital_A và Hospital_B. Xuất thêm file mem cho FPGA. |
| 2 | `cam_best_cnn_v3.py` | Tính LayerCAM FP32 và INT8 cho CNN tốt nhất. Xuất tham số LayerCAM cho phần cứng. |
| 3 | `pack_sd_image.py` | Đóng gói tham số của 2 CNN và LayerCAM thành `sd_image.bin` để nạp vào SD để cấu hình mạng trên FPGA. |
| 4 | `make_test_images.py` | Tạo ảnh test 64x64 và kết quả mong đợi theo từng lớp, theo cascade và theo CAM. Dùng mô hình numpy bit-exact. |
| 5 | `host_gui.py` | Giao diện trên PC. Gửi ảnh cho FPGA qua UART, nhận kết quả phân loại và hiện bản đồ nhiệt LayerCAM. |
