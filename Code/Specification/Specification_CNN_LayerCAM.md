# Đặc tả kỹ thuật: Hệ thống cascade 2 CNN + LayerCAM trên FPGA

| Mục | Nội dung |
|---|---|
| Nền tảng | Board AX309, FPGA Spartan-6 XC6SLX9 |
| Đối tượng đọc | Kỹ sư viết RTL |
| Tham chiếu chuẩn | Mô hình Python (golden model), gồm phần tính CNN và phần tính LayerCAM |
| Tiêu chí chấp nhận tối thượng | Đầu ra phần cứng **khớp từng bit** với mô hình Python tham chiếu |

## 1. Phạm vi và mục tiêu

### 1.1 Chức năng hệ thống

| ID | Yêu cầu |
|---|---|
| SYS-01 | PC gửi ảnh RGB 64x64 đã resize qua UART. FPGA PHẢI chạy **CNN 1** trên ảnh đó. |
| SYS-02 | Nếu CNN 1 cho kết quả `Unknown`, FPGA PHẢI chạy **CNN 2** trên cùng ảnh. |
| SYS-03 | Sau khi có kết quả cuối, nếu lớp cuối **không phải Unknown và không phải Normal**, FPGA PHẢI chạy **LayerCAM** để tạo bản đồ nhiệt 16x16. |
| SYS-04 | FPGA chỉ gửi kết quả về PC **sau khi** LayerCAM (nếu có) đã hoàn tất. |
| SYS-05 | Hai CNN PHẢI dùng chung một kiến trúc. Chúng chỉ khác: trọng số, hệ số requant, zero-point, bảng LUT đầu vào và tham số LayerCAM. |
| SYS-06 | Toàn bộ tham số PHẢI nằm trên thẻ SD và được chép vào SDRAM lúc khởi động. |
| SYS-07 | Kiến trúc PHẢI là **tuần tự, dùng lại khối**: một bộ tính conv duy nhất chạy lần lượt mọi lớp, kể cả FC và hai lớp conv ngược của LayerCAM. |

### 1.2 Ràng buộc thiết kế

| ID | Ràng buộc |
|---|---|
| CON-01 | Công cụ: ISE 14.7, tổng hợp bằng XST. |
| CON-02 | Ngôn ngữ: Verilog-2001. KHÔNG ĐƯỢC dùng SystemVerilog. |
| CON-03 | Một clock duy nhất 50 MHz, reset đồng bộ. |
| CON-04 | Cổng dạng mảng PHẢI dùng vector phẳng. |
| CON-05 | Ngoại vi sử dụng: UART, thẻ SD, SDRAM, 4 LED, nút reset. Chân theo tài liệu board AX309. |

## 2. Quy trình phát triển

| ID | Yêu cầu |
|---|---|
| DEV-01 | PHẢI làm bản **chạy đúng trước, tối ưu sau**. |
| DEV-02 | Bản chưa tối ưu ước tính khoảng 2,2M chu kỳ mỗi CNN (44 ms) và khoảng 0,4M chu kỳ cho LayerCAM. |
| DEV-03 | Việc tối ưu (mục 12) chỉ được bắt đầu khi bản gốc đã khớp golden trong mô phỏng. |

## 3. Kiến trúc hệ thống

### 3.1 Cây module (12 module)

```
TOP
├─ M01  Nhận UART
├─ M02  Gửi UART
├─ M03  Giao tiếp PC: nhận ảnh, gửi kết quả và CAM
├─ M04  Nạp thẻ SD: chép SD → SDRAM, chạy 1 lần lúc khởi động
├─ M05  Điều khiển SDRAM
├─ M06  RAM ảnh
├─ M07  Bộ chạy CNN: chạy 1 CNN, có thêm chế độ LayerCAM
│   ├─ M08  Nạp tham số: SDRAM → header, LUT, bias, trọng số
│   ├─ M09  Điều khiển conv: vòng lặp một lớp
│   ├─ M10  Bộ tính conv: 8 PE, max-pool, requant
│   ├─ M11  Điều khiển LayerCAM
│   ├─ (các RAM nội bộ, xem mục 8)
│   └─ (GAP và argmax)
└─ M12  FSM cascade
```

### 3.2 Chức năng từng module

| Module | Chức năng |
|---|---|
| M01 Nhận UART | Đồng bộ tín hiệu vào bằng 2 flip-flop, lấy mẫu giữa bit, trả ra từng byte. |
| M02 Gửi UART | Nhận từng byte và phát đi. |
| M03 Giao tiếp PC | **Nhận**: chờ `0xA5`, rồi ghi 12.288 byte vào RAM ảnh, có timeout. **Gửi**: `0x55`, `0xEE`, khung kết quả, rồi 256 byte CAM nếu có. |
| M04 Nạp thẻ SD | Một FSM làm 3 việc nối tiếp: (1) giao tiếp SPI mode 0; (2) khởi tạo thẻ, gồm 80 xung chậm ~400 kHz, CMD0, CMD8, lặp CMD55 + ACMD41, CMD58 để kiểm tra SDHC, rồi chuyển clock nhanh ~6 MHz; (3) đọc 256 sector bằng CMD17, ghép 2 byte thành 1 từ 16 bit, ghi vào SDRAM từ địa chỉ 0. |
| M05 Điều khiển SDRAM | Khởi tạo: chờ 200 µs, precharge, 2 lần refresh, nạp mode register. Sau đó refresh định kỳ và đọc/ghi từng từ. Clock SDRAM ngược pha với clock chính bằng ODDR2. Chân dữ liệu dùng tri-state. **Đây là module khó nhất, PHẢI test riêng.** |
| M06 RAM ảnh | RAM 8 bit theo mục 8. |
| M07 Bộ chạy CNN | Chạy trọn 1 CNN: nạp tham số, lớp 0 đến 4, GAP, FC, argmax. Có thêm chế độ chạy LayerCAM. |
| M08 Nạp tham số | Đọc byte liên tiếp từ SDRAM, tách mỗi từ 16 bit thành 2 byte, chia ra header, LUT, bias, trọng số của 8 PE và hàng FC. |
| M09 Điều khiển conv | Chạy vòng lặp ở mục 9. Chứa bảng hằng số từng lớp (mục 5.1 và 7.4). Sinh địa chỉ đọc, địa chỉ trọng số, tín hiệu điều khiển và địa chỉ ghi. |
| M10 Bộ tính conv | 8 PE, mỗi PE thực hiện `acc += (pixel − zp) × trọng_số` có dấu bằng DSP48A1. Có bộ max-pool với 8 thanh ghi max, ghi nhớ vị trí thắng, và bộ requant. |
| M11 Điều khiển LayerCAM | Điều khiển 4 bước ở mục 6.3. Có 1 requant tuần tự riêng dùng shift-add (không dùng DSP) và 1 bộ nhân-cộng cho CAM. |
| M12 FSM cascade | Xem 3.3. |
| TOP | Nối mọi module. Chọn quyền truy cập SDRAM giữa M04 (lúc khởi động) và M07 (lúc chạy). Chứa M12. |

### 3.3 FSM cascade

Thứ tự trạng thái:

1. Khởi tạo SDRAM
2. Chép SD → SDRAM
3. Báo sẵn sàng
4. Chờ ảnh
5. Chạy CNN 1
6. Kiểm tra kết quả
7. Chạy CNN 2 nếu cần, rồi kiểm tra
8. Xét xem có cần CAM không
9. Chạy LayerCAM nếu cần
10. Gửi kết quả
11. Quay lại bước 4

### 3.4 Đường dữ liệu lớp 1

| ID | Yêu cầu |
|---|---|
| DP-01 | Ở lớp 1, pixel đi theo đường: RAM ảnh → LUT → bộ tính conv, **thêm 1 chu kỳ trễ**. |
| DP-02 | Các lớp khác đọc thẳng từ feature RAM. |

## 4. Đặc tả số học (khớp từng bit)

### 4.1 Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| `x` | Pixel uint8, lấy sau LUT ở lớp 1 hoặc đọc từ feature map |
| `w` | Trọng số int8 |
| `zp_in`, `zp_out` | Zero-point vào/ra, lấy theo từng lớp trong header |
| `acc` | Bộ tích lũy int32 có dấu |

### 4.2 Các phép tính

| ID | Yêu cầu |
|---|---|
| AR-01 | **Tích lũy:** `acc = bias + Σ (x − zp_in) × w`. `acc` là int32 có dấu, \|acc\| < 2^30. Giá trị `(x − zp_in)` có dấu, rộng 9 bit. |
| AR-02 | **Padding:** PHẢI bỏ qua hẳn vị trí kernel nằm ngoài ảnh (không cộng, không tốn chu kỳ). KHÔNG ĐƯỢC nạp giá trị 0 cho pixel, vì `zp_in` của lớp 1 là 127 chứ không phải 0. Quy tắc này áp dụng cả cho lớp ngược. |
| AR-03 | **MaxPool:** PHẢI lấy max của 4 giá trị `acc` có dấu, **trước khi requant**. Mỗi vị trí trong khối 2x2 PHẢI nạp lại bias. |
| AR-04 | **Vị trí thắng** (0 đến 3) `= row%2 × 2 + col%2`, với `row`, `col` là tọa độ trước pool. So sánh `>` nghiêm ngặt, nên khi hòa PHẢI giữ vị trí đầu. |
| AR-05 | **Requant:** `value = (acc × M0 + 2^(SHIFT−1)) >>> SHIFT`, sau đó `y = value + zp_out`. |
| AR-06 | Phép `acc × M0` PHẢI dùng 64 bit có dấu. Dịch phải PHẢI là **dịch số học**. |
| AR-07 | Kẹp `y` vào khoảng `[cận_dưới, 255]` trên giá trị rộng. KHÔNG ĐƯỢC cắt bit trước khi kẹp. |
| AR-08 | **GAP:** `gap[c] = (tổng 64 pixel của kênh c + 32) >> 6`, với c từ 0 đến 47. |
| AR-09 | **FC:** tính như AR-01 và AR-05, đầu vào là `gap`, `zp_out = 127`, không ReLU. Kết quả là 5 logit uint8. |
| AR-10 | **Argmax** trên 5 logit. Khi hòa PHẢI lấy chỉ số nhỏ nhất. |

### 4.3 Cận dưới của phép kẹp (AR-07)

| Loại lớp | Cận dưới |
|---|---|
| Conv có ReLU | `zp_out` |
| FC (không ReLU) | 0 |
| Lớp ngược (BWD1, BWD2) | 1 |

## 5. Kiến trúc CNN

### 5.1 Các lớp forward

Mọi conv là 3x3, pad 1, stride 1. BatchNorm đã được gộp vào trọng số và bias. Có **8 PE chạy song song**, mỗi PE tính một kênh ra, nên mỗi lớp được tính theo **từng nhóm 8 kênh ra**.

| Lớp (chỉ số) | Ảnh vào | Kênh vào → ra | MaxPool 2x2 | Số nhóm | Đọc từ → ghi vào |
|---|---|---|---|---|---|
| Conv1 (0) | 64x64 | 3 → 16 | Có | 2 | Ảnh qua LUT → Feature A |
| Conv2 (1) | 32x32 | 16 → 24 | Có | 3 | A → B |
| Conv3 (2) | 16x16 | 24 → 24 | Có | 3 | B → A, ghi thêm bản sao cho LayerCAM |
| Conv4 (3) | 8x8 | 24 → 32 | Không | 4 | A → B |
| Conv5 (4) | 8x8 | 32 → 48 | Không | 6 | B → A |
| GAP | 8x8 | 48 | | | A → bộ nhớ GAP |
| FC (5) | 1 | 48 → 5, đệm lên 8 | Không | 1 | GAP → bộ nhớ logit |

| ID | Yêu cầu |
|---|---|
| NET-01 | **Ping-pong:** mỗi lớp đọc từ bộ nhớ này, ghi sang bộ nhớ kia. |
| NET-02 | RAM ảnh KHÔNG ĐƯỢC ghi đè cho đến khi cả cascade xong, vì CNN 2 dùng lại ảnh. |
| NET-03 | **Địa chỉ feature map** `= (row × kích_thước + col) × số_kênh + chỉ_số_kênh`. Với ảnh, kênh 0, 1, 2 lần lượt là R, G, B. |
| NET-04 | **FC** dùng lại đúng bộ tính conv. Chỉ có 1 vị trí, không padding, không ReLU. Kênh ra 5 đến 7 là đệm 0, được ghi vào nhưng bỏ qua. |
| NET-05 | Ở **Conv3**, mỗi lần ghi đầu ra PHẢI ghi song song: (a) bản sao vào RAM bản sao pool Conv3; (b) mã vị trí thắng vào RAM mã vị trí thắng. Việc này PHẢI làm cho mọi ảnh và cả hai CNN, vì chưa biết có cần CAM hay không. |

### 5.2 Hai lớp conv ngược của LayerCAM

LayerCAM đi ngược từ logit qua Conv5 và Conv4 để tới đầu ra của Conv3. Hai lớp này dùng lại đúng bộ tính conv, chỉ đổi tham số.

| Lớp ngược (chỉ số) | Ảnh vào | Kênh vào → ra | Số nhóm | Đọc từ → ghi vào |
|---|---|---|---|---|
| BWD1, qua Conv5 (6) | 8x8 | 48 → 32 | 4 | Gradient A → Gradient B, có mask ReLU của Conv4 |
| BWD2, qua Conv4 (7) | 8x8 | 32 → 24 | 3 | Gradient B → Gradient A |

## 6. Đặc tả LayerCAM

### 6.1 Điều kiện chạy

| ID | Yêu cầu |
|---|---|
| CAM-01 | Sau khi có kết quả cuối, nếu có CNN quyết định và lớp đó khác Normal (của chính CNN đó) thì PHẢI chạy LayerCAM với `cls` là lớp đó. |
| CAM-02 | CNN chạy sau cùng luôn là CNN quyết định, nên các RAM feature, GAP, logit và header đang giữ đúng dữ liệu của nó. **KHÔNG ĐƯỢC chạy lại forward.** |
| CAM-03 | Hàng FC lấy theo lớp của **CNN quyết định**, không mặc định là CNN 1. |

### 6.2 Công thức

Gradient được lưu dạng `g + 128`.

```
dz5 = (A5 > 0) ? Wfc[cls, kênh] : 0                                   // 8x8x48
g5  = clamp( (convT[dz5, W5] × M0_6 + 2^(S_6−1)) >> S_6, −127, 127 )  // 8x8x32
dz4 = (A4 > 0) ? g5 : 0
g4  = clamp( (convT[dz4, W4] × M0_7 + 2^(S_7−1)) >> S_7, −127, 127 )  // 8x8x24, không mask

cam_acc[r][c] = Σ_kênh ( (mã_thắng == r%2 × 2 + c%2) ? max(g4, 0) × pool3 : 0 )   // 16x16
cam_u8        = clamp( (cam_acc × CAM_M0 + 2^(CAM_S−1)) >> CAM_S, 0, 255 )
```

| ID | Yêu cầu |
|---|---|
| CAM-04 | `convT` là conv xuôi thường của PE, vì trọng số đã được lật và hoán vị sẵn trong file SD. |
| CAM-05 | Phép so `A > 0` PHẢI làm trực tiếp trên giá trị uint8, vì `zp_out = 0` ở Conv3 đến Conv5. |
| CAM-06 | KHÔNG dùng buffer unpool. Gradient chỉ khác 0 tại vị trí thắng của pool, và ở đó giá trị Conv3 đúng bằng đầu ra pool. |
| CAM-07 | **Mã hóa có dấu:** gradient lưu dạng `g + 128` và dùng `zp_in = 128` để PE giữ nguyên. Đầu ra lớp 6 và 7 dùng `zp_out = 128`, kẹp trong khoảng 1 đến 255 (tương đương kẹp −127 đến 127). |
| CAM-08 | `cam_acc` cộng dồn bằng int32, giá trị tối đa khoảng 7,8e5. |
| CAM-09 | Mask ReLU chỉ áp ở BWD1 (theo Conv4). BWD2 **KHÔNG** mask theo Conv3. |

### 6.3 Bốn bước thực thi

| Bước | Nội dung |
|---|---|
| 1. Chuẩn bị `dz5` | Nạp hàng FC vào RAM GAP. Sau đó với `i` từ 0 đến 3071, ghi vào Gradient A byte `GAP[i % 48] + 128` nếu `Feature_A[i] > 0`, ngược lại ghi `128`. Kênh nằm nhanh nhất trong địa chỉ RAM nên `dz5[i]` dùng kênh `i % 48`. |
| 2. BWD1 | Đọc Gradient A, ghi Gradient B. Khi ghi tại địa chỉ `a`: nếu `Feature_B[a] == 0` thì ghi `128`, ngược lại ghi giá trị requant. |
| 3. BWD2 | Đọc Gradient B, ghi Gradient A. Không mask. |
| 4. CAM | Với mỗi vị trí `(r, c)` trong 16x16, duyệt 24 kênh. Địa chỉ chung cho Gradient A, bản sao pool và mã vị trí thắng là `((r>>1) × 8 + (c>>1)) × 24 + kênh`. Cộng dồn theo công thức ở 6.2, requant, ghi vào RAM CAM. |

### 6.4 Tham số lớp ngược (từ header khối CNN)

| ID | Yêu cầu |
|---|---|
| CAM-10 | BWD1 và BWD2 PHẢI chạy đúng vòng lặp ở mục 9, với: không pool, ảnh 8x8, `zp_in = 128`, `zp_out = 128`, ReLU = 0, cận dưới = 1, bias toàn 0. |
| CAM-11 | Điểm khác duy nhất giữa BWD1 và vòng lặp chuẩn là nguồn/đích RAM và mask khi ghi (bước 2 ở 6.3). |
| CAM-12 | Requant của LayerCAM dùng bộ shift-add tuần tự riêng (M11), không dùng DSP. |

## 7. Giao thức UART

### 7.1 Thông số vật lý

| Thông số | Giá trị |
|---|---|
| Khung | 8N1 |
| Tốc độ chính | 1 Mbaud (50 MHz chia 50) |
| Tốc độ thử nghiệm | 115200 baud (50 MHz chia 434), có thể đổi để thử |

### 7.2 PC → FPGA

| ID | Yêu cầu |
|---|---|
| UART-01 | Khung ảnh gồm byte `0xA5`, theo sau là 12.288 byte ảnh. |
| UART-02 | Ảnh theo thứ tự hàng, mỗi pixel gồm R, G, B. |
| UART-03 | Nếu im lặng quá 100 ms giữa hai byte, FPGA PHẢI bỏ khung và chờ lại `0xA5`. |

### 7.3 FPGA → PC lúc khởi động

| Byte | Ý nghĩa |
|---|---|
| `0x55` | Sẵn sàng |
| `0xEE` + mã lỗi | Có lỗi. Mã 1: khởi tạo SD lỗi. Mã 2: đọc sector lỗi. Mã 3: sai magic. |

### 7.4 FPGA → PC: khung kết quả

Dài **14 byte**, hoặc **270 byte** nếu có CAM.

| Byte | Nội dung |
|---|---|
| 0 | `0xAA` |
| 1 | Nguồn quyết định: `0x01` = CNN 1, `0x02` = CNN 2, `0x00` = Unknown cuối cùng |
| 2 | Chỉ số lớp đã quyết định, hoặc `0xFF` nếu Unknown cuối |
| 3..7 | 5 logit của CNN 1 |
| 8..12 | 5 logit của CNN 2 (bằng 0 nếu CNN 2 không chạy) |
| 13 | Cờ CAM: `0x01` = có CAM theo sau, `0x00` = không |
| 14..269 | Chỉ có khi cờ CAM = 1: 256 byte `cam_u8`, ma trận 16x16 theo thứ tự hàng |

### 7.5 Logic cascade và cờ CAM

| ID | Yêu cầu |
|---|---|
| CAS-01 | CNN 1 ra lớp khác Unknown thì dừng, CNN 1 là CNN quyết định. |
| CAS-02 | Ngược lại PHẢI chạy CNN 2. CNN 2 ra lớp khác Unknown thì CNN 2 quyết định. CNN 2 ra Unknown thì kết quả cuối là Unknown. |
| CAS-03 | Chỉ số lớp Unknown và Normal PHẢI lấy từ header của từng CNN, **KHÔNG hard-code**. |
| CAS-04 | Cờ CAM = 1 khi và chỉ khi có CNN quyết định **và** lớp đó khác Normal của chính CNN đó. |
| CAS-05 | Khung kết quả chỉ được gửi sau khi LayerCAM xong. |

### 7.6 Phân chia công việc với PC

| ID | Yêu cầu |
|---|---|
| PC-01 | PC phóng CAM 16x16 lên 64x64 bằng bilinear, chuẩn hóa, rồi phủ lên ảnh gốc, giống hàm vẽ trong Python. **FPGA không làm các bước này.** |
| PC-02 | PC PHẢI resize ảnh bằng đúng hàm block-average của Python và KHÔNG tăng cường ảnh. Sai một bit là kết quả lệch. |

### 7.7 LED

| LED | Ý nghĩa |
|---|---|
| LED 0 | Đã khởi động |
| LED 1 | Đang chạy CNN hoặc LayerCAM |
| LED 2 | Lỗi |
| LED 3 | Đảo trạng thái mỗi lần có kết quả |

## 8. Bộ nhớ

### 8.1 Bộ nhớ trong chip

Mọi bộ nhớ PHẢI dùng chung một loại RAM: rộng 8 bit, 1 cổng ghi, 1 cổng đọc, **đọc đồng bộ, trễ 1 chu kỳ**.

| Bộ nhớ | Độ sâu (byte) | Ghi chú |
|---|---|---|
| Ảnh | 12.288 | Ảnh thô |
| Feature A | 16.384 | |
| Feature B | 6.144 | |
| LUT đầu vào | 768 | Địa chỉ `kênh × 256 + pixel_thô` |
| Trọng số (8 cái, mỗi PE một cái) | 1.024 | Chia 2 bank, mỗi bank 512, để nạp trước nhóm kế. BWD1 cần 432 byte mỗi PE |
| GAP | 64 | Dùng 48. Sau khi có logit thì giữ hàng FC cho LayerCAM |
| Logit | 8 | Dùng 5 |
| Gradient A | 3.072 | |
| Gradient B | 2.048 | |
| Bản sao đầu ra pool Conv3 | 1.536 | 8x8x24 |
| Mã vị trí thắng pool Conv3 | 1.536 | Giá trị 0 đến 3, cùng địa chỉ với bản sao ở trên |
| CAM | 256 | 16x16 |

- Bias nằm trong 8 thanh ghi 32 bit của bộ tính conv.
- Ước tính dùng khoảng 25 trên 32 khối BRAM18.

### 8.2 Định dạng thẻ SD

| ID | Yêu cầu |
|---|---|
| SD-01 | Dữ liệu ghi dạng **sector thô**, không dùng FAT, trên thẻ SDHC. **Cảnh báo:** ghi thô sẽ xóa dữ liệu trên thẻ. |
| SD-02 | Mỗi CNN chiếm 64 KB = 128 sector. Sector 0 đến 127 là CNN 1, sector 128 đến 255 là CNN 2. Tổng **131.072 byte**. |
| SD-03 | Lúc khởi động, FPGA PHẢI đọc đủ **256 sector** và chép nguyên khối vào SDRAM từ byte 0. |

### 8.3 Bố cục SDRAM

| ID | Yêu cầu |
|---|---|
| MEM-01 | Từ SDRAM rộng 16 bit. Byte chẵn nằm ở nửa thấp, byte lẻ nằm ở nửa cao. |
| MEM-02 | Địa chỉ nền (tính theo byte): CNN 1 tại `0x0000`, CNN 2 tại `0x10000`. |

### 8.4 Bố cục một khối CNN (65.536 byte, little-endian)

| Offset | Nội dung |
|---|---|
| `0x000` | Header: magic "FCNN", mã CNN, chỉ số lớp Unknown, số lớp (bằng 5), chỉ số lớp Normal (bằng `0xFF` nếu không có) |
| `0x008` | Bảng 6 lớp forward, mỗi lớp 8 byte: `M0` (u32), rồi `SHIFT`, `ZP_IN`, `ZP_OUT`, `RELU`, mỗi cái 1 byte. Lớp 0 đến 4 là conv, lớp 5 là FC |
| `0x200` | LUT đầu vào 3x256 byte theo thứ tự R, G, B. Chỉ số là pixel thô 0 đến 255 |
| `0x600` | Dữ liệu các lớp forward, xếp liền, không đệm, kết thúc ở `0x7E50` |
| `0x8000` | Bảng lớp ngược gồm 3 mục, mỗi mục 8 byte. Mục 1 là BWD1, mục 2 là BWD2 (mỗi mục gồm `M0`, `SHIFT`, `ZP_IN=128`, `ZP_OUT=128`, ReLU=0). Mục 3 là CAM (`M0`, `SHIFT`) |
| `0x8100` | Trọng số BWD1 |
| `0xB780` | Trọng số BWD2 |

### 8.5 Khối nhóm (một nhóm = 8 kênh ra)

Cấu trúc một khối nhóm:

1. 8 bias int32 chiếm 32 byte.
2. Trọng số của PE0 đến PE7. Mỗi PE có `kênh_vào × 9` byte int8, thứ tự `[kênh vào][hàng kernel][cột kernel]`.

Kích thước một khối nhóm `= 32 + 8 × kênh_vào × 9` byte.

| ID | Yêu cầu |
|---|---|
| BLK-01 | Với FC, PE5 đến PE7 PHẢI được đệm 0. |
| BLK-02 | Với lớp ngược, 32 byte bias PHẢI **toàn 0**. |

### 8.6 Vị trí dữ liệu từng lớp

| Lớp | Offset từ nền CNN | Byte mỗi khối nhóm | Số nhóm |
|---|---|---|---|
| 0 (Conv1) | `0x0600` | 248 | 2 |
| 1 (Conv2) | `0x07F0` | 1184 | 3 |
| 2 (Conv3) | `0x15D0` | 1760 | 3 |
| 3 (Conv4) | `0x2A70` | 1760 | 4 |
| 4 (Conv5) | `0x45F0` | 2336 | 6 |
| 5 (FC) | `0x7CB0` | 416 | 1 |
| 6 (BWD1) | `0x8100` | 3488 | 4 |
| 7 (BWD2) | `0xB780` | 2336 | 3 |

- Khối nhóm `g` của lớp `L` nằm tại `nền_CNN + offset[L] + g × byte_mỗi_nhóm[L]`.
- **Hàng FC cho LayerCAM:** không lưu thêm. Hàng của lớp `cls` nằm trong khối FC, tại `nền_CNN + 0x7CB0 + 32 + cls × 48`, dài 48 byte int8.

## 9. Vòng lặp tính một lớp

```
với mỗi nhóm 8 kênh ra:
    nạp bias và trọng số của nhóm từ SDRAM
    với mỗi vị trí ra (đã pool nếu lớp có pool):
        với mỗi vị trí trong khối pool (1 hoặc 4 vị trí):
            nạp bias vào acc
            với mỗi vị trí kernel 3x3:
                nếu vị trí đầu vào nằm ngoài ảnh thì bỏ qua
                với mỗi kênh vào: đọc pixel, đọc trọng số, cộng dồn
            pool: vị trí đầu nạp thẳng vào max, các vị trí sau lấy max
        requant 8 kênh rồi ghi 8 byte vào RAM đích
```

### 9.1 Sinh địa chỉ

| Địa chỉ | Công thức |
|---|---|
| Đọc đầu vào | `(row_vào × kích_thước + col_vào) × số_kênh_vào + kênh_vào` |
| Trọng số | `kênh_vào × 9 + hàng_kernel × 3 + cột_kernel` |
| Ghi đầu ra | `(row_ra × kích_thước_ra + col_ra) × số_kênh_ra + nhóm × 8 + kênh_trong_nhóm` |
| FC | Không có vòng kernel. Địa chỉ đọc và địa chỉ trọng số đều bằng chỉ số kênh vào |

### 9.2 Pipeline

| ID | Yêu cầu |
|---|---|
| PIPE-01 | RAM đọc trễ 1 chu kỳ và DSP trễ thêm vài chu kỳ. Mọi tín hiệu điều khiển PHẢI được trễ cho khớp với dữ liệu. |

## 10. Phần mềm Python cần có

| Công cụ | Yêu cầu |
|---|---|
| **Đóng gói ảnh SD** | Đọc trọng số, bias, LUT, tham số requant và tham số LayerCAM của hai bệnh viện. Ghi ra ảnh thẻ SD 131.072 byte dạng `.bin`, kèm bản hex 1 byte mỗi dòng cho mô phỏng. PHẢI: ghi chỉ số Normal và Unknown vào header; đệm FC cho đủ 8 PE; thêm bias 0 cho lớp ngược; **assert** `zp_out` của Conv3, Conv4, Conv5 bằng 0. |
| **Tạo ảnh test** | Dùng đúng hàm resize của Python để tạo ảnh 64x64 giống hệt ảnh PC sẽ gửi. Kèm kết quả mong đợi: logit CNN 1, logit CNN 2 và kết quả cascade. |
| **Chương trình PC** | Dùng pyserial ở 1 Mbaud: chờ `0x55`, gửi `0xA5` cùng ảnh, đọc khung kết quả, so với golden. Nếu có CAM thì đọc thêm 256 byte, phóng 16x16 lên 64x64 và vẽ lên ảnh gốc bằng đúng các hàm của Python. Cần scipy, torch, matplotlib. |

## 11. Kế hoạch kiểm thử và tiêu chí chấp nhận

| Bước | Nội dung | Tiêu chí đạt |
|---|---|---|
| T1 | UART nhận, UART gửi, giao tiếp PC. Test echo qua UART | Nhận đủ ảnh và gửi lại đúng checksum |
| T2 | Trong **mô phỏng**: requant (test riêng trước), bộ tính conv, điều khiển conv, nạp tham số, bộ chạy CNN. Thay SDRAM bằng mô hình hành vi nạp từ file hex. So từng lớp với file golden | Khớp 100% |
| T3 | Mô phỏng LayerCAM, so với vector golden: `dz5`, `dz4` sau mask, `g4`, mã vị trí thắng pool3, `cam_acc`, `cam_u8` | Khớp 100% |
| T4 | Mô phỏng cả cascade, gồm nhánh Normal và Unknown không chạy CAM | Logit và cờ CAM khớp golden |
| T5 | Test SDRAM trên board: ghi mẫu, đọc lại, báo qua UART | Đọc lại đúng mẫu |
| T6 | Test thẻ SD: đọc sector 0 và gửi magic qua UART. Sau đó chép 256 sector vào SDRAM, đọc lại, so checksum | Magic đúng, checksum khớp |
| T7 | Chạy trọn trên board với chương trình PC | Khớp golden |
| T8 | Tối ưu theo mục 12, từng việc một | Xem mục 12 |

**Quy cách file golden (T2, T3):**

- Định dạng hex, 1 byte mỗi dòng, thứ tự `[row][col][kênh]`.
- Gồm: ảnh vào, pool1, pool2, pool3, conv4, conv5, gap, fc.
- Conv1 đến Conv3 trong file golden là **trước pool**. Lớp có pool PHẢI so với file pool.
- File golden của LayerCAM có dấu dạng bù 2, trong khi RAM FPGA lưu thêm 128. PHẢI so giá trị `(RAM − 128) & 0xFF`.

## 12. Tối ưu tốc độ (thực hiện sau)

**Điều kiện:** giữ 50 MHz, kết quả giống hệt bản gốc. Chỉ làm khi bản gốc đã khớp golden trong mô phỏng. Làm lần lượt từng việc, sau mỗi việc chạy lại toàn bộ kiểm thử. Kết quả PHẢI giống hệt, chỉ số chu kỳ giảm.

| Việc | Nội dung | Tiết kiệm ước tính |
|---|---|---|
| 1. Requant pipeline DSP | Dùng 4 DSP48A1, mỗi DSP làm một phép nhân 18x18, ghép thành phép nhân 32x32. Xử lý 1 kênh mỗi chu kỳ. Bản shift-add cũ chỉ giữ cho CAM. Tổng DSP là 8 (PE) + 4 (requant) = 12 trên 16 | ~0,9M chu kỳ |
| 2. Chồng requant với MAC | Chốt 8 `acc` vào bộ đệm của requant rồi sang vị trí kế ngay, không chờ requant xong. Chốt địa chỉ ghi và mã vị trí thắng cùng chu kỳ bắt đầu requant. Hết lớp phải chờ requant xả hết mới báo xong | Phần requant còn lại |
| 3. SDRAM đọc burst 8 từ | Đọc 8 từ liên tiếp với địa chỉ căn 8 từ, luân phiên hai bộ đệm. Ghi vẫn là từ đơn. Refresh chỉ chèn giữa hai burst. **Đối chiếu datasheet SDRAM trước khi chỉnh mode register** | ~0,15M chu kỳ |
| 4. Nạp trước nhóm kế | Chia bộ nhớ trọng số thành 2 bank: PE đọc bank này trong khi nạp nhóm kế vào bank kia. Bias đi qua thanh ghi phụ và chỉ được chép sang khi PE rảnh. Nhóm đầu mỗi lớp vẫn nạp chặn | Che hết phần nạp còn lại |

**Hiệu năng mục tiêu (ước tính):** khoảng 1,0M chu kỳ mỗi CNN (20 ms), LayerCAM khoảng 0,2M chu kỳ (4 ms).

### 12.1 Ràng buộc khi tối ưu

| ID | Yêu cầu |
|---|---|
| OPT-01 | Chốt địa chỉ ghi và mã vị trí thắng **cùng chu kỳ** bắt đầu requant. |
| OPT-02 | Báo xong lớp PHẢI chờ requant xả hết, nhất là ở lớp 2 và FC. |
| OPT-03 | Burst SDRAM PHẢI căn 8 từ. |
| OPT-04 | KHÔNG ĐƯỢC ghi vào bank trọng số đang được PE đọc. |
| OPT-05 | Số DSP PHẢI đúng 12. Nếu vượt, kiểm tra lại báo cáo XST. |

### 12.2 Chi tiết requant bằng DSP (vẫn khớp từng bit)

Tách:

```
acc = a_hi × 2^17 + a_lo
M0  = m_hi × 2^17 + m_lo
acc × M0 = hh × 2^34 + (hl + lh) × 2^17 + ll
```

| ID | Yêu cầu |
|---|---|
| DSP-01 | Chỉ `a_hi` có dấu, rộng 15 bit. |
| DSP-02 | Các phần `a_lo`, `m_hi`, `m_lo` đều **không dấu**, mở rộng bằng 0 lên 18 bit. |
| DSP-03 | PHẢI test riêng với ít nhất **100.000 vector ngẫu nhiên**, cộng thêm các vector biên ở bảng dưới. |

**Vector biên bắt buộc:**

| Đại lượng | Giá trị |
|---|---|
| `acc` | 0, ±1, ±(2^30 − 1), −2^30 |
| `M0` | 1, 2^31 − 1, 2^32 − 1 |
| `SHIFT` | Nhỏ nhất, ở giữa, lớn nhất |
| Làm tròn | Trường hợp hòa khi làm tròn với số âm |
| Cận dưới kẹp | 0, `zp_out`, 1 |

## 13. Danh sách kiểm tra các lỗi thường gặp

| # | Hạng mục | Quy tắc đúng |
|---|---|---|
| 1 | Requant | Dùng dịch **số học** trên số có dấu |
| 2 | Padding | **Bỏ qua** vị trí kernel, không nạp pixel bằng 0. Áp dụng cả lớp ngược |
| 3 | Cận dưới kẹp | ReLU dùng `zp_out`, FC dùng 0, lớp ngược dùng 1 |
| 4 | Max-pool | Làm trên `acc` có dấu, trước requant. Mỗi vị trí pool nạp lại bias. Hòa thì giữ vị trí đầu |
| 5 | Thứ tự dữ liệu | Trọng số `[kênh vào][hàng kernel][cột kernel]`. LUT theo thứ tự R, G, B |
| 6 | RAM ảnh | Giữ nguyên đến hết cascade. Mỗi CNN nạp lại LUT, requant và zero-point riêng |
| 7 | Nạp SD | Block 64 KB, nền CNN 2 tại `0x10000`, nạp đủ **256 sector**. Nếu quên sửa, CNN 2 đọc ra dữ liệu rác |
| 8 | Gradient | Lưu dạng `g + 128`. Lỗi thường gặp: quên cộng 128 khi tạo `dz5`, hoặc ghi 0 thay vì 128 cho giá trị bị mask |
| 9 | Mask ReLU | Chỉ áp ở BWD1 theo Conv4. BWD2 **không** mask theo Conv3 |
| 10 | Hàng FC | Lấy theo lớp của **CNN quyết định**. `dz5[i]` dùng kênh `i % 48` |
| 11 | Pipeline | Trễ tín hiệu điều khiển cho khớp độ trễ của RAM và DSP |
| 12 | Vị trí thắng pool (Python) | Tính theo `acc`, không theo giá trị sau requant |
| 13 | Khi tối ưu | Xem OPT-01 đến OPT-05 |
