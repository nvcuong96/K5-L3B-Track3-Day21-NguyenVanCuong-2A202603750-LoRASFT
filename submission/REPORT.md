# LAB 21 · Báo cáo

Cá nhân: Nguyễn Văn Cường · MSSV: 2A202603750 · Lớp: L3B.  
Môi trường train: Google Colab Tesla T4, CUDA FP16 · Adapter: tự train, đánh giá `live`, `adapter_origin: student`.  
Đường: LogiX · Model: `Qwen/Qwen3-0.6B`.  
Repo: `K5-L3B-Track3-Day21-NguyenVanCuong-2A202603750-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md` (chưa hoàn thiện).  
Adapter: [Thư mục Google Drive](https://drive.google.com/drive/u/2/folders/1fsWyTu3fbMUOAYZUDb6_e8cHE9IOLant). GGUF: [Thư mục Google Drive](https://drive.google.com/drive/u/2/folders/1pX099c2xwiYjuRkrrW5eSrGQeVeBCICB).  
Công cụ AI đã dùng: ChatGPT qua OpenCode để giải thích lab, hỗ trợ xử lý lỗi bộ nhớ và tổng hợp báo cáo từ kết quả chạy. Số liệu đánh giá được trích từ `results/`; thông số train lấy từ `train_meta.json` của adapter chính thức do người thực hiện cung cấp.

## 1 · Mask audit

Ở dòng mẫu A-0002, decision 3/4, chỉ quyết định gọi `assign_vehicle` cuối cùng và token kết thúc `<|im_end|>` được tính loss: 37/1194 token. System prompt, yêu cầu user, lịch sử hội thoại và tool response vẫn là ngữ cảnh nhưng không được dùng làm mục tiêu dự đoán, tránh dạy model tự sinh kết quả tool. Audit xác nhận tool result không mang loss và prompt inference là prefix của văn bản training cho quyết định đang xét; chế độ `everything` tính loss trên toàn bộ 1194 token.

## 2 · Dữ liệu và train

Dùng trajectory LogiX-VN synthetic có sẵn, train contract A (tool-call), giữ contract B (SQL) để kiểm tra regression. Pipeline trong code lọc trajectory theo verdict PASS, khử trùng, tạo mỗi quyết định thành một dòng và kiểm tra tách train/dev theo `task_id`, không để task dev vào train.

Cấu hình theo `train_meta.json`: LoRA r=16, α=32, target `all-linear`, dropout=0.05, lr=2e-4, 1 epoch, effective batch=8, max length=1536, warmup=10 bước, seed=21. Train trên Tesla T4 với FP16, không giới hạn số dòng (`max_rows: null`), đầu ra `adapters/n21-lora`.

Metadata ghi nhận 1058 trajectory đầu vào, 782 sau lọc verdict, 727 sau khử trùng; tập train contract tool có 1040 dòng quyết định, 1118648 token, trong đó 34400 token được tính loss (tỷ lệ ghi trong metadata: 0.0308). Model cập nhật 10092544/606142464 tham số, chạy 130 bước trong 756.7 giây (khoảng 12.61 phút). Loss được log từ 0.6453 ở bước 5 xuống 0.0041 ở bước 130, có dao động giữa các bước; điều này phản ánh mức khớp mục tiêu trên dữ liệu train, còn kết luận chất lượng dựa vào task dev ở bước 3.

## 3 · Base vs adapted trên cùng dev task IDs (k = 3)

Mỗi contract được đánh giá trên 20 task dev, mỗi task chạy 3 lượt, temperature=0.7. Base được thử cả zero-shot và few-shot; few-shot là baseline tốt nhất. Các run cùng contract dùng cùng task IDs và đều có nhãn `live`. pass³ là tỷ lệ task PASS cả 3 lượt; tokens/solved tính cả token của các lượt thất bại.

| Run | Prompt | pass³ | Tokens / solved |
|---|---|---|---|
| Base tool, prompt tốt nhất | few | 0.35 | 9880 |
| Adapted tool | zero | 0.95 | 3066 |
| Regression SQL: base | few | 0.20 | 1593 |
| Regression SQL: adapted | few | 0.30 | 1455 |

Trên tập dev đã đo, adapter vượt baseline few-shot ở contract tool và dùng ít token hơn trên mỗi lượt giải được. SQL không giảm trong phép đo này: pass³ tăng từ 0.20 lên 0.30 dù không được train trực tiếp. Kết quả ủng hộ lợi ích của fine-tune trên tập task này, chưa đủ để kết luận cho mọi bài toán. Nguồn: `results/compare.json`, `results/summary.md` và các file run tương ứng.

## 4 · Export và chạy lại

Merge adapter vào base, chuyển sang GGUF F16, sau đó lượng tử hóa Q4_K_M và đánh giá bằng llama-server trên cùng 20 task tool, k=3.

| File | MB | pass³ |
|---|---|---|
| Trước export (HF) | — | 0.95 |
| `n21-f16.gguf` | 1198.2 | 1.00 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.80 |

F16 không giảm điểm trong lần chạy này; Q4_K_M giảm dung lượng nhưng có pass³ thấp hơn cả HF và F16. `results/export.json` xác nhận GGUF có chat template, cùng task IDs với tham chiếu trước export và có gửi template kwargs. Chênh lệch giữa HF và llama-server còn có thể chịu ảnh hưởng của backend và lấy mẫu, nên không quy toàn bộ chênh lệch cho lượng tử hóa.

## 5 · Giới hạn và thông tin còn thiếu

Phép đo chỉ gồm 20 task mỗi contract và 3 lượt/task, chưa lặp lại trên nhiều cấu hình seed độc lập hay đánh giá toàn bộ dev. Base mới thử zero/few-shot, chưa khảo sát many-shot; regression mới đo SQL. Còn cần hoàn thiện `TEAM.md` trước khi nộp, đồng thời tự rà soát lại diễn giải kết quả.
