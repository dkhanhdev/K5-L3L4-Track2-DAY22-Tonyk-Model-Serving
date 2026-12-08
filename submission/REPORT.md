# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Ngô Duy Khánh (MSV: 2A202603870) · Máy: MSI Thin 15 B13UC (Intel Core i7-13620H, 16 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM / 45 W TGP, Windows 11) · Engine + phiên bản: llama.cpp 1.1.1-dev (build b12977, commit `1579b0254`, bản CUDA 12.4 x64)
Model: Qwen3-1.7B (`--tier 8gb` + `BF16` gốc; chọn cỡ 1.7B thay vì 8B vì GPU rời chỉ có 4 GB VRAM và cần tự tính base logits 16-bit thật cho KLD) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (llama.cpp build b12977, CUDA 12.4) với bản **`Qwen3-1.7B-Q4_K_M`**, **`-np 1`** (`-c 4096`), và bố cục prompt **A** (đặt khối cố định `system + luật + 18 tool` ở đầu, thời gian và câu hỏi ở cuối). Dưới SLO chốt trước (**TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms**), `-np 1` cho **knee cao nhất ở 3.0 req/s** (p95 TTFT = 1.46 s, goodput = 2.34 req/s, ITL p50 giữ ổn định 11 ms), vượt `-np 2` (knee 2.4 req/s, goodput 1.98 req/s) và bỏ xa `-np 4` (knee 0.8 req/s do tràn trần 4 GB VRAM phải đẩy 7/29 layer xuống CPU). `Qwen3-1.7B-Q4_K_M` **qua cả hai cửa gate** đã chốt trước khi đo (mean KLD = 0.0201 ≤ 0.05, trùng top-1 = 90.34 % ≥ 90 %, điểm tiếng Việt 21/30 ngang bản gốc `BF16`), đồng thời decode nhanh hơn `Q8_0` 36.3 % (108.5 so với 79.6 token/s); nếu ưu tiên biên an toàn rộng hơn cho tool-call JSON (top-1 97.50 %), có thể đổi sang `Qwen3-1.7B-Q8_0` cũng ở `-np 1`.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Với kiến trúc GQA chuẩn (mọi layer đều là full attention, không dùng sliding window, không nén MLA), bộ nhớ KV cache cho mỗi token context là:

$$\text{bytes/token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$

Trong đó hệ số `2` là hai vector K và V; `bytes_per_element` bằng `2` với `f16`/`bf16`, `34/32 = 1.0625` với `q8_0` (32 số int8 + 1 scale fp16 mỗi block 32), và `18/32 = 0.5625` với `q4_0`. Kết quả tính từ `data/configs/*.json` (trong `results/kv.json`):

| Config | Layers | KV heads | Head dim | Bytes/token (f16) | KiB/token | KV @ `-c 4096` (MiB) | KV @ `-c 32768` (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114,688 | 112.0 | 448.0 | 3,584.0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114,688 | 112.0 | 448.0 | 3,584.0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147,456 | 144.0 | 576.0 | 4,608.0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147,456 | 144.0 | 576.0 | 4,608.0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163,840 | 160.0 | 640.0 | 5,120.0 |

Đối chiếu trực tiếp với `llama-server -v` (b12977, bỏ qua dòng dry-run `0.00 MiB` của bước `common_fit_params` và lấy lần cấp phát thực trên `CUDA0`) với `Qwen3-1.7B-Q4_K_M.gguf` ở `-c 4096 -np 1`:

- **`f16`** (`-ctk f16 -ctv f16`): công thức tính **448.00 MiB** · server báo **448.0 MiB** (`K: 224.00 MiB, V: 224.00 MiB`) · **lệch 0.00 %**.
- **`q8_0`** (`-ctk q8_0 -ctv q8_0 -fa on`): công thức tính **238.00 MiB** · server báo **238.0 MiB** · **lệch 0.00 %**.
- **`q4_0`** (`-ctk q4_0 -ctv q4_0 -fa on`): công thức tính **126.00 MiB** · server báo **126.0 MiB** · **lệch 0.00 %**.

Hai con số khớp tuyệt đối (0.00 %) vì toàn bộ 28 layer của Qwen3-1.7B đều dùng GQA chuẩn với `head_dim = 128` chia hết cho kích thước block 32 của `q8_0`/`q4_0`. Hàm `servekit/kv.py` chủ động từ chối model hybrid (như Qwen3.5/Qwen4 có layer Gated DeltaNet giữ state cố định) và MLA (DeepSeek có `kv_lora_rank`) thay vì trả số sai.

## 2 · Thứ tự prompt

- **Dự đoán trước khi đo:** Trên GPU RTX 3050 CUDA (prefill song song nhanh), chúng tôi dự đoán bố cục **B** (đặt dòng đồng hồ `Thời điểm hiện tại: HH:MM:SS...` đổi mỗi lượt lên đầu system prompt) sẽ làm vỡ prefix cache của khối ~3,000 token và khiến TTFT chậm hơn **A** khoảng **15–25 lần** (~500–800 ms so với ~30–50 ms). Với `--cache-reuse 256`, giả thuyết ngây thơ ban đầu là KV shifting có thể dịch và khớp lại khối `system + 18 tool` không đổi phía sau dòng giờ.
- **Kết quả đo thực tế** (`Qwen3-1.7B-Q4_K_M.gguf`, 20 lượt sau 1 lượt warm-up, `-c 8192 -np 1`, `n_predict = 8`):

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|
| **A · `--cache-reuse 0`** (khối cố định ở đầu) | **27** | 27 | 42.5 | 2,990 |
| **B · `--cache-reuse 0`** (giờ ở đầu) | **995** | 986 | 3,018.5 | 14 |
| **B · `--cache-reuse 256`** (giờ ở đầu + KV shift) | **864** | 886 | 3,018.5 | 14 |
| *`--trim-demo` (bỏ ghi chú đầu, `reuse 0`)* | *927* | — | *3,000* | *3* |
| *`--trim-demo` (bỏ ghi chú đầu, `reuse 256`)* | ***147*** | — | ***1*** | ***3,002*** |

- **Đối chiếu với dự đoán & giải thích cơ chế:**
  1. **B chậm hơn A tới 36.9 lần** (995 ms so với 27 ms — tệ hơn mức dự đoán 15–25 lần vì A chỉ phải tính mới trung vị 42.5 token nên xong trong 27 ms).
  2. **`--cache-reuse 256` KHÔNG cứu được B:** nhìn vào `timings` của server thay vì chỉ nhìn TTFT (864 ms so với 995 ms chỉ là dao động xung nhịp GPU), `cache_n` của `B·reuse 256` vẫn đứng yên ở **14 token** (chỉ khớp đúng chuỗi tĩnh `"<|im_start|>system\nThời điểm hiện tại: "` trước chữ số giờ/phút/giây thay đổi) và `prompt_n` vẫn phải tính lại **3,018.5 token**. Trong `server-context.cpp` (b12977), vòng lặp `--cache-reuse` chỉ tìm cách *bỏ qua đoạn token thừa trong KV cache cũ* để dịch phần còn lại lên (KV shifting), chứ không bỏ qua token mới đã thay đổi trong prompt hiện tại.
  3. Thí nghiệm **`--trim-demo`** chứng minh đúng mục đích của cờ này: khi prompt mới *cắt bỏ* đoạn ghi chú bàn giao ca ở đầu (tức cắt bớt lịch sử hội thoại), `--cache-reuse 256` dịch và tái sử dụng **3,002 token** trong cache (`prompt_n = 1`), kéo TTFT từ **927 ms xuống 147 ms**.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `16:19:13`, trước khi chạy phép đo lúc `16:36:50`):
- **Cửa 1 (phân phối):** `max_mean_kld ≤ 0.05` và `min_same_top_pct ≥ 90 %` (trên 8 chunk × 512 token của `data/logix/kld_text.txt` so với base logits 16-bit thật tính từ `Qwen3-1.7B-BF16.gguf`).
- **Cửa 3 (việc thật):** `max_vi_drop_pts ≤ 5` điểm % trên 30 câu vận hành tiếng Việt (`data/logix/vi_tasks.jsonl`, greedy `temperature = 0`) so với bản tham chiếu lớn nhất (`Qwen3-1.7B-BF16.gguf`).
- **Lý do chọn ngưỡng:** Trợ lý Vận hành cần trích chính xác mã đơn, biển số, giờ giao và sinh JSON gọi tool nên lựa chọn greedy top-1 phải khớp bản 16-bit ít nhất 90 % với độ lệch phân phối KLD nhỏ (≤ 0.05), và không được đánh đổi quá ~1/30 câu nghiệp vụ tiếng Việt lấy tốc độ.

Kết quả đo tốc độ (`llama-bench -p 512 -n 128 -r 5`, lặp 5 lần trên RTX 3050 CUDA 12.4) và kiểm tra gate (`results/quant.json`):

| Bản model | Kích thước (GiB) | Decode `tg128` (t/s) | Prefill `pp512` (t/s) | Mean KLD | KLD p99 | Same-top (%) | PPL ratio | Điểm VN (/30) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M` | 1.03 | **108.5 ± 2.2** | 4,447 ± 112 | 0.0201 | 0.2598 | 90.34 % | 1.0150 | 21/30 (70.0 %) | **QUA** |
| `Qwen3-1.7B-Q8_0` | 1.71 | **79.6 ± 0.5** | 4,878 ± 104 | 0.0013 | 0.0106 | 97.50 % | 1.0012 | 22/30 (73.3 %) | **QUA** |
| `Qwen3-1.7B-BF16` | 3.21 | **44.9 ± 0.1** | 3,360 ± 225 | 0.0000 | 0.0000 | 100.00 % | 1.0008 | 21/30 (70.0 %) | **QUA** |

- **Quant tăng tốc pha nào, không tăng tốc pha nào?**
  - **Tăng tốc mạnh pha decode (`tg128`):** `44.9 → 79.6 → 108.5 t/s` (`Q4_K_M` nhanh gấp **2.42 lần** `BF16` và nhanh hơn `Q8_0` **36.3 %**). Mỗi bước decode sinh 1 token phải đọc toàn bộ trọng số từ VRAM (memory-bandwidth bound), nên giảm kích thước file từ `3.21 → 1.71 → 1.03 GiB` tăng tốc gần tuyến tính.
  - **Không tăng tốc pha prefill khi giảm từ `Q8_0` xuống `Q4_K_M`:** prefill tính GEMM trên cả khối 512 token cùng lúc (compute bound). `Q4_K_M` (`4,447 t/s`) không nhanh hơn mà còn thấp hơn nhẹ so với `Q8_0` (`4,878 t/s`) do chi phí giải nén block K-quant trước nhân ma trận (còn `BF16` đạt `3,360 t/s` do chạm trần TGP 45 W và băng thông nạp 3.21 GiB trên RTX 3050 Laptop; giữa hai mức lượng tử hoá INT `Q8_0` → `Q4_K_M`, giảm nửa số bit không hề giúp prefill nhanh lên).
- **Đánh giá gate:** Cả `Qwen3-1.7B-Q4_K_M` và `Qwen3-1.7B-Q8_0` đều **qua gate**. Ở cỡ 1.7B (khác với mẫu 0.6B của GV), `Q4_K_M` giữ được 21/30 câu tiếng Việt ngang `BF16` (chênh ±1 câu giữa 21 và 22 nằm trong nhiễu mẫu 30 câu) và vượt ngưỡng top-1 ở mức **90.34 %** (sát ngưỡng 90 %). Vì tôn trọng quy tắc gate đã chốt trước và ưu tiên tiết kiệm 0.68 GiB VRAM quý giá trên GPU 4 GB, chúng tôi chọn `Qwen3-1.7B-Q4_K_M` làm bản mặc định để đo sweep.

![Quant ladder](../results/quant.svg)

## 4 · Knee

- **Thiết lập & dự đoán trước khi đo:** Tải **open-loop Poisson** (`burstiness = 1.0`, `seed = 22` dùng chung một chuỗi thời điểm đến đã chuẩn hoá cho mọi mức tải), 20 request mỗi mức, `n_predict = 32` kèm `ignore_eos = true`, bố cục A có shared prefix ~3k token đã được **warm-up vào mọi slot** (`cache_n = 2,986`), `-c = 4096 × np`. SLO chốt trước: **TTFT p95 ≤ 2.0 s, ITL ≤ 100 ms**. Trước khi đo, chúng tôi dự đoán `-np 2` sẽ đẩy knee cao hơn `-np 1` nhờ gộp đọc trọng số khi decode, còn `-np 4` (`1,792 MiB` KV + `1,050 MiB` weights) sẽ tiệm cận/vượt trần VRAM khả dụng của RTX 3050 4 GB trên Windows WDDM.
- **Kết quả đo p95 TTFT (s) và ITL p50 (ms) theo tốc độ đến (`results/sweep.json`):**

| Rate (req/s) | `-np 1` p95 TTFT (s) | `-np 1` ITL p50 (ms) | `-np 2` p95 TTFT (s) | `-np 2` ITL p50 (ms) | `-np 4` p95 TTFT (s) | `-np 4` ITL p50 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| **0.4** | 0.40 | 11 | 0.35 | 13 | 0.43 | 34 |
| **0.8** | 0.72 | 11 | 0.76 | 14 | **1.21** *(knee)* | 55 |
| **1.2** | 0.71 | 11 | 1.06 | 14 | 2.44 *(> SLO)* | 73 |
| **1.8** | 0.73 | 11 | 1.00 | 14 | 6.46 *(> SLO)* | 78 |
| **2.4** | 0.98 | 11 | **1.62** *(knee)* | 14 | — | — |
| **3.0** | **1.46** *(knee)* | 11 | 2.81 *(⚠ trôi hàng chờ)* | 21 | — | — |
| **3.6** | 2.11 *(⚠ trôi hàng chờ)* | 11 | 2.53 *(⚠ trôi hàng chờ)* | 19 | — | — |
| **4.5** | 2.91 *(⚠ trôi hàng chờ)* | 11 | — | — | — | — |

- **Tổng hợp knee và cái giá của việc thêm slot:**
  - **`-np 1`:** **knee = 3.0 req/s** (p95 TTFT = 1.46 s ≤ 2.0 s, hàng chờ ổn định, goodput đạt đỉnh **2.34 req/s**), **ITL p50 = 11 ms** phẳng tuyệt đối ở mọi mức tải (vì mỗi thời điểm chỉ có 1 request chạy trong slot duy nhất, không chia sẻ băng thông decode).
  - **`-np 2`:** **knee = 2.4 req/s** (p95 TTFT = 1.62 s, goodput cực đại **1.98 req/s**), **ITL p50 tăng lên 13–21 ms** (+18 % đến +91 % so với `-np 1`). Dù cả 29/29 layer và `896 MiB` KV vẫn nằm trọn trên `CUDA0`, khi shared prefix đã nằm sẵn trong cache (`TTFT` một mình chỉ 0.03 s cho ~46 token mới), mỗi request rất ngắn (0.41 s); chạy song song 2 slot khiến mỗi bước decode phải quét KV attention của `2 × 3,000` token trên GPU 45 W, kéo dài thời gian hoàn thành từng request mà không tăng tổng số request xong mỗi giây.
  - **`-np 4`:** **knee sập xuống 0.8 req/s** (goodput tối đa chỉ **0.88 req/s**), **ITL p50 vọt lên 34–78 ms** (chậm gấp 3–7 lần `-np 1`). Đối chiếu log `llama-server -v` cho thấy rõ nguyên nhân vật lý nối trực tiếp từ Task 1: tổng KV cache ở `-c 16384` cần `1,792 MiB`, cộng `1,050 MiB` weights và phần VRAM Windows WDDM chiếm sẵn đã vượt quá 4,096 MiB của RTX 3050, buộc `common_fit_params` hạ offload từ **29/29 xuống còn 22/29 layer trên GPU** (`846.88 MiB` weights + `1,344.00 MiB` KV trên `CUDA0`) và đẩy **7 layer cùng `448.00 MiB` KV cache sang RAM CPU** qua bus PCIe.

![Knee](../results/sweep.svg)

## Giới hạn

1. **Cỡ model nhỏ hơn đề chuẩn (`Qwen3-1.7B` thay vì `Qwen3-8B`):** Được chọn để khớp giới hạn 4 GB VRAM của RTX 3050 Laptop và tự tính được base logits `BF16` 16-bit thật. Với `Qwen3-8B` (`4.68 GiB` Q4_K_M), bản thân trọng số đã vượt 4 GB VRAM của máy này nên phải chạy hybrid CPU+GPU, thời gian phục vụ mỗi request sẽ dài hơn nhiều lần và knee thực tế sẽ thấp hơn hẳn (dưới 0.5 req/s).
2. **Biến thiên nhiệt/điện năng (45 W TGP) và cỡ mẫu 20 request mỗi mức rate:** p95 theo nearest-rank của 20 request chính là giá trị lớn thứ 19, rất nhạy với 1–2 cụm Poisson dồn cục bộ. Khi chạy thử nhanh ban đầu lúc GPU còn mát, vùng biên `2.4–3.0 req/s` giữa `-np 1` và `-np 2` rất sát nhau (`-np 2` chạm được 3.014 req/s ở p95 1.74 s còn `-np 1` ở 3.014 req/s có p95 1.97 s sát ranh giới `stable`); khi quét đủ lưới 8 mức tải liên tục ở trạng thái nhiệt ổn định, `-np 1` giữ vững 3.0 req/s còn `-np 2` lùi về 2.4 req/s. Cần `n ≥ 100` request/mức để thu hẹp khoảng tin cậy quanh vùng 2.4–3.0 req/s.
3. **VRAM chia sẻ với Windows 11 (WDDM):** Hệ điều hành và trình quản lý cửa sổ chiếm sẵn ~0.7–0.9 GB trong tổng 4 GB VRAM, nên ngưỡng tràn sang CPU của `-np 4` phụ thuộc vào số ứng dụng nền đang mở trên máy.
4. **Giả định shared prefix đã warm trên mọi slot:** Task 4 đo với `--prefix shared` (`cache_n = 2,986`). Nếu thực tế gặp tải cold-cache (`--prefix unique`) hoặc bố cục prompt lỗi như B ở Task 2, mỗi request phải prefill lại ~3,000 token (~0.9–1.0 s), làm knee giảm mạnh.
5. **Độ phủ của bộ kiểm tra chất lượng (Task 3):** KLD mới đo trên 8 chunk × 512 = 4,096 token văn bản LogiX tổng hợp, và Cửa 3 chỉ gồm 30 câu tiếng Việt ngắn (1 câu tương đương 3.33 điểm %, không phân biệt được chênh lệch nhỏ như 21/30 so với 22/30). `Qwen3-1.7B-Q4_K_M` đạt `same_top_pct = 90.34 %` ngay sát ngưỡng 90 %, và **Cửa 2 (needle-in-a-haystack ở context dài 16k/32k)** cũng như phương án nén KV cache `-ctk q8_0 -ctv q8_0` để cứu `-np 4` trên VRAM 4 GB chưa được đo trong phạm vi buổi lab.
