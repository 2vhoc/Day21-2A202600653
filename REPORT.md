# Lab 21 — Evaluation Report

**Học viên**: Vũ Văn Học — MSSV `2A202600653`  
**Ngày nộp**: 2026-06-25  
**Submission option**: B (GitHub + HuggingFace Hub) — **+5 bonus**

---

## 1. Setup

| Hạng mục | Giá trị |
|----------|---------|
| **Base model** | `unsloth/Qwen2.5-3B-bnb-4bit` (Qwen2.5-3B, 4-bit NF4 qua Unsloth) |
| **Dataset** | `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated` — 200 samples (180 train + 20 eval, seed=42) |
| **Format** | Alpaca (`instruction_vi` / `input_vi` / `output_vi`) |
| **max_seq_length** | 1024 (p95 = 562, làm tròn lên power-of-2, cap T4 = 1024) |
| **LoRA config** | `target_modules=["q_proj","v_proj"]`, `lora_dropout=0`, `gradient_checkpointing=True` |
| **Training** | 3 epochs, lr=2e-4, cosine schedule, warmup_ratio=0.10, effective batch=8, `adamw_8bit`, `packing=False` |
| **GPU** | Tesla T4, ~14.6 GB VRAM (Google Colab Free) |
| **Training cost** | ~$0.07 (~12.2 phút tổng cộng cho 3 ranks @ $0.35/hr) |
| **HF Hub link** | https://huggingface.co/2vhoc/lab21 |

**Ghi chú T4**: `eval_strategy="no"` trong lúc train để tránh OOM; eval perplexity được tính sau training qua `safe_evaluate()`.

---

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|------------------|------------|-----------|-----------|------------|
| 8    | 1,843,200 (0.06%) | 3.79 min  | 7.22 GB   | 1.5577    | 4.75       |
| 16   | 3,686,400 (0.12%) | 4.08 min  | 6.62 GB   | 1.5161    | 4.55       |
| 64   | 14,745,600 (0.48%)| 3.72 min  | 8.00 GB   | 1.4768    | 4.38       |
| Base | —                 | —         | —         | *(không đo trong run này)* | — |

**Nhận xét nhanh**:
- Perplexity giảm monotonic khi tăng rank: 4.75 → 4.55 → 4.38.
- r=64 tốt nhất về perplexity nhưng tốn ~8× params so với r=8 và peak VRAM cao nhất (~8 GB).
- r=16 là baseline cân bằng: perplexity chỉ kém r=64 ~3.8% (4.55 vs 4.38) nhưng chỉ 25% số params của r=64.
- Thời gian train 3 ranks gần như nhau (~3.7–4.1 phút/rank) vì bottleneck chính là forward/backward qua base model 3B, không phải LoRA matrices.

---

## 3. Loss Curve Analysis

![Loss curve](results/loss_curve.png)

**Quan sát (r=16, train loss only)**:
- Train loss giảm từ **1.61** (step 5) xuống **1.39** (step 65) qua 3 epochs — xu hướng học ổn định.
- Có dao động nhẹ giữa các step (vd. step 15 tăng lại 1.61) nhưng không có dấu hiệu loss bùng nổ.
- **Không có eval loss curve trong lúc train** (T4 profile tắt eval-during-training), nên **không thể kết luận overfitting chắc chắn** từ eval curve.
- Train loss vẫn đang giảm ở epoch cuối → có thể train thêm 1–2 epoch mới bắt đầu overfit; với dataset 200 samples, 3 epochs là hợp lý.

---

## 4. Qualitative Comparison (5 examples)

So sánh **base model** vs **fine-tuned r=16** trên 5 prompt tiếng Việt / AI.

### Example 1 — Giải thích machine learning

**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.

| Model | Output (rút gọn) |
|-------|------------------|
| **Base** | "Machine learning là một phân khúc của trí tuệ nhân tạo... máy tính học tập từ dữ liệu..." |
| **Fine-tuned (r=16)** | "Machine learning là một bộ môn công nghệ máy tính... học từ dữ liệu mà không có sự hướng dẫn trực tiếp..." |

**Nhận xét**: **Improved** — FT cấu trúc câu rõ hơn, gần phong cách instruction-following của dataset Alpaca (định nghĩa + giải thích ngắn).

### Example 2 — Code Fibonacci

**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.

| Model | Output (rút gọn) |
|-------|------------------|
| **Base** | Đệ quy, `n==1` return 0 (off-by-one), output bị cắt giữa chừng |
| **Fine-tuned (r=16)** | Vòng lặp iterative, có `raise ValueError` cho input âm |

**Nhận xét**: **Improved** — FT sinh code thực dụng hơn (iterative + validation), phù hợp tone "hướng dẫn" của dataset.

### Example 3 — Nguyên tắc UI/UX

**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.

| Model | Output (rút gọn) |
|-------|------------------|
| **Base** | Liệt kê chi tiết từng nguyên tắc (thân thiện người dùng, bố cục...) |
| **Fine-tuned (r=16)** | "1. Chuyển đổi 2. Thích ứng 3. Đơn giản..." — ngắn gọn nhưng ít chi tiết |

**Nhận xét**: **Mixed / slight degraded** — FT trả lời đúng format "liệt kê" nhưng nội dung generic hơn, một số nguyên tắc (vd. "Chuyển đổi") không chuẩn textbook UI/UX. Base chi tiết hơn dù cũng không hoàn hảo.

### Example 4 — LoRA vs QLoRA

**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.

| Model | Output (rút gọn) |
|-------|------------------|
| **Base** | Giải thích sai expansion "NLU (NLP)", nội dung mơ hồ |
| **Fine-tuned (r=16)** | Hallucinate expansion sai: "Layer-wise Adaptive Regularization Optimization" |

**Nhận xét**: **Degraded / both fail** — Cả hai đều **hallucinate** tên đầy đủ của LoRA/QLoRA. FT không cải thiện factual accuracy cho domain kỹ thuật chuyên sâu; thậm chí thuật ngữ sai rõ hơn. Đây là case **loss** quan trọng: fine-tune trên Alpaca general Việt không đủ để dạy factual AI terminology.

### Example 5 — Prompt engineering vs RAG vs fine-tuning

**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.

| Model | Output (rút gọn) |
|-------|------------------|
| **Base** | Mô tả chung chung, nhầm prompt engineering với "câu hỏi thay vì dữ liệu" |
| **Fine-tuned (r=16)** | Khung ba khái niệm rõ hơn, nhắc "xây dựng câu lệnh (prompt)" |

**Nhận xét**: **Improved** — FT có cấu trúc phân loại 3 kỹ thuật rõ ràng hơn, gần format Q&A của dataset training.

---

## 5. Conclusion về Rank Trade-off

Trên dataset Vietnamese Alpaca 200 samples và Qwen2.5-3B 4-bit, **r=16 cho ROI tốt nhất** cho mục tiêu instruction-following tiếng Việt. Perplexity của r=16 (4.55) chỉ cao hơn r=64 (4.38) khoảng 0.17 điểm — tức cải thiện ~3.8% khi tăng rank gấp 4 lần, trong khi trainable params tăng từ 3.7M lên 14.7M. Đây là dấu hiệu **diminishing returns** rõ: từ r=8→r=16, perplexity giảm 0.19 (4.75→4.55, ~4%); từ r=16→r=64 chỉ giảm thêm 0.17 dù params tăng 4×.

Về tài nguyên, r=64 dùng peak VRAM cao nhất (~8 GB), gần chạm giới hạn T4 khi cộng overhead eval. r=8 tiết kiệm params nhất nhưng perplexity kém nhất, phù hợp prototype nhanh hoặc deploy cực nhẹ, không phù hợp khi chất lượng output quan trọng.

**Recommendation production**: Chọn **r=16** — đủ capacity để học phong cách Alpaca Việt (cải thiện qualitative ở prompt giải thích/hướng dẫn), chi phí train/inference hợp lý trên T4, adapter nhỏ (~3.7M params) dễ version và hot-swap. Chỉ nên dùng r=64 nếu perplexity là KPI cứng và có GPU headroom; không nên dùng r=8 làm production default cho task tương tự.

Mechanistically, rank kiểm soát chiều của low-rank decomposition ΔW = BA: rank thấp → ít degrees of freedom → khó fit long-tail patterns (vd. factual terminology) nhưng đủ cho style/format. Với dataset nhỏ 200 samples, rank quá cao (64) risk overfit style mà chưa đủ data để cải thiện factual knowledge — khớp với qualitative Example 4 (hallucination vẫn xảy ra ở mọi rank).

---

## 6. What I Learned

- **LoRA rank không phải càng cao càng tốt tuyệ đối** — trên T4 với 200 samples, r=16 đã capture phần lớn lợi ích; r=64 chỉ cải thiện perplexity marginally nhưng tốn 4× params.
- **Perplexity và qualitative có thể diverge** — perplexity giảm đều theo rank, nhưng factual accuracy (LoRA/QLoRA) vẫn fail ở cả base lẫn FT; cần eval đa chiều, không chỉ nhìn một số.
- **T4 workflow thực tế**: tắt eval-during-training + `safe_evaluate()` post-train + save adapter trước eval là pattern quan trọng để không mất checkpoint khi OOM.

---

## Phụ lục — Checklist nộp bài (Option B)

```
lab21_2A202600653/
├── REPORT.md                    ← file này
├── LINKS.md                     ← HF + GitHub links
├── notebook.ipynb               ← strip output từ Lab21_LoRA_Finetuning_T4.ipynb
└── results/
    ├── rank_experiment_summary.csv
    ├── qualitative_comparison.csv
    └── loss_curve.png
```

**Adapter (public, verifiable)**: https://huggingface.co/2vhoc/lab21
