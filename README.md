
HARDCORE/FLEX
A Hybrid-Reconfigurable AI Inference Accelerator

Problem Statement, Proposed Architecture & Development Plan
Draft v0.3  ·  February 2026
Revisions: MoE elevated to primary target  ·  Board selection updated  ·  tok/s performance model added

1. The Problem
1.1  The Inference Bottleneck
As AI inference scales to meet real-world demand, a fundamental tension exists between hardware efficiency and hardware flexibility. The two dominant approaches each sacrifice something critical.
General-Purpose GPUs
GPUs carry enormous structural overhead for inference: weights are stored in external HBM and fetched on every call, the chip supports every possible model architecture and precision, and cost per token remains high because the hardware can never be fully specialized.
Hardwired ASICs (Taalas, Google TPU v5)
The opposite extreme: Taalas launched in February 2026 claiming 17,000 tok/s on Llama 3.1 8B — 10x faster than a B200 GPU at 10x lower power. But the chip is permanently bound to one model. Any update requires a new 2-month fab cycle. A new frontier model makes the hardware obsolete.

Core Tension:  Maximum inference efficiency requires specialization. Real-world deployment requires flexibility. Today you must choose one.
1.2  The Missing Middle — and Why MoE Models Are the Right Target
There is a large underexplored space between 'fully general GPU' and 'hardwired ASIC'. This project argues that Mixture-of-Experts (MoE) models are not just compatible with a hybrid architecture — they actively reveal why it is the right abstraction.

Key Insight:  MoE models have an explicit architectural partition between stable compute (attention, routing) and sparse, swappable parameters (expert weights). HARDCORE/FLEX is hardware that mirrors this structure directly.

In a MoE model like gpt-oss-20b:
	•	The attention mechanism and expert router are identical across all tokens and all model updates
	•	Only a small fraction of experts activate per token (gpt-oss-20b: 3.6B active out of 21B total)
	•	The routing decision — which experts to activate — is made by Zone A hardware before the expert weights are needed
	•	This means Zone B has advance notice of which weight tiles to prefetch, transforming a reactive memory problem into a predictable one

MoE Advantage:  The router's expert selection is a prefetch oracle for the streaming controller. Dense models cannot offer this — MoE models hand it to you for free.



2. Architecture
2.1  The HARDCORE/FLEX Partition
HARDCORE/FLEX splits a transformer inference workload across two zones, mirroring the MoE model's own internal structure:

Zone A — HARDCORE  (Fixed Logic, synthesized once)
	•	Scaled dot-product attention engine (QKV projection, softmax, output projection)
	•	Expert router (softmax over router logits → top-K expert selection)
	•	Layer normalization (RMSNorm / LayerNorm)
	•	Activation functions (SiLU / GeLU)
	•	RoPE positional encoding (fused into QK projection)
	•	KV cache controller
	•	Prefetch signal bus: router output immediately feeds the Zone B streaming controller as a prefetch hint

Parameterized via config registers at model-load time: n_heads, d_model, d_head, n_experts, top_K, attention variant (MHA/GQA/MQA selector). Topology is frozen; dimensions are not.

Zone B — FLEX  (Reprogrammable per model update)
	•	Expert weight tile store: all expert FFN matrices in external DDR4 (16–32 GB), organized by expert index
	•	BRAM cache: holds active expert tiles (current + next, double-buffered). On KR260 / ZCU104: ~5–9 MB BRAM
	•	Weight streaming controller: receives prefetch hints from Zone A router, issues DMA reads for next expert tiles before they are needed
	•	Dequantization unit: MXFP4/INT4 → BF16 at the cache-to-compute boundary
	•	Config register bank: model hyperparameters written by host at model swap time

2.2  Dataflow for a Single Token (MoE)

  Token embedding lookup
       │
       ▼
  ┌────────────────────────────────────────────────┐  ZONE A
  │  Attention Engine  (QKV → softmax → output)   │  (fixed)
  └────────────────────────────┬───────────────────┘
                               │  hidden state
       ┌───────────────────────▼──────────────────┐  ZONE A
       │  Expert Router  (softmax → top-K indices) │  (fixed)
       └───────────┬──────────────────┬────────────┘
                   │  expert indices   │  PREFETCH HINT
                   │                   ▼
                   │         ┌─────────────────────┐  ZONE B
                   │         │  Streaming Controller│  (flex)
                   │         │  DMA: expert N+1     │
                   │         │  tiles → BRAM        │
                   │         └─────────────────────┘
                   ▼
       ┌───────────────────────────────────────────┐  ZONE A
       │  FFN Engine  (reads from BRAM weight cache)│  (fixed)
       │  Expert 1 + Expert 2 (top-K)              │
       └───────────────────────────────────────────┘
                   │  output token logits
                   ▼
             Sampling / Output



3. Expected Performance  (tok/s Analysis)
LLM decode (autoregressive token generation) is almost always memory-bandwidth-bound, not compute-bound. The fundamental equation is:

  tok/s  =  usable_bandwidth (GB/s)  ÷  bytes_streamed_per_token (GB/tok)

This is not a theoretical estimate — it has been validated empirically. A 2025 paper deploying LLaMA2-7B on the KV260 achieved 5.0 tok/s, reaching 85% of theoretical DDR4 bandwidth. The Hummingbird accelerator achieved 4.8 tok/s on KV260 and 8.6 tok/s on ZCU104 for LLaMA3-8B, hitting 93–94% bandwidth utilization. HARDCORE/FLEX targets the same bandwidth ceiling, with the MoE prefetch advantage helping hide residual latency.

3.1  Memory Requirement: gpt-oss-20b

  Model:           gpt-oss-20b (MoE)
  Total params:    21B
  Active params:   3.6B per token (top-K expert routing)
  Quantization:    MXFP4 / INT4  (~0.5 bytes/param for MoE weights)

  Total weight storage (all experts):  21B × 0.5 = ~10.5 GB
  Active weight bytes per token:        3.6B × 0.5 = ~1.8 GB/token
  Non-MoE weights (attn, embed):        ~2 GB at BF16  (streamed once per layer)

Board Constraint:  gpt-oss-20b requires ~10.5 GB for all weights. The KV260 has only 4 GB of DDR4 — insufficient. A ZCU102/ZCU104 or KR260 with 16–32 GB DDR4 is required.

3.2  Bandwidth Calculation by Board

  ┌─────────────────────┬──────────────┬───────────────┬──────────────────────┐
  │ Board               │ DDR Capacity │ DDR Bandwidth │ Fits gpt-oss-20b?    │
  ├─────────────────────┼──────────────┼───────────────┼──────────────────────┤
  │ KV260               │ 4 GB         │ ~19 GB/s peak │ ✗  (too small)       │
  │                     │              │ ~15 GB/s real │                      │
  ├─────────────────────┼──────────────┼───────────────┼──────────────────────┤
  │ KR260               │ 16 GB        │ ~25 GB/s peak │ ✓  (fits, tight)     │
  │ (Zynq UltraScale+)  │              │ ~19 GB/s real │                      │
  ├─────────────────────┼──────────────┼───────────────┼──────────────────────┤
  │ ZCU102 / ZCU104     │ 16–32 GB     │ ~25–34 GB/s   │ ✓  (comfortable)     │
  │ (Zynq UltraScale+)  │              │ ~19–26 GB/s   │                      │
  ├─────────────────────┼──────────────┼───────────────┼──────────────────────┤
  │ Alveo U55C          │ 8 GB HBM2e   │ ~400 GB/s     │ ✗  (too small, 8 GB) │
  │ (reference)         │              │               │ but extreme BW       │
  └─────────────────────┴──────────────┴───────────────┴──────────────────────┘

3.3  Projected tok/s: gpt-oss-20b on ZCU102/ZCU104
Using the bandwidth equation, with 1.8 GB of active weight bytes streamed per token:

  Scenario A — Naive streaming (no MoE prefetch, DDR latency exposed):
    Effective BW:  ~15 GB/s  (latency-limited, not bandwidth-limited)
    tok/s:         15 ÷ 1.8 ≈ 8 tok/s

  Scenario B — HARDCORE/FLEX with MoE-guided prefetch (target):
    Effective BW:  ~22 GB/s  (prefetch hides latency, near-peak bandwidth use)
    tok/s:         22 ÷ 1.8 ≈ 12 tok/s

  Scenario C — Optimistic (95% BW utilization, near Hummingbird benchmark):
    Effective BW:  ~25 GB/s
    tok/s:         25 ÷ 1.8 ≈ 14 tok/s

Projected Range:  10–14 tok/s on gpt-oss-20b (ZCU102/ZCU104). Validated by analogy to Hummingbird achieving 8.6 tok/s on LLaMA3-8B (7B active params) on the same board family — our 3.6B active params gives proportionally higher throughput.

3.4  Comparison Baseline

  ┌──────────────────────────────────┬────────────┬───────────────────────────┐
  │ Platform                         │ tok/s      │ Notes                     │
  ├──────────────────────────────────┼────────────┼───────────────────────────┤
  │ CPU  (Apple M3, gpt-oss-20b)     │ ~2–4       │ RAM bandwidth limited      │
  │ Consumer GPU (RTX 4090)          │ ~25–40     │ 24 GB VRAM, fits at MXFP4 │
  │ H100 (reference, cloud)          │ ~180–220   │ 80 GB HBM, full batch      │
  ├──────────────────────────────────┼────────────┼───────────────────────────┤
  │ HARDCORE/FLEX  (ZCU104, target)  │ ~10–14     │ 1 user, single token stream│
  │ KV260 LLaMA2-7B baseline (paper) │ ~5         │ 7B active params, INT4     │
  │ Hummingbird ZCU104 LLaMA3-8B     │ ~8.6       │ 8B active params, INT4     │
  └──────────────────────────────────┴────────────┴───────────────────────────┘

The GPU wins on raw throughput, but the comparison obscures the real claim: a ZCU104 costs ~$500–800 and consumes ~5–10W of FPGA fabric power. An RTX 4090 costs $2,000+ and consumes 450W. The HARDCORE/FLEX advantage is tok/s per watt and tok/s per dollar, not peak throughput. For single-user edge inference or private deployment, 10–14 tok/s at a fraction of the power is a competitive position.

3.5  Phase 1 Prototype Target: gpt-oss-20b on KV260
The KV260 cannot hold all of gpt-oss-20b's weights. But it is the right board to start on because it is cheap ($250), well-documented, and the prior FPGA LLM work uses it. For Phase 1–2 development and simulation, we target:
	•	Primary prototype model: GPT-2 Small (117M params, ~60 MB at INT8) — fits entirely on-chip or in KV260 DDR4, validates the full pipeline
	•	Secondary prototype model: Llama 3.2 1B (1B params, ~500 MB at INT4) — tests the streaming controller under realistic pressure, still fits in KV260 DDR4
	•	Target production model: gpt-oss-20b on ZCU102/ZCU104 — Phase 3 board upgrade, 16+ GB DDR4, full MoE streaming



4. Development Plan
Phase 0–2 are simulation only. No board purchase required until Phase 3.

Phase 0 — Foundation  (Weeks 1–4)
	•	Nand2Tetris Part 1 — logic gates to CPU. Required hardware intuition.
	•	MIT 6.5930 lecture notes — hardware architecture for deep learning.
	•	Implement transformer + MoE routing in pure C — no frameworks. Profile: where does time go? What is the bytes-per-token for gpt-oss-20b?
	•	Toolchain: Icarus Verilog, GTKWave, Yosys, cocotb (Python testbenches).
	•	Read: Eyeriss (MIT), Gemmini (Berkeley), Hummingbird FPGA LLM paper (2025).

Phase 1 — HARDCORE Engine  (Weeks 5–14)
Build Zone A. MoE routing is a first-class module alongside attention.

1a. Systolic Array / Matrix Multiply (weeks 5–7)
	•	Parameterized systolic array, INT4 and BF16 precision
	•	Cocotb testbench: verified against numpy reference

1b. Attention Engine (weeks 7–10)
	•	QKV projection, scaled dot-product, causal mask, softmax
	•	GQA/MQA support via config register (head count mux, no topology change)
	•	RoPE fused into QK projection

1c. Expert Router (weeks 10–11)  ← NEW first-class module
	•	Softmax over router logit vector → top-K expert indices
	•	Prefetch signal bus output: selected expert indices emitted as prefetch hints to Zone B before FFN compute begins
	•	Verified: for a known input, router selects expected experts with correct logit ordering

1d. Supporting Operators (weeks 11–13)
	•	RMSNorm, SiLU/GeLU activation, embedding lookup

1e. Zone A Integration (week 14)
	•	Full 2-layer MoE transformer forward pass in simulation
	•	Outputs verified against PyTorch reference (with same expert routing decisions)

Phase 2 — FLEX Layer + MoE Streaming Controller  (Weeks 15–24)
The streaming controller is the primary engineering challenge. The MoE prefetch loop is the novel contribution.

2a. Expert-Aware Streaming Controller  (weeks 15–19)  ← primary challenge
	•	Double-buffer state machine: two BRAM banks — one serving Zone A FFN, one being loaded from DDR
	•	Prefetch interface: receives expert indices from Zone A router, immediately issues DMA read for that expert's weight tiles
	•	Latency hiding target: expert weights fully loaded into BRAM before Zone A finishes attention + router — zero stall in steady state
	•	Stall counter: instrument to measure cycles where FFN engine waits for weights — target <5%

2b. BRAM Weight Cache (weeks 19–21)
	•	BRAM tile array, address decoder by expert index and layer
	•	Dequantization: MXFP4/INT4 → BF16 at cache-to-compute boundary

2c. Config Register Bank + Model Loader (weeks 21–23)
	•	AXI-Lite registers: n_layers, n_experts, top_K, d_model, quant_format, expert_tile_offsets
	•	Host-side Python loader: reads quantized gpt-oss-20b weights, writes to DDR in expert-indexed tile format
	•	Model swap test: load Model A, run inference, write Model B weights, update registers, run inference — measure swap latency

2d. End-to-End Simulation (week 24)
	•	Full pipeline: host loader → DDR → streaming controller → BRAM → Zone A → tokens
	•	Measure simulated stall rate and bandwidth utilization
	•	Validate tok/s estimate against bandwidth model in §3

Phase 3 — FPGA Prototype  (Weeks 25–36)
Two-board strategy: start cheap on KV260, validate pipeline and streaming controller design, then move to ZCU104 for gpt-oss-20b.

Phase 3a: KV260  (weeks 25–30)  ~$250
	•	Synthesize full design with Vivado, analyze timing and area reports
	•	Deploy GPT-2 small: validate end-to-end correctness on real hardware
	•	Deploy Llama 3.2 1B: stress-test streaming controller, measure stall rate
	•	Measure real tokens/sec and board power — establish baseline

Phase 3b: ZCU102 or ZCU104  (weeks 31–36)  ~$800–1,200
	•	16–32 GB DDR4, ~25–34 GB/s peak bandwidth — sufficient for gpt-oss-20b
	•	Deploy gpt-oss-20b: first real MoE inference run on HARDCORE/FLEX
	•	Benchmark: target 10–14 tok/s, measure actual MoE prefetch effectiveness
	•	Compare stall rate with and without prefetch hints from router — quantify the MoE advantage
	•	Document: area utilization, clock frequency, power, tok/s, stall rate

Phase 4 — Research Directions  (Weeks 37+)
1-Bit / Sub-INT4 Quantization
BitNet-style 1-bit weights reduce bytes_per_token by 4–8x vs INT4, directly multiplying tok/s by the same factor. At 1-bit, the systolic array multiply becomes a conditional add — nearly free in hardware. This alone could push the target to 50–80 tok/s on the same board. A publishable contribution.

CGRA Research Track  (highest academic value)
HARDCORE/FLEX is a concrete instance of the broader question: what does a CGRA look like when optimized specifically for MoE transformer inference? The stable/variable partition is the CGRA's coarse granularity; the expert prefetch loop is a novel dataflow optimization. The framing of 'hardware that mirrors the model's own architectural partition' is a clean research claim with a gap in the literature. Target venues: DAC, MICRO, ASPLOS, or ISCA.

Tiny Tapeout Submission
Take the expert router + prefetch signal bus from Zone A — the most novel module — and submit to Tiny Tapeout for actual ASIC fabrication (~$300). Real silicon validates timing on a real process node and closes the prototype-to-chip loop.



5. Hardware, Tools & References
Board Strategy
	•	Phase 0–2: No hardware — simulation only (free)
	•	Phase 3a: AMD Kria KV260 (~$250) — pipeline validation with small models
	•	Phase 3b: AMD ZCU102 or ZCU104 (~$800–1,200) — full gpt-oss-20b MoE inference
	•	Not recommended: Alveo U55C/U280 ($5k+) — HBM is overkill for this scale and breaks the hobbyist accessibility story

Toolchain
	•	Icarus Verilog + GTKWave — simulation and waveform viewing (free)
	•	Yosys — open-source synthesis for quick area estimates
	•	Vivado (free tier) — synthesis and P&R for Xilinx/AMD parts
	•	cocotb — Python testbench framework; write hardware tests in Python
	•	llama.cpp / gguf tools — quantize and inspect gpt-oss-20b weights for the model loader

Key Papers
	•	Hummingbird: LLM Inference on Embedded FPGAs (2025) — direct benchmark baseline for our tok/s estimates
	•	LLaMA2-7B on KV260 (2025) — establishes 5 tok/s at 85% DDR4 bandwidth utilization
	•	Eyeriss: Energy-Efficient Accelerator for Deep CNNs — MIT (2016)
	•	Gemmini: Systematic Deep-Learning Architecture Evaluation — Berkeley (2021)
	•	BitNet: Scaling 1-bit Transformers — Microsoft (2023)
	•	GQA: Training Generalized Multi-Query Transformer Models — Google (2023)
	•	gpt-oss-120b & gpt-oss-20b Model Card — OpenAI (arXiv:2508.10925, 2025)
	•	Taalas launch post — taalas.com (February 2026) — the direct inspiration



6. Definition of Success
The project succeeds at the end of Phase 3b if all five of the following are true:

	•	End-to-end MoE inference on FPGA.  gpt-oss-20b produces correct output tokens from HARDCORE/FLEX hardware on ZCU102/ZCU104, verified against a PyTorch reference.
	•	Model swapping works.  Zone A is synthesized once. Swapping to a new model updates only DDR weights and config registers. Swap time measured in seconds.
	•	tok/s within projected range.  Measured throughput is 10–14 tok/s on gpt-oss-20b, consistent with the §3 bandwidth model.
	•	MoE prefetch advantage is measurable.  Stall rate with router prefetch hints is materially lower than without. Quantifies the novel architectural contribution.
	•	Architecture is documented.  Technical write-up covers the HARDCORE/FLEX partition, MoE dataflow, memory hierarchy, measured results, and honest discussion of limitations. Shareable as portfolio or research preprint.

North Star:  A chip that knows how to think — and whose model's own routing decisions tell it what to remember next. Zone A is the brain. Zone B is the memory. The MoE router is the bridge between them.

