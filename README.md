![LLM Optimization Handbook](images/banner.svg)

<div align="center">

# LLM Optimization Handbook

![Topics](https://img.shields.io/badge/topics-48-1fc16b) ![Stages](https://img.shields.io/badge/stages-7-1fc16b) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

</div>

This is a roadmap for making large language models faster, cheaper and smaller to run. It covers 48 topics across seven stages, from how a single request moves through the GPU to running a model in production.

Every topic links to a short explanation and to practice problems where you implement the idea in Python, CUDA or Triton and check your code against tests. Most optimization advice is easy to repeat and hard to apply, and writing the quantizer or the scheduler yourself is the quickest way to see what each technique actually changes.

![The roadmap](images/roadmap.svg)

## Table of Contents

- [Who this is for](#who-this-is-for)
- [How to use this roadmap](#how-to-use-this-roadmap)
- [Stage 1: Inference Fundamentals](#stage-1-inference-fundamentals)
- [Stage 2: Quantization](#stage-2-quantization)
- [Stage 3: KV Cache and Attention](#stage-3-kv-cache-and-attention)
- [Stage 4: Speculative Decoding and MoE](#stage-4-speculative-decoding-and-moe)
- [Stage 5: GPU Kernels](#stage-5-gpu-kernels)
- [Stage 6: Batching and Parallelism](#stage-6-batching-and-parallelism)
- [Stage 7: Serving in Production](#stage-7-serving-in-production)
- [What's next](#whats-next)

## Who this is for

This roadmap is for anyone who wants to understand why LLM inference is slow and what each optimization does about it.

- If you are an **ML engineer moving into inference**, go through the stages in order and do at least one problem per topic.
- If you are **preparing for inference or ML systems interviews**, the first three stages and the batching stage cover most of the questions that come up.
- If you already **serve models in production**, use the tables as a checklist and focus on the topics you have only ever used through a library flag.

You need to be comfortable with Python and know roughly how a transformer works. You do not need prior GPU programming experience until Stage 5.

## How to use this roadmap

Optimization works as a loop. You measure a request, find the bottleneck, apply the technique that targets that bottleneck, and measure again while checking that output quality did not drop. Stage 1 gives you the vocabulary for that loop, and every later stage attacks one of the four bottlenecks it introduces.

For each topic, read the explanation first, then solve one or two of the practice problems. Topics without a practice link are still worth reading, because later topics and real deployments depend on them.

## Stage 1: Inference Fundamentals

A request has two phases. Prefill reads the whole prompt in one parallel pass, and decode produces one token at a time while rereading the weights and the cache on every step. This stage explains why those phases hit different limits and how to measure speed in a way that holds up.

| Topic | Read | Practice |
| --- | --- | --- |
| How a request is served | [What Is an Inference Server?](https://www.tensortonic.com/projects/llm-inference/materials/what-is-an-inference-server?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |
| Attention in the forward pass | [Attention in LLMs](https://www.tensortonic.com/llm-internals/attention-mechanism?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Causal Masking for Attention](https://www.tensortonic.com/problems/causal-masking?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Scaled Dot-Product Attention](https://www.tensortonic.com/problems/inference-scaled-dot-product-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Prefill, decode and the roofline | [What is inference engineering?](https://www.tensortonic.com/guides/inference-engineering?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Analyze Prefill and Decode with the Roofline Model](https://www.tensortonic.com/problems/inference-prefill-decode-roofline?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Model memory and GPU count | [The GPU memory budget](https://www.tensortonic.com/llm-internals/quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Estimate Model Memory and Minimum GPU Count](https://www.tensortonic.com/problems/inference-model-memory-gpu-count?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Token sampling | [How to Build an Inference Server](https://www.tensortonic.com/projects/llm-inference/materials/how-to-build-an-inference-server?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Temperature, Top-k, and Top-p Sampling](https://www.tensortonic.com/problems/inference-token-sampling?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| TTFT, TPOT, ITL and throughput | [Latency, throughput, and cost](https://www.tensortonic.com/ml-design/latency?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Compute TTFT, TPOT, ITL, and Token Throughput](https://www.tensortonic.com/problems/inference-serving-metrics?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Latency percentiles | [Latency, throughput, and cost](https://www.tensortonic.com/ml-design/latency?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Percentiles / Quantiles](https://www.tensortonic.com/problems/percentiles?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Calculate P50, P95, and P99 Inference Latency](https://www.tensortonic.com/problems/inference-latency-percentiles?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |

## Stage 2: Quantization

Decode is usually limited by how many bytes it reads per token, so storing weights in fewer bits makes it faster and lets a larger model fit on the same GPU. The work is in choosing scales that keep the error small, since a few large outlier values can ruin a naive scheme.

| Topic | Read | Practice |
| --- | --- | --- |
| Number formats and mixed precision | [Mixed Precision Training: FP16 vs BF16](https://www.tensortonic.com/llm-internals/mixed-precision?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Mixed-Precision Training Memory Accountant](https://www.tensortonic.com/problems/cs336-l02-training-memory-accountant?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Symmetric INT8 quantization | [What is quantization?](https://www.tensortonic.com/llm-internals/quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Symmetric INT8 Quantization](https://www.tensortonic.com/problems/inference-symmetric-int8-quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Per-channel scales | [What is quantization?](https://www.tensortonic.com/llm-internals/quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Per-Channel Weight Quantization](https://www.tensortonic.com/problems/inference-per-channel-quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Group-wise INT4 quantization | [Quantize a Language Model to 4 Bits](https://www.tensortonic.com/projects/quantization-from-scratch?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Group-Wise INT4 Quantization](https://www.tensortonic.com/problems/inference-groupwise-int4-quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| FP8 block quantization | [What is quantization?](https://www.tensortonic.com/llm-internals/quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Block-Wise FP8 Quantization](https://www.tensortonic.com/problems/inference-blockwise-fp8-quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Outliers, GPTQ and AWQ | [LLM Quantization Explained: INT8, INT4, GPTQ and AWQ](https://www.tensortonic.com/llm-internals/quantization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |
| 4-bit fine-tuning with QLoRA | [QLoRA Explained](https://www.tensortonic.com/llm-internals/qlora?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |

## Stage 3: KV Cache and Attention

During decode, the model keeps the keys and values of every previous token so it does not recompute them. That cache often takes more memory than the weights at long context, and most modern attention variants exist to shrink it, store it in blocks or read it with fewer trips to GPU memory.

| Topic | Read | Practice |
| --- | --- | --- |
| The KV cache | [What is the KV cache?](https://www.tensortonic.com/llm-internals/kv-cache?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Decode Attention with a KV Cache](https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Autoregressive Decoding with a KV Cache](https://www.tensortonic.com/problems/inference-autoregressive-kv-cache?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Sizing the cache | [KV Cache in LLMs](https://www.tensortonic.com/llm-internals/kv-cache?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Plan KV-Cache Capacity](https://www.tensortonic.com/problems/cs336-l10-kv-cache-capacity-planner?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Calculate KV Cache Memory for MHA, MQA, GQA, and MLA](https://www.tensortonic.com/problems/inference-kv-cache-memory?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Multi-query attention | [Attention in LLMs](https://www.tensortonic.com/llm-internals/attention-mechanism?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Multi-Query Attention (MQA)](https://www.tensortonic.com/problems/inference-multi-query-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Grouped-query attention | [Attention in LLMs](https://www.tensortonic.com/llm-internals/attention-mechanism?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Causal Grouped-Query Attention](https://www.tensortonic.com/problems/cs336-l03-causal-grouped-query-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Grouped-Query Attention (GQA)](https://www.tensortonic.com/problems/inference-grouped-query-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Multi-head latent attention | [KV Cache in LLMs](https://www.tensortonic.com/llm-internals/kv-cache?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Multi-Head Latent Attention (MLA)](https://www.tensortonic.com/problems/inference-multi-head-latent-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| RoPE during decoding | [RoPE: Rotary Position Embedding Explained](https://www.tensortonic.com/llm-internals/rope?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [RoPE: Rotary Query and Key Embeddings](https://www.tensortonic.com/problems/cs336-l03-rotary-query-key-embeddings?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Rotary Position Embeddings for Decoding](https://www.tensortonic.com/problems/inference-rotary-position-embeddings?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| FlashAttention and online softmax | [FlashAttention Explained](https://www.tensortonic.com/llm-internals/flash-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Write FlashAttention Step by Step](https://www.tensortonic.com/projects/flash-attention-from-scratch?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Blockwise Online Softmax](https://www.tensortonic.com/problems/cs336-l05-blockwise-online-softmax?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [FlashAttention with Online Softmax](https://www.tensortonic.com/problems/inference-flash-attention-online-softmax?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| PagedAttention | [PagedAttention Explained](https://www.tensortonic.com/llm-internals/paged-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [PagedAttention Block Allocation](https://www.tensortonic.com/problems/inference-paged-attention-allocation?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Prefix caching | [PagedAttention Explained](https://www.tensortonic.com/llm-internals/paged-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Find Reusable Prefixes in a KV Trie](https://www.tensortonic.com/problems/cs336-l18-kv-prefix-trie?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Prefix Cache Matching and Reuse](https://www.tensortonic.com/problems/inference-prefix-cache-reuse?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |

## Stage 4: Speculative Decoding and MoE

Decode spends most of each step waiting on memory, which leaves spare compute. Speculative decoding uses it to check several drafted tokens in one pass without changing the output distribution, and mixture-of-experts models use sparse routing so each token only runs a small part of a very large model.

| Topic | Read | Practice |
| --- | --- | --- |
| Draft and verify | [Speculative Decoding in LLMs Explained](https://www.tensortonic.com/llm-internals/speculative-decoding?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Perform Exact Speculative Sampling](https://www.tensortonic.com/problems/cs336-l10-speculative-sampling?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Speculative Decoding and Token Verification](https://www.tensortonic.com/problems/inference-speculative-decoding-verification?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Acceptance rate and real speedup | [Speculative Decoding in LLMs Explained](https://www.tensortonic.com/llm-internals/speculative-decoding?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |
| Draft-free variants such as Medusa and EAGLE | [Speculative Decoding in LLMs Explained](https://www.tensortonic.com/llm-internals/speculative-decoding?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |
| Top-k expert routing | [Mixture of Experts (MoE) in LLMs Explained](https://www.tensortonic.com/llm-internals/mixture-of-experts?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Top-k MoE Router with Load Statistics](https://www.tensortonic.com/problems/cs336-l04-topk-moe-router?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Sparse MoE Top-k Expert Routing](https://www.tensortonic.com/problems/inference-moe-top-k-routing?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Token dispatch and aggregation | [Mixture of Experts (MoE) in LLMs Explained](https://www.tensortonic.com/llm-internals/mixture-of-experts?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [MoE Token Dispatch and Expert Aggregation](https://www.tensortonic.com/problems/inference-moe-dispatch-aggregation?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |

## Stage 5: GPU Kernels

Every technique above eventually runs as a GPU kernel, and fused kernels are where many of the real gains come from. The goal of this stage is to load data from GPU memory once, reuse it from fast on-chip memory and write the result once, first in CUDA and then in Triton.

| Topic | Read | Practice |
| --- | --- | --- |
| Threads, blocks and warps | [How to Learn CUDA](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Vector Addition as a CUDA Kernel](https://www.tensortonic.com/problems/vector-addition?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [GPU Occupancy Calculator](https://www.tensortonic.com/problems/cs336-l05-gpu-occupancy-calculator?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Memory coalescing and shared memory | [How to Learn CUDA](https://www.tensortonic.com/guides/how-to-learn-cuda?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Global-Memory Coalescing Counter](https://www.tensortonic.com/problems/cs336-l05-global-memory-coalescing?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Shared-Memory Bank Conflict Analyzer](https://www.tensortonic.com/problems/cs336-l05-shared-memory-bank-conflicts?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Tiled matrix multiplication | [CUDA study plan](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Tiled Matrix Multiplication as a CUDA Kernel](https://www.tensortonic.com/problems/tiled-matmul?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Reductions and softmax | [CUDA study plan](https://www.tensortonic.com/study-plans/cuda-basics?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Softmax as a CUDA Kernel](https://www.tensortonic.com/problems/softmax?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Online Softmax Kernel in Triton](https://www.tensortonic.com/problems/triton-online-softmax?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Writing kernels in Triton | [Triton study plan](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Vector Addition in Triton](https://www.tensortonic.com/problems/triton-vector-addition?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Tiled Matrix Multiplication in Triton](https://www.tensortonic.com/problems/triton-matmul?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Kernel fusion | [Triton study plan](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Fused Matmul + Bias + ReLU in Triton](https://www.tensortonic.com/problems/triton-fused-matmul-bias-relu?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [RMSNorm Forward in Triton](https://www.tensortonic.com/problems/triton-rmsnorm?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Attention kernels | [Write FlashAttention Step by Step](https://www.tensortonic.com/projects/flash-attention-from-scratch?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [FlashAttention Forward Kernel in Triton](https://www.tensortonic.com/problems/triton-flash-attention-fwd?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [KV Cache Append in Triton](https://www.tensortonic.com/problems/triton-kv-append?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |

## Stage 6: Batching and Parallelism

A single request leaves most of the GPU idle, so a server earns its throughput by scheduling many requests together. This stage covers how batches are formed and reshaped every step, and how a model is split across GPUs when it no longer fits on one.

| Topic | Read | Practice |
| --- | --- | --- |
| Dynamic batching | [How to Build an Inference Server](https://www.tensortonic.com/projects/llm-inference/materials/how-to-build-an-inference-server?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Dynamic Request Batching](https://www.tensortonic.com/problems/inference-dynamic-batching?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Continuous batching | [PagedAttention Explained](https://www.tensortonic.com/llm-internals/paged-attention?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Simulate Continuous Decode Batching](https://www.tensortonic.com/problems/cs336-l18-continuous-batching-scheduler?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Simulate Continuous Batching](https://www.tensortonic.com/problems/inference-continuous-batching?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Chunked prefill | [What is inference engineering?](https://www.tensortonic.com/guides/inference-engineering?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Simulate Chunked Prefill Scheduling](https://www.tensortonic.com/problems/inference-chunked-prefill-scheduling?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Prefill and decode disaggregation | [What is inference engineering?](https://www.tensortonic.com/guides/inference-engineering?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Simulate Disaggregated Prefill and Decode Serving](https://www.tensortonic.com/problems/inference-disaggregated-prefill-decode?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Cache-aware request routing | [LLM serving and RAG](https://www.tensortonic.com/ml-design/llm-serving?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Route Cache-Aware Prefill Requests](https://www.tensortonic.com/problems/cs336-l18-cache-aware-prefill-routing?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Collective communication | | [Calculate Collective Effective Bandwidth](https://www.tensortonic.com/problems/cs336-l07-collective-bandwidth?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Simulate Distributed Collectives](https://www.tensortonic.com/problems/cs336-l07-simulate-collectives?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Tensor parallelism | | [Reconstruct a Column-Parallel MLP Layer](https://www.tensortonic.com/problems/cs336-l07-column-parallel-mlp?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook), [Calculate Tensor Parallel Communication Cost](https://www.tensortonic.com/problems/inference-tensor-parallel-communication?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Expert parallelism | [Mixture of Experts (MoE) in LLMs Explained](https://www.tensortonic.com/llm-internals/mixture-of-experts?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Expert Parallel Routing Across GPUs](https://www.tensortonic.com/problems/inference-expert-parallel-routing?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |

## Stage 7: Serving in Production

A fast model only helps if the whole system stays fast under real traffic. This stage is about building and benchmarking the server, finding where GPU time goes, and turning throughput at your latency target into a cost you can plan around.

| Topic | Read | Practice |
| --- | --- | --- |
| Building an inference server | [Build an LLM Inference Server From Scratch](https://www.tensortonic.com/projects/llm-inference?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |
| Benchmarking method | [Latency, throughput, and cost](https://www.tensortonic.com/ml-design/latency?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |
| Profiling GPU time | [What is inference engineering?](https://www.tensortonic.com/guides/inference-engineering?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Measure Kernel Timeline Utilization](https://www.tensortonic.com/problems/cs336-l18-kernel-timeline-utilization?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Throughput and cost under a latency target | [Latency, throughput, and cost](https://www.tensortonic.com/ml-design/latency?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | [Optimize Throughput and Cost Under a Latency SLO](https://www.tensortonic.com/problems/inference-throughput-cost-slo?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) |
| Rollouts and monitoring | [Fallbacks and model rollouts](https://www.tensortonic.com/ml-design/fallbacks?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) | |

## What's next

Once the stages above feel familiar, the [Cracking Inference study plan](https://www.tensortonic.com/study-plans/cracking-inference?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) collects the inference problems from this roadmap in one place, and the [LLM Internals](https://www.tensortonic.com/llm-internals?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) pages explain each mechanism visually. To put the pieces together, [build an inference server](https://www.tensortonic.com/projects/llm-inference?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) or [quantize a language model to 4 bits](https://www.tensortonic.com/projects/quantization-from-scratch?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) end to end.

These optimizations are easier to reason about once you have written the model they speed up, and the [How to Build an LLM from Scratch](https://www.tensortonic.com/guides/build-an-llm-from-scratch?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) guide walks through building a small one stage by stage.

If you want to write the fused kernels from Stage 5 yourself, the [How to Learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=llm-optimization-handbook) guide explains how to learn Triton step by step.

## License

MIT
