---
layout: post
title:  "llama.cpp: When Resources are Limited (Naive Optimization)"
date:   2026-12-25 15:00:00 +0300
---

![llama.cpp naive Optimization](/assets/images/2026-12-25-llamacpp-naive-optimization/llamacpp_naive_optimization.jpg)
<br>
<br>

<a id="intro"></a>
## Introduction

My experience optimizing **llama.cpp** for local single-user use. This article covers the scenario where **llama.cpp** runs on a single PC and is used by a single user in a single thread. This is the typical home-use scenario, though not only home use: many work tasks can run in the same mode. I think the idea is clear.

Home hardware is usually limited in its specs. The main critical limitation is the amount of memory, so we will focus on memory optimization first.

Test configuration:
- MB: Gigabyte A520M, CPU: AMD Ryzen 5 PRO 3600 (6 cores, 12 logical threads), RAM: 32GB DDR4 3200 MT/s (16+16)
- GPU: Gigabyte GeForce RTX 3060 12GB, CUDA Version: 13.2
- OS: Ubuntu 22.04

Models used:
- Gemma3 12B, quantized to Q6K, 49 layers, GGUF format.
- Gemma3 4B, quantized to Q8, 35 layers, GGUF format.

Let's begin.

<a id="navigation"></a>
## Navigation
- [Introduction](#intro)
- [Part 1: Proper Installation](#installation)
- [Part 2: Choosing the Backend \(llama‑cli, llama‑completion, llama‑server\)](#backend)
- [Part 3: Model Layers on the GPU](#gpu_layers)
- [Part 4: Context Length](#ctx_size)
- [Part 5: KV Cache Quantization](#kv_quant)
- [Part 6: Flash Attention](#flash_attn)
- [Part 7: SWA Cache](#swa_cache)


<a id="installation"></a>
## Part 1: Proper Installation

First, you need to build **llama.cpp** correctly.

Short outline:<br>
**1**. Clone the repository:<br>
`git clone https://github.com/ggerganov/llama.cpp /home/user/llama.cpp_install`

**2**. Set environment variables for the current session so the compiler can find the installed CUDA libraries:<br>
`export CUDA_HOME=/usr/local/cuda-13.1 && export PATH=/usr/local/cuda-13.1/bin:$PATH && export LD_LIBRARY_PATH=/usr/local/cuda-13.1/targets/x86_64-linux/lib:$LD_LIBRARY_PATH`

**3**. Go to the directory with the downloaded source code.

**4**. Configure the build:<br>
```bash
cmake -B /home/user/llama.cpp_release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_QUANTS=all \
  -DCMAKE_CUDA_ARCHITECTURES="86" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
  -DCMAKE_C_COMPILER=/usr/bin/gcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_BUILD_TYPE=Release
```

5. Run the build:<br>
`cmake --build /home/user/llama.cpp_release -j$(nproc)`

Notes on the flags:<br>
**-DGGML_CUDA=ON** - enables CUDA support, so computations (or part of them) can be offloaded to the GPU;

**-DGGML_CUDA_FA=ON** - enables Flash Attention support for CUDA. What Flash Attention is and how it is used is covered below. In current **llama.cpp** versions GGML_CUDA_FA is enabled by default, but it is better to set it explicitly;

**-DGGML_CUDA_FA_QUANTS=all** - enables all KV cache quantization types in CUDA builds (more on this below).<br>
If you don't need all KV cache quantization types, you can leave the default. In that case the build includes the following quantization pairs (the values for K and V are specified independently, separated by a hyphen): "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3". Alternatively, you can specify only the pairs you need, for example: "-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q4_0-q8_0;q8_0-q8_0;f16-q8_0"". Specifying only the required KV cache quantization types noticeably reduces the build size and leaves out unneeded code.

KV cache quantization types available for CUDA:<br>
`"q4_0, q4_1, q5_0, q5_1, q8_0, bf16, f16, f32, f8_e4m3".`

Note that K and V can use different quantization formats. Setting the flag to "all" ("-DGGML_CUDA_FA_QUANTS=all") builds all possible pair combinations, which is often excessive.

KV cache quantization types available for CPU:<br>
`"q4_0, q4_1, q5_0, q5_1, q8_0, bf16, f16, f32, iq4_nl".`

> Note:<br>
\- Every build always includes support for the "f16-f16" (float16) KV cache format, which is the default.<br>
\- On CPU, all KV cache quantization types and all pair combinations are always available. No special build options are needed.

Moving on.

**-DCMAKE_BUILD_TYPE=Release** - sets the build type to Release. In current **llama.cpp** versions, Release is selected by default, but it is better to specify it explicitly so you don't accidentally build, for example, a Debug version.


#### Differences between build types
The Release build is optimized for inference, contains no extra debugging mechanisms, and is the fastest variant of **llama.cpp**.

There are other build types:<br>
- **Debug**: a build for debugging. It contains a lot of extra code, has no optimizations, runs very slowly on CPU, and is not recommended for use as a backend;
- **RelWithDebInfo** (Release With Debug Information): a Release build with added (reduced) debugging information. Used when you need good performance with basic debugging tools. Performance is almost the same as Release, but the build is much larger;
- **MinSizeRel** (Minimum Size Release): a lighter version of Release. It takes slightly less disk space than Release, but is slightly less optimized for performance. It can be a good option for mobile and embedded devices. For most cases, it is better to use the regular Release build.

Directory sizes of the different build types:<br>
- **./llama.cpp_cuda_debug: 2.0G.**
- **./llama.cpp_cuda_release: 445M.**
- **./llama.cpp_cuda_reldeb: 2.7G.**
- **./llama.cpp_cuda_min: 412M.**

- ./llama.cpp_cuda_release_kvdef: 362M.
- ./llama.cpp_cuda_min_q8: 328M.

> All builds were compiled with support for all KV cache quantization types: "-DGGML_CUDA_FA_QUANTS=all".

- The **Debug** build takes 2.0G (vs. 445M for **Release**). It contains a lot of extra functionality that is not needed for normal inference;
- The **RelWithDebInfo** build takes even more space (2.7G), but runs faster than **Debug**;
- The **MinSizeRel** build takes the least space: 412M.

Pay attention to two builds in particular:
- **llama.cpp_cuda_release_kvdef**: a **Release** build without support for all KV cache quantization types (the flag was not specified). It takes 362M vs. 445M with all quantization types;
- **llama.cpp_cuda_min_q8**: a **MinSizeRel** build with KV cache quantization support only for the "q8_0-q8_0" pair (K and V respectively). It takes 328M vs. 412M with all quantization types.

For comparison, builds of **llama.cpp** without CUDA support:<br>
- ./llama.cpp_cpu_release: 169M
- ./llama.cpp_cpu_min: 148M
- ./llama.cpp_cpu_debug: 1.5G

These builds are much smaller, and the size difference between **Release/MinSizeRel** and **Debug** is even larger.

#### Performance
As mentioned above, **Release** is the fastest build type and Debug is the slowest. However, when **llama.cpp** is built with CUDA support and all critical computations run on the GPU, the difference may be insignificant. For CPU-only builds, the performance difference between **Release/MinSizeRel** and **Debug** can be critical (several times, or even an order of magnitude).

Below are short benchmarks on my AMD Ryzen 5 PRO 3600 (6 cores, 12 logical threads).

Benchmark command:<br>
`llama-bench -m $MODEL_PATH -t 6 -p 512 -n 128`

Here:<br>
- **$MODEL_PATH** is an environment variable with the full path to the model file, for example: /home/models/gemma3_12b_it_q6k.gguf
- **-t 6** - number of CPU threads. Here it equals the number of physical cores of the Ryzen 5 PRO 3600;
- **-p 512** - prefill (prompt processing). **llama-bench** generates a prompt of 512 tokens and measures how fast the incoming prompt is processed. This is mostly compute-bound;
- **-n 128** - decode (generation). The model generates a 128-token response and **llama-bench** measures the generation speed. This is mostly memory-bandwidth-bound.

The benchmark runs 5 times (**-r 5** is the default and was not specified), then **llama-bench** shows the average results, where: "**pp512**" is the prompt processing speed (higher is better); "**tg128**" is the generation speed (higher is better). Both metrics are measured in tokens per second.

Results (all computations ran on the CPU only):<br>
```
./llama.cpp_cpu_release:
pp512: 24.79 ± 0.05
tg128: 4.32 ± 0.00

./llama.cpp_cpu_min:
pp512: 20.93 ± 0.02
tg128: 4.27 ± 0.00

./llama.cpp_cpu_debug:
pp512: 1.90 ± 0.00
tg128: 0.60 ± 0.00
```

I think the results are clear:<br>
- **Release** is the fastest (24.79/4.32);
- **MinSizeRel** is slower than Release, but the difference is not critical (20.93/4.27);
- **Debug** is practically unusable for inference (1.90/0.60). Prompt processing is 13 times slower than Release, and generation is 7 times slower.

Now let's run the benchmark for **Release** with 12 threads (llama-bench -t 12) instead of the original 6. The results:<br>
```
pp512: 27.28 ± 0.02
tg128: 4.00 ± 0.01
```

For reference, the results with 6 threads:<br>
```
pp512: 24.79 ± 0.05
tg128: 4.32 ± 0.00
```

Prompt processing became faster with 12 threads than with 6 (**27.28** vs. **24.79**), while generation speed dropped (**4.00** vs. **4.32**).

What does this tell us? Prefill (pp512) is mostly compute-bound (CPU). With more threads (here 12, matching the number of logical CPU threads), the physical cores idle less: the second thread on a physical core executes its instructions while the first one waits for data from cache or memory. This keeps the core busier and uses CPU resources more efficiently, so more work gets done per unit of time.

Generation (tg128) is mostly limited by memory bandwidth. With many threads, they all access memory at the same time and compete for the memory bus and cache. Synchronization overhead also grows. As a result, generation speed drops. Increasing the number of threads further may degrade generation speed even more (depending on the specific configuration and hardware).

Now let's run the benchmark on **llama.cpp** with **CUDA** support and compare the different builds. Add the option to place all model layers on the GPU (**-ngl 99**) to the benchmark command:<br>
`llama-bench -m $MODEL_PATH -p 512 -n 128 -ngl 99`

The thread count parameter (**-t 6/12**) is also removed from the command. It is no longer needed because all main computations run on the **GPU**.

Results:<br>
```
./llama.cpp_cuda_release:
pp512: 1342.27 ± 5.47
tg128: 32.29 ± 0.01

./llama.cpp_cuda_min:
pp512: 1329.94 ± 6.76
tg128: 32.27 ± 0.01

./llama.cpp_cuda_debug:
pp512: 1205.56 ± 5.74
tg128: 31.98 ± 0.01
```

The results speak for themselves. I will only note that the difference between **Release/MinSizeRel** and ***Debug*** is quite small in this case.
<br>
<br>

---
<br>

<u>In short, what to choose:</u><br>
- For inference and maximum performance: Release;
- For debugging and experiments: Debug;
- For inference with debugging capabilities: RelWithDebInfo;
- For mobile and embedded devices: MinSizeRel.

[Back to navigation ↑](#navigation)
<br>
<br>

<a id="backend"></a>
## Part 2: Choosing the Backend

**llama.cpp** has 3 main tools for running LLM inference:<br>
- **llama-cli**: for working in the terminal, focused on chat-style interaction with the LLM;
- **llama-completion**: for working in the terminal, but focused on single calls (send a request, get a response, exit). Chat mode is supported, but it is not the main use case;
- **llama-server**: a server backend. After it starts, you can connect to it by IP address and port (by default 127.0.0.1:9931), including through an OpenAI-compatible API. llama-server is optimized for multi-user and multi-threaded operation. It also includes a **Web UI** (currently a SvelteKit-based WebUI), which lets you interact with the LLM in a graphical interface out of the box.

These are the 3 main ways to run LLM inference with **llama.cpp**. There are also llama-simple and other tools, but they are not the main inference solutions.

Since some point, **llama-cli** and **llama-server** run on the same engine, while **llama-completion** stayed on the old (legacy) one. You can read about the background of this split here, for example:<br>
<https://github.com/ggml-org/llama.cpp/issues/11202><br>
<https://github.com/ggml-org/llama.cpp/discussions/17618><br>
<https://github.com/ggml-org/llama.cpp/pull/17824>

Why does this matter? The tools work differently. Generation speed, memory consumption, and so on may differ.

Many people use **llama-server** for their work, including in regular single-user mode. This is understandable: llama-server is often more convenient, simpler, and usually faster (depending on the specific version, configuration, and backend). But llama-server can consume more memory (again, depending on the version and configuration). In my opinion, llama-server is often excessive for single-user use (this is purely my personal opinion).

For some models in higher quantizations (**Q6-Q8**), I was only able to run them fully on the GPU (all model layers) with **llama-completion**. With llama-completion I could also set a larger context window. However, llama-completion requires you to write your own wrapper for processing and post-processing data and to configure templates yourself, which **llama-cli** and **llama-server** do out of the box.

All measurements in this article were made with **llama-completion**.
<br>
<br>

---
<br>

<u>In short, what to choose:</u><br>
- For reliability and convenience: llama-server;
- For a graphical interface (Web UI): llama-server;
- For working with the backend through an OpenAI-compatible API: llama-server;
- For multi-user and multi-threaded operation: llama-server;
- To quickly run an LLM in the terminal: llama-cli or llama-completion;
- For chatting with an LLM in the terminal: llama-cli;
- For single calls in the terminal: llama-completion;
- For low-level work with an LLM, where the prompt and model responses are raw data that you process and post-process yourself: llama-completion;
- For single calls from external environments (for example, from Python) with your own response handling: llama-completion;
- With limited resources, llama-completion may use less memory (depending on the version, configuration, and backend).

[Back to navigation ↑](#navigation)
<br>
<br>

<a id="gpu_layers"></a>
## Part 3: Model Layers on the GPU

This point may seem obvious to many, but it still needs to be stated.

The more model layers are placed on the **GPU (VRAM)**, the faster the model runs. Depending on the configuration, the speedup can be tens of times compared to CPU and regular RAM.

By default, **llama.cpp** automatically distributes model layers between the GPU and CPU and tries to fit as many layers as possible on the GPU.

The parameter for placing layers on the GPU:<br>
`"-ngl, --gpu-layers, --n-gpu-layers N"`

If VRAM allows, it is better to place all layers on the GPU:<br>
"**\-\-n-gpu-layers all**", or commonly just "**\-\-n-gpu-layers 99**". If this parameter is not set at all, "**\-\-n-gpu-layers auto**" is used (**llama.cpp** tries to fit the maximum number of layers on the GPU).

Let's compare model speed with different numbers of layers on the GPU (the rest stay on the CPU/RAM).

Model: **Gemma3 4B Q8**, 35 layers. Context window: 131072 tokens (the maximum for this model).

Command:<br>
`llama-bench -m $MODEL_PATH -ngl 99,25,15 -fa 1 -p 512 -n 128 -r 3 -d 0,4096,8192,16384,32768,65536,130000 -o csv > bench_ngl.csv`

Here:<br>
- **-ngl 99,25,15**: 99 means all model layers on the GPU; 25 layers on the GPU; 15 layers on the GPU;
- **-fa 1**: Flash Attention enabled;
- **-p 512**: a generated prompt (prefill) of 512 tokens;
- **-n 128**: the model generates 128 tokens in response;
- **-r 3**: 3 runs (plus 1 warm-up run before them), used to compute the average;
- **-d 0,4096,8192,16384,32768,65536,130000**: how much context is filled before measuring (context depth);
- **-o csv > bench_ngl.csv**: export the results to a CSV file.

Results:<br>
![Comparison of prefill speed with different numbers of layers on GPU](/assets/images/2026-12-25-llamacpp-naive-optimization/ctx_gpu_ngl_pp_256.png)
*Comparison of prefill speed with different numbers of layers on GPU*

![Comparison of LLM response generation speed with different numbers of layers on GPU](/assets/images/2026-12-25-llamacpp-naive-optimization/ctx_gpu_ngl_tg_256.png)
*Comparison of LLM response generation speed with different numbers of layers on GPU*

This clearly shows how much placing all model layers on the **GPU** affects performance. This is fairly obvious, though.

What about memory consumption? And what if the model fits entirely on the **GPU**, but there is little **VRAM** left for the context window? Let's look at a larger model.

Model: **Gemma3 12B Q6K**, 49 layers. Maximum context window: **131072** tokens. Test prompt: **17404** tokens.

I empirically determined the maximum context length that can be set for this model on my configuration. It is approximately **20480-23552** tokens.

Here is a measurement with a context length of **20480** tokens:<br>
```bash
prompt eval time: 12305.1 ms (median) | mean 12300.2, σ 15.2 (0.1%), min–max 12276.2–12312.7
prompt eval:      1239.4 t/s (median) | mean 1239.9, σ 1.5 (0.1%), min–max 1238.6–1242.3
eval time:        18078.5 ms (median) | mean 18078.9, σ 2.2 (0.0%), min–max 18075.9–18082.1
eval:             28.3 t/s (median) | mean 28.3, σ 0.0 (0.0%), min–max 28.3–28.3
pp per run:       1242.3, 1240.5, 1239.4, 1238.7, 1238.6
tg per run:       28.3, 28.3, 28.3, 28.3, 28.3
VRAM (model+ctx+compute): 11530 MiB = 9206 + 1760 + 563
VRAM total: 11702 MiB
```

Total memory usage is **11702 MiB**, which is close to the GPU limit (**12288 MiB**), and we need to leave a small reserve for service buffers and so on. So we can't set a larger context window, because an out-of-memory error may occur.

But suppose we need a context window of **32768** tokens. Let's reduce the number of model layers on the **GPU** and increase the context window at the same time.

Set:<br>
"**\-\-n-gpu-layers 45**" - **45** of the **49** layers go to the GPU, the rest stay on the CPU;<br>
"**\-\-ctx-size 32768**" - a context window of **32768** tokens out of the **131072** maximum. The "\-\-ctx-size" parameter is covered in the next part.

Running the model:<br>
```bash
prompt eval time: 14396.7 ms (median) | mean 14393.0, σ 14.9 (0.1%), min–max 14370.2–14408.6
prompt eval:      1059.3 t/s (median) | mean 1059.6, σ 1.1 (0.1%), min–max 1058.5–1061.3
eval time:        27155.2 ms (median) | mean 27155.0, σ 9.1 (0.0%), min–max 27145.3–27167.5
eval:             18.8 t/s (median) | mean 18.8, σ 0.0 (0.0%), min–max 18.8–18.8
pp per run:       1061.3, 1060.0, 1059.3, 1059.0, 1058.5
tg per run:       18.8, 18.8, 18.8, 18.8, 18.8
VRAM (model+ctx+compute): 11527 MiB = 8505 + 2480 + 542
VRAM total: 11710 MiB
```

It worked, and everything fits. Total VRAM usage is almost identical: **11710 MiB** vs. **11702 MiB**.

Prompt processing speed and generation speed decreased:<br>
- **1059.3 t/s** vs. **1239.4 t/s** (-17.0%);
- **18.8 t/s** vs. **28.3 t/s** (-50.5%).

In return, we can now work with a larger context window at a relatively acceptable speed.
<br>
<br>

---
<br>

<u>In short, what to choose:</u><br>
- If speed matters: place the maximum number of layers on the GPU;
- If VRAM is limited or you need a large context: leave some layers on the CPU (RAM) and place the rest on the GPU (VRAM).

[Back to navigation ↑](#navigation)
<br>
<br>

<a id="ctx_size"></a>
## Part 4: Context Length

By default, the context length is taken from the model's **context size**. If the model's context length is too large for the current configuration, **llama.cpp** automatically selects the maximum allowed value, taking into account the "**\-\-fit**", "**\-\-fit-target**", and "**\-\-fit-ctx**" parameters.

> If "\-\-fit" is enabled (the default is "\-\-fit on"), **llama.cpp** uses the values of "\-\-fit-target" (default "\-\-fit-target 1024") and "\-\-fit-ctx" (default "\-\-fit-ctx 4096") to automatically calculate the allowed context length ("\-\-ctx-size"). "\-\-fit-target" sets how much memory to leave free, i.e. reserve (1024MB by default); "\-\-fit-ctx" sets the minimum context size below which "\-\-fit" cannot reduce the context to save memory (4096 tokens by default).<br>
So by default, **llama.cpp** sets "\-\-ctx-size" to be at least 4096 tokens ("\-\-fit-ctx 4096"), as large as possible (within the model's context window), and leaves 1024MB of memory free ("\-\-fit-target 1024"). All of these values can be overridden with your own limits, or "\-\-fit" can be turned off completely ("\-\-fit off").

The context length is set with the parameter:<br>
`"-c, --ctx-size N"`

You can specify any integer, but a multiple of **256** is preferable (otherwise **llama.cpp** rounds the value to a multiple of 256 itself).

What does context control give us? First, it lets you run a model with a large context on limited resources. Our test model **Gemma3 12B** (quantized to Q6K) has a context window of **131072** tokens. To place and use this model entirely on the GPU, we would need about **20GB** of memory: **~10GB** for the weights (Q6K), **~9GB** for the KV cache, and **~1GB** for auxiliary things (service buffers).

For many tasks, you can significantly reduce memory consumption and speed up inference by setting a smaller context window. Often "**\-\-ctx-size**" of **8192-16384**, or even **4096** tokens, is enough. For example, for:<br>
- Short chats;
- Summarizing small documents;
- NER tasks on medium-sized documents;
- Searching for information and answering questions about medium-sized documents;
- and similar tasks.

> I personally often use a context window of 8192 tokens. It is enough for working even with relatively large documents. I process millions of tokens per day with this context size in local inference, without needing a larger window, more VRAM, and therefore more expensive hardware.

Let's look at how much resource savings we are talking about.

Model: **Gemma3 12B Q6K**, GGUF format, 49 of 49 layers on GPU. Maximum context length: 131072 tokens.

On my test Nvidia RTX 3060 12GB, this model cannot be placed on the GPU with the maximum context window, so we have to cut it down.

**Run 1**: "\-\-ctx-size 4096", prompt of 2648 tokens.<br>
```bash
prompt eval time: 2063.0 ms (median) | mean 2061.8, σ 3.9 (0.2%), min–max 2056.3–2065.9
prompt eval:      1281.1 t/s (median) | mean 1281.9, σ 2.4 (0.2%), min–max 1279.3–1285.3
eval time:        8398.4 ms (median) | mean 8397.9, σ 1.5 (0.0%), min–max 8395.6–8399.6
eval:             30.4 t/s (median) | mean 30.4, σ 0.0 (0.0%), min–max 30.4–30.4
pp per run:       1285.3, 1283.3, 1280.3, 1279.3, 1281.1
tg per run:       30.4, 30.4, 30.4, 30.4, 30.4
VRAM (model+ctx+compute): 10490 MiB = 9206 + 736 + 547
VRAM total: 10662 MiB
```

**Run 2**: "\-\-ctx-size 8192", prompt of 2648 tokens.<br>
```bash
prompt eval time: 2063.7 ms (median) | mean 2064.2, σ 1.7 (0.1%), min–max 2062.4–2066.7
prompt eval:      1280.7 t/s (median) | mean 1280.4, σ 1.0 (0.1%), min–max 1278.8–1281.5
eval time:        8397.8 ms (median) | mean 8398.2, σ 1.0 (0.0%), min–max 8397.4–8399.9
eval:             30.4 t/s (median) | mean 30.4, σ 0.0 (0.0%), min–max 30.4–30.4
pp per run:       1281.5, 1281.0, 1280.0, 1280.7, 1278.8
tg per run:       30.4, 30.4, 30.4, 30.4, 30.4
VRAM (model+ctx+compute): 10750 MiB = 9206 + 992 + 551
VRAM total: 10922 MiB
```

**Run 3**: "\-\-ctx-size 16384", prompt of 2648 tokens.<br>
```bash
prompt eval time: 2061.0 ms (median) | mean 2060.0, σ 3.7 (0.2%), min–max 2054.3–2063.8
prompt eval:      1282.4 t/s (median) | mean 1283.0, σ 2.3 (0.2%), min–max 1280.6–1286.5
eval time:        8397.7 ms (median) | mean 8397.9, σ 1.0 (0.0%), min–max 8396.6–8399.0
eval:             30.4 t/s (median) | mean 30.4, σ 0.0 (0.0%), min–max 30.4–30.4
pp per run:       1286.5, 1283.9, 1282.4, 1281.6, 1280.6
tg per run:       30.4, 30.4, 30.4, 30.4, 30.4
VRAM (model+ctx+compute): 11270 MiB = 9206 + 1504 + 559
VRAM total: 11442 MiB
```

**Run 4**: "\-\-ctx-size 23552", prompt of 2648 tokens.<br>
```bash
prompt eval time: 2066.3 ms (median) | mean 2065.3, σ 2.9 (0.1%), min–max 2060.5–2067.8
prompt eval:      1279.1 t/s (median) | mean 1279.7, σ 1.8 (0.1%), min–max 1278.2–1282.7
eval time:        8397.3 ms (median) | mean 8397.2, σ 1.4 (0.0%), min–max 8395.2–8399.1
eval:             30.4 t/s (median) | mean 30.4, σ 0.0 (0.0%), min–max 30.4–30.4
pp per run:       1282.7, 1280.2, 1279.1, 1278.5, 1278.2
tg per run:       30.4, 30.4, 30.4, 30.4, 30.4
VRAM (model+ctx+compute): 11725 MiB = 9206 + 1952 + 566
VRAM total: 11898 MiB
```

What does this mean? As the context window ("**\-\-ctx-size**") grows, memory consumption grows. This is mostly **KV cache** memory, and to a lesser extent compute buffer memory. For comparison:<br>
- "\-\-ctx-size 4096":  VRAM (model+ctx+compute): 10490 MiB = 9206 + **736** + 547
- "\-\-ctx-size 23552": VRAM (model+ctx+compute): 11725 MiB = 9206 + **1952** + 566

With a **4096**-token context window, the KV cache needed **736 MiB**; with a **23552**-token window it needed **1952 MiB**. For reference, to run this model with the full context (**131072** tokens), the KV cache would need about **9 GiB**.

The KV cache can be reduced by quantizing the cache tensors. This is covered in the next part.

Now let's compare how context depth affects processing and generation speed using the standard **llama.cpp** benchmark.

Model: **Gemma3 4B Q8**, GGUF format, 35 of 35 layers on GPU. Context window: **131072** tokens (the maximum for this model).

Command:<br>
```llama-bench -m $MODEL_PATH -ngl 99 -fa 0 -p 512 -n 128 -r 3 -d 0,4096,8192,16384,32768,65536,130000 -o csv > bench_ctx.csv```

Here:<br>
- **-ngl 99**: all model layers on the GPU;
- **-fa 0**: Flash Attention disabled (we use the standard attention computation);
- **-p 512**: a generated prompt (prefill) of 512 tokens;
- **-n 128**: the model generates 128 tokens in response;
- **-r 3**: 3 runs (plus 1 warm-up run before them), used to compute the average;
- **-d 0,4096,8192,16384,32768,65536,130000**: how much context is filled before measuring (context depth);
- **-o csv > bench_ctx.csv**: export the results to a CSV file.

Results:<br>
![Prefill speed degradation on long context](/assets/images/2026-12-25-llamacpp-naive-optimization/ctx_pp_256.png)
*Prefill speed degradation on long context*

![LLM response generation speed degradation on long context](/assets/images/2026-12-25-llamacpp-naive-optimization/ctx_tg_256.png)
*LLM response generation speed degradation on long context*

The results speak for themselves. With a larger context window, processing and generation speed drop significantly. To clarify: this is about **the filled context**, not the context window originally set. If you set, for example, "**\-\-ctx-size 16384**" but actually use no more than **4096** tokens of context (prompt plus generation of no more than **4096** tokens), there will be no significant speed drop (the context is still too short), but memory for the whole context ("**\-\-ctx-size 16384**") will still be reserved, because it is allocated for the full length upfront.
<br>
<br>

---
<br>

<u>In short, what to choose:</u><br>
- For small and moderate requests (short chats and small documents): a small context ("\-\-ctx-size" 4096-16384 tokens);
- When you need a larger context window and VRAM is limited: place only some of the layers on the GPU (VRAM) with "\-\-n-gpu-layers" and leave the rest in RAM. Speed will drop noticeably, but in some cases this may be an acceptable solution.

[Back to navigation ↑](#navigation)
<br>
<br>

<a id="kv_quant"></a>
## Part 5: KV Cache Quantization

Besides quantizing model weights, which is done in advance (the model is re-created with reduced-precision weights), you can also quantize the **KV cache** separately. This is done during inference. This can significantly reduce the memory reserved for the KV cache. In many cases, generation quality and answer accuracy do not degrade much, especially with 8-bit quantization (**q8_0**).

KV cache quantization is set with these parameters:<br>
"**-ctk \-\-cache-type-k**" and "**-ctv \-\-cache-type-v**" for **K** and **V** respectively.

**Flash Attention** must also be enabled:<br>
"**\-\-flash-attn on**" (the default is "**\-\-flash-attn auto**", which enables it if supported).

Currently, **llama.cpp** supports the following **KV cache** quantization types:<br>
For CUDA:<br>
`"q4_0, q4_1, q5_0, q5_1, q8_0, bf16, f16, f32, f8_e4m3".`

For CPU:<br>
`"q4_0, q4_1, q5_0, q5_1, q8_0, bf16, f16, f32, iq4_nl".`

This article does not cover the differences between all types, but here is a brief note on two of them:<br>
- "**f8_e4m3**": an 8-bit float (OCP FP8 format: 4 exponent bits, 3 mantissa bits). It uses half the memory of **f16** and slightly less than **q8_0**. It can be faster than **q8_0**, but quality may be worse;
- "**iq4_nl**": a 4-bit block quantization with a non-linear value grid (part of the IQ family). Quality is usually better than **q4_0**, but it runs slower.

Let's estimate how much memory KV cache quantization can save. Skip the details of the calculation and look only at the order of magnitude.

**1**. Model: **Gemma3 12B Q6K**. 49 layers. Context window: **131072** tokens. Other parameters omitted.<br>
- **f16 (default)**: ~8670 MiB or ~9091MB (**9.1GB**);
- **q8_0**: ~4607 MiB or ~4831MB (**4.8GB**);
- **q4_0**: ~2439 MiB or ~2557MB (**2.6GB**).

**2**. Model: **Gemma3 4B Q8**. 35 layers. Context window: **131072** tokens. Other parameters omitted.<br>
- **f16 (default)**: 7168 MiB or ~7516MB (**7.5GB**);
- **q8_0**: ~3808 MiB or ~3993MB (**4.0GB**);
- **q4_0**: ~2016 MiB or ~2114MB (**2.1GB**).

The savings are obvious. And this is even though the **Gemma3** model series uses **Sliding Window Attention (SWA)**, which significantly reduces memory usage. Without SWA, these models would need **5-6 times** more memory for the KV cache.

Let's measure memory consumption and speed on a short prompt (**6744** tokens) with different KV cache quantization types.

**1**. Model: **Gemma3 12B Q6K**. Context window for the experiment: **23552** tokens (out of **131072** maximum). Prompt: **6744** tokens.

**Run 1**: "\-\-cache-type-k f16 \-\-cache-type-v f16" (**float16**, no quantization, default).<br>
```bash
prompt eval time: 4836.9 ms (median) | mean 4835.7, σ 5.0 (0.1%), min–max 4828.1–4840.2
prompt eval:      1271.7 t/s (median) | mean 1272.0, σ 1.3 (0.1%), min–max 1270.8–1274.0
eval time:        17182.9 ms (median) | mean 17183.0, σ 0.9 (0.0%), min–max 17181.8–17184.1
eval:             29.7 t/s (median) | mean 29.7, σ 0.0 (0.0%), min–max 29.7–29.7
pp per run:       1274.0, 1272.5, 1271.7, 1271.0, 1270.8
tg per run:       29.7, 29.7, 29.7, 29.7, 29.7
VRAM (model+ctx+compute): 11725 MiB = 9206 + 1952 + 566
VRAM total: 11898 MiB
```

**Run 2**: "\-\-cache-type-k q8_0 \-\-cache-type-v q8_0" (**q8_0**, 8-bit quantization).<br>
```bash
prompt eval time: 5021.3 ms (median) | mean 5019.7, σ 7.6 (0.2%), min–max 5006.4–5025.4
prompt eval:      1225.0 t/s (median) | mean 1225.4, σ 1.9 (0.2%), min–max 1224.0–1228.6
eval time:        16914.2 ms (median) | mean 16913.0, σ 3.2 (0.0%), min–max 16908.1–16915.8
eval:             30.2 t/s (median) | mean 30.2, σ 0.0 (0.0%), min–max 30.2–30.2
pp per run:       1228.6, 1225.0, 1225.0, 1224.3, 1224.0
tg per run:       30.2, 30.2, 30.2, 30.2, 30.2
VRAM (model+ctx+compute): 10823 MiB = 9206 + 1049 + 566
VRAM total: 11000 MiB
```

**Run 3**: "\-\-cache-type-k q4_0 \-\-cache-type-v q4_0" (**q4_0**, 4-bit quantization).<br>
```bash
prompt eval time: 4977.5 ms (median) | mean 4975.6, σ 7.9 (0.2%), min–max 4963.3–4983.1
prompt eval:      1235.8 t/s (median) | mean 1236.2, σ 2.0 (0.2%), min–max 1234.4–1239.3
eval time:        16883.2 ms (median) | mean 16884.1, σ 5.1 (0.0%), min–max 16876.8–16890.2
eval:             30.3 t/s (median) | mean 30.3, σ 0.0 (0.0%), min–max 30.2–30.3
pp per run:       1239.3, 1236.9, 1235.8, 1234.8, 1234.4
tg per run:       30.3, 30.3, 30.3, 30.2, 30.3
VRAM (model+ctx+compute): 10335 MiB = 9206 + 561 + 566
VRAM total: 10512 MiB
```

Summary:<br>
- VRAM used by the KV cache (f16/q8_0/q4_0): **1952/1049/561** (MiB);
- Prompt processing, prefill (f16/q8_0/q4_0): **1271.7/1225.0/1235.8** (t/s);
- Response generation (f16/q8_0/q4_0): **29.7/30.2/30.3** (t/s).

The difference in VRAM used by the KV cache is especially significant. We can also see that with KV cache quantization, prompt processing (prefill) becomes slower, while generation speed increases slightly. However, this measurement is very superficial: we only reached a context depth of **6744** tokens. A more accurate measurement of speed across the full context length for **Gemma3 4B** is shown below.

Note that we used a context window of **23552** tokens out of the **131072** maximum, because more simply doesn't fit in the **12GB** of test VRAM. Even so, VRAM usage with a quantized KV cache is clearly much lower.

What does KV cache quantization give us? Probably the most important thing is that it increases the context window at which the model can still fit entirely in **VRAM**. Another case is the ability to use a better model variant, with higher-precision weights at the same working context window (for example, **Q8** instead of the current **Q6K**). For example, for our test model **Gemma3 12B Q6K**, the available working context window is currently **23552** tokens out of **131072**, and more does not fit in **VRAM**. With 8-bit KV cache quantization (**q8_0**), the working window can be increased to **~45056** tokens; with 4-bit quantization (**q4_0**), to **~81920** tokens.

> Keep in mind that generation quality will be worse with KV cache quantization, but for many tasks it may be quite acceptable.

Let's also compare on another model.

**2**. Model: **Gemma3 4B Q8**. Context window for the experiment: **131072** tokens (the maximum for this model). Prompt: **6744** tokens.

**Run 1**: "\-\-cache-type-k f16 \-\-cache-type-v f16" (float16, no quantization, default).<br>
```bash
prompt eval time: 1359.5 ms (median) | mean 1358.1, σ 2.7 (0.2%), min–max 1354.7–1360.8
prompt eval:      4524.3 t/s (median) | mean 4529.1, σ 8.9 (0.2%), min–max 4520.3–4540.5
eval time:        7579.8 ms (median) | mean 7580.8, σ 2.5 (0.0%), min–max 7578.3–7583.9
eval:             67.4 t/s (median) | mean 67.4, σ 0.0 (0.0%), min–max 67.4–67.4
pp per run:       4540.5, 4536.6, 4523.5, 4524.3, 4520.3
tg per run:       67.4, 67.4, 67.4, 67.4, 67.4
VRAM (model+ctx+compute): 7328 MiB = 3932 + 2734 + 661
VRAM total: 7492 MiB
```

**Run 2**: "\-\-cache-type-k q8_0 \-\-cache-type-v q8_0" (q8_0, 8-bit quantization).<br>
```bash
prompt eval time: 1423.4 ms (median) | mean 1423.9, σ 1.3 (0.1%), min–max 1422.5–1425.8
prompt eval:      4321.2 t/s (median) | mean 4319.9, σ 3.8 (0.1%), min–max 4314.2–4324.0
eval time:        7513.1 ms (median) | mean 7514.8, σ 3.4 (0.0%), min–max 7511.7–7519.8
eval:             68.0 t/s (median) | mean 68.0, σ 0.0 (0.0%), min–max 68.0–68.0
pp per run:       4324.0, 4321.2, 4322.0, 4318.1, 4314.2
tg per run:       68.0, 68.0, 68.0, 68.0, 68.0
VRAM (model+ctx+compute): 6059 MiB = 3932 + 1461 + 665
VRAM total: 6226 MiB
```

**Run 3**: "\-\-cache-type-k q4_0 \-\-cache-type-v q4_0" (q4_0, 4-bit quantization).<br>
```bash
prompt eval time: 1409.7 ms (median) | mean 1409.0, σ 2.4 (0.2%), min–max 1405.2–1411.2
prompt eval:      4363.2 t/s (median) | mean 4365.5, σ 7.3 (0.2%), min–max 4358.7–4377.2
eval time:        7503.4 ms (median) | mean 7503.3, σ 0.3 (0.0%), min–max 7502.9–7503.6
eval:             68.1 t/s (median) | mean 68.1, σ 0.0 (0.0%), min–max 68.1–68.1
pp per run:       4377.2, 4367.7, 4363.2, 4360.8, 4358.7
tg per run:       68.1, 68.1, 68.1, 68.1, 68.1
VRAM (model+ctx+compute): 5376 MiB = 3932 + 777 + 665
VRAM total: 5542 MiB
```

Summary:<br>
- VRAM used by the KV cache (f16/q8_0/q4_0): **2734/1461/777** (MiB);
- Prompt processing, prefill (f16/q8_0/q4_0): **4524.3/4321.2/4363.2** (t/s);
- Response generation (f16/q8_0/q4_0): **67.4/68.0/68.1** (t/s).

The proportions are the same, and the results are similar to the previous model.

Now let's see how KV cache quantization affects speed at different context depths.

Model: **Gemma3 4B Q8**. Context window: **131072** tokens.

Let's run the standard **llama.cpp** benchmark for the following formats: **f16** (original float16, not quantized), **q8_0** (8-bit quantization), **q4_0** (4-bit quantization). Only these KV pairs will be measured: "**f16-f16**", "**q8_0-q8_0**", "**q4_0-q4_0**".

Command:<br>
```bash
for t in f16 q8_0 q4_0; do
	llama-bench -m $MODEL_PATH -ngl 99 -fa 1 -p 512 -n 128 -r 3 -d 0,4096,8192,16384,32768,65536,130000 \
	-ctk $t -ctv $t -o csv > bench_$t.csv
done
```

This produces 3 result files: **bench_f16.csv**, **bench_q8_0.csv**, **bench_q4_0.csv**.

Visualized data:<br>
![Comparison of prefill speed on GPU for KV types: f16, q8_0, q4_0](/assets/images/2026-12-25-llamacpp-naive-optimization/kv_gpu_pp_256.png)
*Comparison of prefill speed on GPU for KV types: f16, q8_0, q4_0*

![Comparison of LLM response generation speed on GPU for KV types: f16, q8_0, q4_0](/assets/images/2026-12-25-llamacpp-naive-optimization/kv_gpu_tg_256.png)
*Comparison of LLM response generation speed on GPU for KV types: f16, q8_0, q4_0*

Honestly, I expected a larger difference. Prompt processing speed (prefill) is noticeably higher with **f16**, but the difference is not critical, and both quantized variants (**q8_0** and **q4_0**) have almost the same prefill speed. Generation is the opposite: it is higher with the quantized **q8_0** and **q4_0**, especially at deep contexts.

Now let's move the computations to the **CPU** and run the same test:

A few moments later...<br>
A few moments later......<br>
A few moments later.........<br>

![Comparison of prefill speed on CPU for KV types: f16, q8_0, q4_0](/assets/images/2026-12-25-llamacpp-naive-optimization/kv_cpu_pp_256.png)
*Comparison of prefill speed on CPU for KV types: f16, q8_0, q4_0*

![Comparison of LLM response generation speed on CPU for KV types: f16, q8_0, q4_0](/assets/images/2026-12-25-llamacpp-naive-optimization/kv_cpu_tg_256.png)
*Comparison of LLM response generation speed on CPU for KV types: f16, q8_0, q4_0*

Prompt processing speed with **f16** is significantly higher than with the quantized **q8_0** and **q4_0**. Generation speed differs less and is almost identical for all three at deep contexts.
<br>
<br>

---
<br>

We compared memory consumption and speed with KV cache quantization, but we did not compare generation quality. That is a separate topic for a large article. It requires measuring perplexity and running the model on different prompts in real tasks, at different context lengths, and so on. I plan to do such a study soon, and I will add a link to the results here.

Some important points:<br>
- On a CUDA build, you need to choose supported quantization pairs. Otherwise, llama.cpp silently moves the KV cache computations to the CPU, which significantly slows down inference;
- To quantize the V cache, Flash Attention must be enabled ("\-\-flash-attn on"). For quantizing the K cache it is also recommended (for speed), but not required;
- The larger the context window, the greater the memory savings from KV cache quantization;
- With KV cache quantization, quality degrades more at long contexts, while at short contexts the degradation is less noticeable;
- Quantizing the K cache is generally considered to hurt generation quality more than quantizing the V cache. So you can try quantizing the KV cache in a mixed mode, for example "\-\-cache-type-k q8_0 \-\-cache-type-v q4_0", or quantize only V and leave K unchanged (K stays at the default f16, i.e. float16).

<u>In short, what to choose:</u><br>
- If you need a larger context window with limited memory: a q8_0 KV cache is a workable solution;
- If the model doesn't fit in memory: try quantizing the KV cache;
- If you need to free up more memory: use lower-precision types, for example q4_0.

[Back to navigation ↑](#navigation)
<br>
<br>

<a id="flash_attn"></a>
## Part 6: Flash Attention

**Flash Attention** was already mentioned at the beginning of the article and in the previous part, but this mechanism deserves a separate section.

In short, **Flash Attention** is a more efficient way to compute the attention mechanism. It runs faster and uses less memory. This is especially noticeable with large contexts. Generation quality is practically unchanged. Flash Attention speeds up prompt processing (**prefill**) the most.

Flash Attention must also be enabled ("**\-\-flash-attn on**", or the short form "**-fa on**") if **V** cache quantization ("**\-\-cache-type-v**") is used. It is also recommended (but not required) when **K** cache quantization ("**\-\-cache-type-k**") is used.

In **llama.cpp**, Flash Attention is enabled automatically by default ("**\-\-flash-attn auto**") if the selected model and configuration support it. Most modern models with a standard attention mechanism are compatible with Flash Attention.

Let's compare memory consumption and initial speed with Flash Attention enabled and disabled.

**1**. Model: **Gemma3 12B Q6K**, 49 layers on the GPU. Context window: **16384** tokens; input prompt: **6744** tokens.

**Run 1**: FA enabled.<br>
```bash
prompt eval time: 4847.9 ms (median) | mean 4843.8, σ 8.1 (0.2%), min–max 4830.9–4850.4
prompt eval:      1268.8 t/s (median) | mean 1269.9, σ 2.1 (0.2%), min–max 1268.1–1273.3
eval time:        17188.2 ms (median) | mean 17187.7, σ 3.0 (0.0%), min–max 17184.1–17191.3
eval:             29.7 t/s (median) | mean 29.7, σ 0.0 (0.0%), min–max 29.7–29.7
pp per run:       1273.3, 1270.6, 1268.8, 1268.5, 1268.1
tg per run:       29.7, 29.7, 29.7, 29.7, 29.7
VRAM (model+ctx+compute): 11270 MiB = 9206 + 1504 + 559
VRAM total: 11442 MiB
```

**Run 2**: FA disabled.<br>
```bash
prompt eval time: 5739.3 ms (median) | mean 5740.4, σ 10.2 (0.2%), min–max 5728.2–5752.9
prompt eval:      1071.7 t/s (median) | mean 1071.5, σ 1.9 (0.2%), min–max 1069.2–1073.8
eval time:        18153.5 ms (median) | mean 18151.9, σ 5.0 (0.0%), min–max 18144.7–18156.3
eval:             28.1 t/s (median) | mean 28.1, σ 0.0 (0.0%), min–max 28.1–28.2
pp per run:       1073.8, 1072.8, 1071.7, 1070.1, 1069.2
tg per run:       28.2, 28.2, 28.1, 28.1, 28.1
VRAM (model+ctx+compute): 11319 MiB = 9206 + 1504 + 609
VRAM total: 11600 MiB
```

Summary of the results:<br>
- With Flash Attention enabled, the compute buffer needed slightly less memory: **559MB** vs. **609MB**;
- Average prompt processing speed (prefill): **1268.8 t/s** vs. **1071.7 t/s**;
- Average generation speed: **29.7 t/s** vs. **28.1 t/s**.

Important note:<br>
- The context window was only **16384** tokens out of **131072**;
- We did not fill the whole context to measure speed at different depths. The input prompt was only **6744** tokens. Measurements at different depths with the standard **llama-bench** are shown below.

**2**. Model: **Gemma3 4B Q8**, 35 layers on the GPU. Context window: **131072** tokens; input prompt: **6744** tokens.

**Run 1**: FA enabled.<br>
```bash
prompt eval time: 1358.1 ms (median) | mean 1357.4, σ 3.0 (0.2%), min–max 1352.3–1359.7
prompt eval:      4529.0 t/s (median) | mean 4531.4, σ 10.0 (0.2%), min–max 4523.7–4548.5
eval time:        7576.4 ms (median) | mean 7577.2, σ 2.7 (0.0%), min–max 7574.1–7580.1
eval:             67.5 t/s (median) | mean 67.4, σ 0.0 (0.0%), min–max 67.4–67.5
pp per run:       4548.5, 4530.7, 4529.0, 4525.2, 4523.7
tg per run:       67.5, 67.4, 67.4, 67.5, 67.5
VRAM (model+ctx+compute): 7328 MiB = 3932 + 2734 + 661
VRAM total: 7492 MiB
```

**Run 2**: FA disabled.<br>
```bash
prompt eval time: 1735.1 ms (median) | mean 1735.7, σ 1.5 (0.1%), min–max 1733.8–1737.6
prompt eval:      3545.0 t/s (median) | mean 3543.9, σ 3.1 (0.1%), min–max 3539.9–3547.7
eval time:        7918.2 ms (median) | mean 7919.3, σ 3.0 (0.0%), min–max 7917.5–7924.6
eval:             64.5 t/s (median) | mean 64.5, σ 0.0 (0.0%), min–max 64.5–64.5
pp per run:       3547.7, 3545.2, 3545.0, 3541.7, 3539.9
tg per run:       64.5, 64.5, 64.5, 64.5, 64.5
VRAM (model+ctx+compute): 9005 MiB = 3932 + 2734 + 2339
VRAM total: 9232 MiB
```

Summary of the results:<br>
- With Flash Attention enabled, the compute buffer needed significantly less memory: **661MB** vs. **2339MB** (**3.5 times less**);
- Average prompt processing speed (prefill): **4529.0 t/s** vs. **3545.0 t/s** (a difference of about 1000 t/s, or **27.76%**);
- Average generation speed: **67.5 t/s** vs. **64.5 t/s** (Flash Attention affects generation speed less than prefill).

Now let's compare at depth in the context using the standard **llama.cpp** benchmark.

Command:<br>
```llama-bench -m $MODEL_PATH -ngl 99 -fa 0,1 -p 512 -n 128 -r 3 -d 0,4096,8192,16384,32768,65536,130000 -o csv > bench_fa0-1.csv```

Here:<br>
- **-ngl 99**: all model layers on the GPU;
- **-fa 0,1**: measure with Flash Attention disabled, then enabled;
- **-p 512**: a generated prompt (prefill) of 512 tokens;
- **-n 128**: the model generates 128 tokens in response;
- **-r 3**: 3 runs (plus 1 warm-up run before them), used to compute the average;
- **-d 0,4096,8192,16384,32768,65536,130000**: how much context is filled before measuring (context depth);
- **-o csv > bench_fa0-1.csv**: export the results to a CSV file.

Results:<br>
![Effect of Flash Attention on input prompt processing speed (prefill)](/assets/images/2026-12-25-llamacpp-naive-optimization/fa_compare_pp_256.png)
*Effect of Flash Attention on input prompt processing speed (prefill)*

![Effect of Flash Attention on LLM response generation speed](/assets/images/2026-12-25-llamacpp-naive-optimization/fa_compare_tg_256.png)
*Effect of Flash Attention on LLM response generation speed*

I think the result is obvious: **Flash Attention** makes a big difference.

<u>In short, what to choose:</u><br>
- If your configuration and the model architecture allow it (most modern models do), enable Flash Attention. It improves both computation speed and memory usage.

[Back to navigation ↑](#navigation)
<br>
<br>

<a id="swa_cache"></a>
## Part 7: SWA Cache

When memory is limited (primarily **VRAM**), make sure the **SWA cache** is not enabled (in current **llama.cpp** versions it is disabled by default; it is enabled with the "**\-\-swa-full**" parameter).

The SWA cache only works with models whose architecture natively uses SWA (**Sliding Window Attention**). For example: **Gemma2**, **Gemma3**, **Gemma4**, **Mistral 7B**, and some others.

What is SWA?
In the classic attention mechanism (**Full Attention**), each token attends to all other tokens across the entire sequence (the context length). As the context length grows, computational complexity and memory consumption increase significantly. Sliding Window Attention (**SWA**) solves this problem: instead of attending to all tokens in the whole context, each token attends only to nearby tokens within a limited attention window. For example, in **Gemma2** this window is **4096** tokens; in **Gemma3** it is **1024** tokens. Note also that **Gemma2** alternates SWA and full attention layers (1 SWA layer / 1 full attention layer), while **Gemma3** uses 5 SWA layers / 1 full attention layer. This can differ depending on the model architecture.

The problem is that with "**\-\-swa-full**" enabled, memory consumption increases significantly (especially relevant for limited **VRAM**), and there may be no speed benefit in regular single-user mode.

> **To clarify**: this is not about disabling SWA as an attention mechanism in general. It is only about the SWA cache, which in llama.cpp grows significantly as the context length increases.

You can read about SWA caching in **llama.cpp** here, for example:<br>
<https://github.com/ggml-org/llama.cpp/pull/13194><br>
\(This thread discusses whether it was worth implementing, along with some details\).

<u>In short, what to choose:</u><br>
- In single-user, single-thread mode, you don't need to enable the SWA cache (it is disabled by default);
- In multi-user or multi-threaded mode, or when you have enough memory, enabling the SWA cache can be justified (enable it with the "\-\-swa-full" flag). But this only works for models whose architecture includes sliding window attention (SWA).

[Back to navigation ↑](#navigation)
<br>
<br>

---
<br>

That's all for now. Thanks for reading.