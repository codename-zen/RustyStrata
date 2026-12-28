# RDNA 4 and this engine

How an RX 9070 XT (RDNA 4, Navi 48, `gfx1201`) works, and what the Vulkan backend asks of it when it runs Qwen4-35B-A3B.
Written on 26 December 2026 for Windows 11 and AMD's driver 26.12.1, with the results of 28 December in [part 3](#part-3-what-was-tried).

Each number has a mark:

- **[M]** measured on the PC of [QWEN4_SPEED_AND_MEMORY.md](QWEN4_SPEED_AND_MEMORY.md), or worked out from its logs.
- **[S]** from a source, linked in the text or in the [list](#sources).
- **[E]** an estimate.

Two limits of the sources:

- AMD's open Vulkan driver ends in April 2025. The Windows driver shares its parts (PAL, XGL, LLPC), but its current source is not public. What a source says about barriers was checked with `examples/rdna4_probe`.
- The measurement study of this card ran on Linux with Mesa and HIP. Costs that come from the hardware carry over, costs that come from the driver may not.

The measurements of the card were made with nothing else running on it, on the compute queue at low priority.

## Part 1: the card

### Compute units, waves and registers

| Fact | What it means for our kernels |
|---|---|
| 64 compute units in 32 pairs. A pair (WGP) has 4 SIMDs of 32 lanes and 128 KB of shared memory [S: ISA 1.2, 2.3]. | 128 SIMDs. A kernel with fewer than 128 waves leaves part of the card empty. |
| A SIMD holds up to 16 waves and 1536 vector registers, handed out in blocks of 24 for wave32 [S: ISA 3.3.2, device report]. | Up to 96 registers a lane, all 16 waves fit. Above that, fewer waves hide the waiting for memory. |
| wave32 issues each instruction once. wave64 issues most vector instructions twice [S: ISA 2.1]. | wave64 is no gain by itself. |
| `VOPD` runs two operations in one instruction, only in wave32 and only for a short list: multiply-add, add, multiply, move, min, max, select, two 16-bit float dot products, integer add, shift and AND in the second place [S: ISA 7.8]. | **The int8 dot product is not on the list.** The central instruction of our GEMV kernels never runs in pairs. |
| In wave64 a `dot4` still takes one cycle and does twice the work: 99.1 against 50.1 T multiply-adds a second [S: study, conversions-and-dots]. | Our GEMV kernels ask for wave32. Their wave64 path made writing 8% slower here [M]. |
| Most vector instructions issue once a cycle, and a dependent one waits 5 cycles. A branch costs 9 to 15 cycles [S: study, execution-core]. | Unroll short loops, and keep independent chains going. |
| Registers can grow and shrink while a wave runs, in compute shaders with wave32 [S: ISA 3.3.3]. The driver was seen to use it only for ray tracing [S: Chips and Cheese]. | Not reachable from Vulkan. |

### Matrix units

| Instruction | Cycles on one SIMD | Operations a WGP and cycle |
|---|---|---|
| f16 or bf16, 16x16x16 | 16 | 2048 |
| int8, 16x16x16 | 8 | 4096 |
| int4, 16x16x32 | 8 | 8192 |
| Sparse forms, 16x16x32 | as the dense form | twice the dense form |

[S: AMD's matrix instruction calculator. The study measured 211 TFLOPS for f16 and 421 TOPS for int8, through Vulkan too.]

- **Matrix and vector work never overlap on one SIMD** [S: calculator, study]. Loads of other waves do.
- **Loading is the limit, not multiplying.** The same int8 or f16 product runs at 210 TFLOPS from registers, at about 30 from the L2 cache and at 5 from memory [S: study, vulkan-view].
- **An int8 factor has a convenient layout in registers.** Each lane holds 8 neighbouring values of one row of A or one column of B [S: ISA 7.12.2]. That is one 64-bit load, or one of the 8-weight pieces our decoders produce.
- **LLPC turns a cooperative matrix product into the one matching `WMMA` instruction** [S: `LowerCooperativeMatrix.cpp`]. A load from memory in the "wrong" order becomes `GLOBAL_LOAD_TR`, which transposes on the way. A load from shared memory has no such instruction and goes through normal loads.
- **The driver offers only 16x16x16** [M: engine log]. The 16x16x32 int4 form and the sparse forms need HIP.

### Caches and memory

| Level | Size | Latency, cycles | Rate |
|---|---|---|---|
| Shared memory (LDS) | 64 KB a CU | 32 | 21.9 TB/s, half of that in WGP mode |
| L0 | 32 KB a CU | 81 | |
| L2 | 8 MB | 230 to 255 | 7.4 to 9.5 TB/s |
| Infinity Cache | 64 MB | 360 to 500 | 2.0 TB/s |
| GDDR6 | 16 GB | 485 to 820 | 633 GB/s of 640, or 700 when the memory clock rises to 1408 MHz |

[S: study, memory-system, lds-and-special-loads, round7.]

- **RDNA 4 has no L1 cache any more.** It was a cache on RDNA 3 and is only a buffer that joins requests now [S: Chips and Cheese]. The ISA guide still draws it.
- **Waves no longer wait for each other's loads.** On RDNA 3 data came back in one strict order for all waves [S: Chips and Cheese]. Many small waves with their own loads therefore pay more than they did.
- **Reads narrower than a 128-byte line waste the bus.** One 16-byte read in each 128 bytes gives 79 of 630 GB/s of useful data [S: study].
- **The command processor does not see the L2 cache.** It is connected to the Infinity Cache directly [S: PAL, `gfx12Barrier.cpp`]. Whatever it reads or writes needs a write-back of L2 first.
- **Compression does nothing for our buffers.** The driver turns it on by default only for buffers above 4 GB [S: PAL settings], and quantized weights do not compress [E].

### Memory the CPU and the card share

AMD's Windows driver has these types for shared memory [S: device report]:

| Where | CPU reads | Seen by both at once |
|---|---|---|
| Card, through Resizable BAR | slow, each read crosses PCIe | only the types marked device-coherent |
| RAM, not cached | slow | yes |
| RAM, cached by the CPU | fast | yes, and there is a **device-coherent type of it too** |

- A write over PCIe is sent and forgotten. A read waits for the way there and back, about 1.5 us [S: study, round11, card and CPU taking turns].
- So both directions of a handover should be writes: the card writes into cached RAM, the CPU writes into the card's memory.
- The link of this PC is PCIe 5.0 x16 [M]. Such a link copied 55 GB/s in the study [S].
- **The CPU of this PC copies at most 26 to 27 GB/s from RAM to RAM, with 1 to 8 threads. It reads 52 GB/s.** [M]

### Barriers, submissions and clocks

| Step | Cost |
|---|---|
| A barrier between two small kernels on the compute queue, on Linux | 0.65 us, and 1.1 to 1.7 us for each such kernel in all [S: study, gaming-probes] |
| A timestamp before each kernel | up to 1.1 us more on the compute queue [S: study] |
| From a submission to its first shader, on Linux | 20 us, 50 us after 1 ms of idling [S: study] |
| The same on Windows, in the engine | 40 to 60 us [M] |
| From the end of the work to the CPU, compute queue, on Linux | 20 us, or 80 to 100 us in some processes, polling or not [S: study] |
| The same on Windows | 25 to 35 us after a tiny kernel, 46 to 56 us after 8 ms of work [M] |

**Barriers on Windows, compute queue, for each of 200 kernels in a row** [M: `rdna4_probe barrier`]:

| Between the kernels | 2 KB written | 256 KB written |
|---|---|---|
| Nothing (the results are wrong) | 0.10 us | |
| Only a wait (may read old data) | 0.46 us | 19.0 us |
| The engine's global barrier | 0.58 us | 30.1 us |
| Buffer barriers, storage usage only | 0.53 us | 17.1 us |
| The engine's, with conditional rendering on | 0.68 us | 37.7 us |

**What AMD's open driver does at a barrier** [S: XGL `barrier_policy.cpp`, PAL `gfx12Barrier.cpp`]:

1. A global memory barrier always covers every kind of reader, whatever its access flags say.
2. Some of those readers, copies and indirect arguments, go around the L2 cache on this generation.
3. So **every global barrier writes the L2 cache back**, also one that names shaders only.
4. A buffer barrier covers only what its buffer's usage flags allow. For a buffer with storage usage alone it waits and clears the L0 caches, and leaves L2 alone.

The Windows driver behaves the same way: the table above shows it after a large write.
Our small kernels write little, so the lighter barrier would save 0.05 us for each of them, under 1% of a step.

**Conditional rendering on the compute queue** puts a check in front of every single dispatch, which reads its condition from memory [S: PAL `gfx12ComputeCmdBuffer.cpp`].
The barrier before it always writes L2 back.

**The clock follows the load.** Short lists of work ran at 1.8 GHz and not at 3.2, on Linux [S: study].
It rose after about 20 ms of steady work, and with pauses of 2 ms or less.
While this engine writes, the card runs at 3.28 GHz [M]: there is nothing to win here.

### What each interface reaches

| | Vulkan on Windows | HIP | DirectX 12 |
|---|---|---|---|
| int4 16x16x32 and sparse matrix instructions | no | yes | not checked |
| Cache hints, prefetch and exact registers | no | yes, with builtins and assembly | no |
| Low queue priority for a smooth desktop | yes | streams only | yes |
| Work graphs | no | no | yes |
| A mapped file as GPU memory | no: the driver refuses it through `VK_EXT_external_memory_host` [M] | pinning host memory, see [HIP.md](HIP.md) | `OpenExistingHeapFromFileMapping` |
| Submission path | PAL | also PAL | the driver's own |

- HIP does not avoid the submission cost: on Windows it runs on PAL too [S: ROCm/clr].
- Device-generated commands and work graphs decide on the card which kernels run. Our list of kernels is always the same, so they have nothing to decide.

## Part 2: how the engine uses it

Counted from the code at commit `9e31b929`, before the changes of [part 3](#part-3-what-was-tried), for the settings of the `16gb` profile.
`STRATA_VK_PROF=1` prints the real counts and times.

### One written step

A step drafts one or two tokens with the draft head, then checks them with the whole model.

| # | Step | Where |
|---|---|---|
| 1 | Copy the draft head's input to the card, replay its recorded kernels (about 80), submit, wait, read one token id. Once for each draft. | `mtp_run_inner` |
| 2 | Look up the tokens' embeddings and n-gram rows in RAM, copy them to the card. | `put_embed` |
| 3 | Replay the recorded model: one command buffer, no submission inside. | `run`, `graph` |
| 4 | In each of the 40 layers the card writes its routing, and the hidden state if an expert is missing, into its own memory. The CPU polls it over PCIe, computes the missing experts and writes the sum back. The card polls for that. | `moe_route.comp`, `cpu_worker.rs`, `mb_wait.glsl` |
| 5 | Pick the best 32 or 64 tokens of each row, submit, wait, copy them back. | `topk_rows` |
| 6 | Read the routing of all 40 layers again over PCIe, count the experts, and every 16 tokens swap up to 16 of each pool. | `after_experts` |
| 7 | After a rejected draft, copy 66 MB of layer states back, with the next submission. | `rollback` |

**Kernels and barriers of the check, for two tokens:**

| Part of a layer | Kernels | Barriers |
|---|---|---|
| Reading the hyper-connections, twice | 2 x 12 | 2 x 12 |
| DeltaNet (30 layers), or attention (10 layers) | 10 or 15 | 8 or 12 |
| Experts and shared expert | 10 | 8 |
| **All 40 layers and the head** | **about 1830** | **about 1660** |

**Weights read by one check:** 2.29 GB [M: file header].
At 640 GB/s that takes 3.6 ms.

| Part | MB | Share |
|---|---|---|
| DeltaNet matrices | 645 | 28% |
| Output matrix | 417 | 18% |
| Routed experts, 8 of 256 | 378 | 16% |
| Hyper-connections | 370 | 16% |
| Attention | 221 | 10% |
| Shared expert, router, n-grams | 260 | 11% |

### Where the time of a step goes

A fit over 126 stories and programs of the [second test round](QWEN4_SPEED_AND_MEMORY.md#second-round-a-smaller-file-drafts-and-long-chats), which recorded tokens, drafts, hit rate and time [M]:

> step = 9.0 ms + 2.0 ms for each draft + 0.0485 ms for each expert that is missing on the card

It explains 98% of the variation.
The errors are 0.09 ms, 0.07 ms and 0.0025 ms.

| | Story | Code |
|---|---|---|
| Step | 12.84 ms | 15.33 ms |
| The model for one token, nothing missing | 9.0 ms, 70% | 9.0 ms, 59% |
| Drafts and their extra rows | 2.0 ms, 16% | 3.4 ms, 22% |
| Missing experts | 1.8 ms, 14% | 2.9 ms, 19% |

- **Missing experts cost more than thought:** without that cost, writing would be 1.16x faster on stories and 1.23x on code, not 1.12x.
- **The model itself needs 2.5 times what the memory allows.** 9.0 ms against 3.6.
- After 60K tokens of chat the first number is 10.3 instead of 9.0 ms: attention then reads its blocks from RAM.

**The kernels of a check of two tokens** in a story, from `STRATA_VK_PROF=1` [M]:

| Part | Kernels | Time |
|---|---|---|
| Experts, of it 2.6 ms in the kernel that waits for the CPU's share | 385 | 5.5 ms |
| Reading and writing the hyper-connections | 931 | 2.2 ms |
| DeltaNet layers | 288 | 2.0 ms |
| Output matrix and choice of the token | 15 | 0.8 ms |
| Attention layers | 144 | 0.8 ms |

**The card also waits for the CPU before a step** [M]: 0.4 to 0.6 ms when the text has been seen before, 1.1 to 2.2 ms when it is new.
The difference is the n-gram table.
Each token reads 16 scattered rows of 11.5 GB, and on new text they are not in RAM.
On the NVMe drive of this PC the 16 rows took, without the GPU [M]:

| How they are asked for | Time |
|---|---|
| One page fault after another | 2.45 ms |
| One call for each page | 1.50 ms |
| One call for all pages | 0.22 ms |

A prompt asks for the rows of 256 tokens together: 34 ms with one call, 415 ms with a call for each page [M].

### One prompt chunk of 2048 tokens

About 706 ms at 2900 tok/s [M].

| Step | Time | Notes |
|---|---|---|
| Expert matrices | 272 ms [M, before IQ3_XXS] | Three launches a layer and step, on the int8 matrix units |
| Copying about 4460 cold experts, 5.1 GB | 206 ms [M, before IQ3_XXS], hidden behind the GPU | One CPU thread copies each into staging memory, the copy engine takes it from there |
| DeltaNet layers | 162 ms [M] | |
| Attention and block selection | 115 ms [M] | |
| Reading the routing back | 40 waits | The card idles while the CPU sorts the tokens by expert |

### A short turn

From 1045 turns with a cached chat below 8K tokens [M: server log]:

> time to the first token = 174 ms + 0.39 ms for each new token (100 to 2000 new tokens)

- **The fixed part is about the time to copy the cold experts once.** 5.1 GB at this PC's 26.5 GB/s take 192 ms.
- A turn runs two passes: the new messages, whose state is saved, and then the last few tokens of the template. A pass of only those tokens takes 45 ms [M].
- **The card is idle for half of a turn** [M]: 5.9 of every 12 ms it waits for copies.

### Where the engine works against the card

| What the card wants | What we do | Share it touches |
|---|---|---|
| Few, larger kernels | 1830 kernels for a step. Vulkan runs the plain version of the hyper-connection read, 12 kernels, where HIP has fused ones | half of the kernels, 20% of their time. Fusing them still brought nothing, see part 3 |
| Work that is ready when the card is | The CPU read the n-gram rows of a step when the step was about to run (changed, see part 3) | 0.5 to 1.5 ms of a step on new text |
| An answer from the CPU before it needs one | At most layers the CPU computes the experts that are missing on the card, and the card waits for them (its kernels are faster now, see part 3) | 2.5 to 3.3 ms of a story's check of 12 ms, 1.1 ms of a program's |
| Many small waves, no shared memory in the way | The int8 prompt kernel needs 40 KB of shared memory a workgroup. About 76 such workgroups ran at once, and about 100 with 32 KB [M: `rdna4_probe lds`] | 32% of the kernel time of a prompt |
| Copies without the CPU | Each cold expert is copied by the CPU first, at half of what the link can do | the fixed 174 ms of a short turn |
| Aligned loads of whole lines | IQ3_S and IQ2_S, 78% of the experts' bytes, are decoded with five small loads a lane. IQ3_XXS and IQ2_XXS have a version with one | the expert kernels of a step, 2 ms |

What already fits the card well:

- The model is recorded once and replayed, with no submission inside a step.
- Weights are decoded once for all tokens of a check.
- The compute queue at low priority keeps the desktop smooth.
- Copies run on the copy engine beside the prompt's kernels.

## Part 3: what was tried

Measured on 28 December 2026 with four builds that took turns: before, and after each of three changes [M].
Writing had 4 rounds of a story and a program with 450 tokens each, first as new text and then the same again.
Turns and the long prompt had 2 rounds.
The n-gram table left the page cache before each run, so that every build paid for new text alike.

### Kept: all n-gram rows in one request, ahead of the drafts

| | Before | After | |
|---|---|---|---|
| Story, new text | 101.0 tok/s | 109.2 tok/s | +8.0% |
| Program, new text | 131.8 tok/s | 142.4 tok/s | +8.0% |
| Story, seen before | 124.6 tok/s | 130.8 tok/s | +5.0% |
| Program, seen before | 157.0 tok/s | 162.7 tok/s | +3.6% |
| First token of a turn, about 370 new tokens | 430 ms | 392 ms | +9.7% |
| First token of a turn, about 1300 new tokens | 816 ms | 658 ms | +24.0% |
| A prompt of 28,737 tokens | 14.4 s | 12.4 s | +16.1% |

- A step now asks the drive for the rows of all its tokens at once, and for a token it already knows while the draft head runs. A prompt asks for 256 tokens at a time.
- All 16 texts are the same as before, and the process needs the same memory (14.3 to 14.5 GB).
- Text seen before also gains. A step of up to 8 tokens now reads its rows without waking the thread pool, which is the likely reason [E].
- The percentages compare the time of a step or of the wait, round by round.

### Kept: new CPU kernels for the experts that are missing on the card

Measured on the CPU alone, on 28 December 2026 [M]: a Ryzen 7 9700X with 8 threads and DDR5-6400.
The routing of a story and of a program was recorded, and the worker's requests were replayed at the hit rates of real runs (92%).
Main and the new version took turns.
The effect on whole answers is in the last table of this part, and it is smaller than the estimates here.

**Where the time of the missing experts goes**, for a story step of 46 missing picks (40 different experts, 50 MB):

| Part | Before | After |
|---|---|---|
| Decoding and multiplying gate, up and down | 1674 us | 884 us |
| of it waiting for RAM: gone when the weights are in the cache already | 60 us | 365 us |
| SwiGLU between them | 10 us | 11 us |
| Preparing the input and waking the threads | 75 us | 65 us |
| Threads that wait for others | 224 us | 128 us |
| Adding up and handing back | 63 us | 43 us |
| All | 2029 us | 1127 us |

- **Computing was the limit, not RAM.** A missing expert was read at 25 GB/s, and this PC reads 52 GB/s.
- 82% of these bytes are IQ3_S, and 85% of the missing experts serve one token. That case still had an AVX2 kernel with gathers.
- With the new kernels the pass takes as long as reading the same bytes and doing nothing with them.

**What changed:** `cpu_moe/vbmi.rs` decodes the five grid types with byte permutes, 64 grid lookups at once.
It needs AVX-512 VBMI, checked when the program runs. Other CPUs keep the kernels they had.
Two or three tokens that share an expert now have kernels of their own. Before, gate and up ran one for eight tokens and threw most of it away, and down decoded each row once for each token.

| One core, weights in the cache | One token | Two tokens |
|---|---|---|
| IQ3_S gate row | 129 -> 36 ns | 206 -> 48 ns |
| IQ3_S down row | 37 -> 12 ns | 74 -> 16 ns |
| IQ2_S gate row | 82 -> 51 ns | 202 -> 65 ns |

| CPU time | Main | New | |
|---|---|---|---|
| A story step | 2.35 ms | 1.50 ms | the step 7 to 8% faster [E] |
| A program step, 62 missing picks | 3.27 ms | 2.39 ms | the step 5 to 6% faster [E] |
| The last 13 tokens of a turn, 44% hits | 56 ms | 32 ms | the first token sooner [E] |

- Another program used 1 to 4 cores during this last table, so its times are higher than those above.
- The estimates count only the part of an answer that the card waits for: it works on its own experts for 45 to 70 us a layer meanwhile.
- **The results are bit for bit those of the old kernels**, for every request of the replay and for random blocks.

**With the card** [M], in three rounds of new and old in turns, with 450 tokens an answer. The figures are the time of a step:

| | Experts in 6900 MB of the card (92 to 97% hits) | Experts in 4400 MB (78 to 90% hits) |
|---|---|---|
| Story, new text | -2.6% | +10.2% |
| Program, new text | +3.5% | +11.8% |
| Story, seen before | +2.2% | +4.5% |
| Program, seen before | +4.6% | +10.2% |

- With 6900 MB the gain is about 2% and close to the noise: one slow first round makes the story's figure negative.
- With 4400 MB more experts run on the CPU, and the gain is about 9%.
- The text was the same in all 24 comparisons.
- The 6900 MB runs also had the KV cache that grows with the chat.

### Found: Windows refuses memory at about 10.6 GB

With 10.9 GB asked for on a card of 16 GB that other programs also use, the driver refused allocations of 8 to 256 MB, also for buffers in RAM, with more than 10 GB of RAM free [M].
At each refusal in the server the program's use of the card was equal to its budget, 10,568 to 10,597 MB.
`rdna4_probe alloc` tells the possible causes apart: 5 refusals with a full card, none in 3291 allocations with 2.5 GB less on it, and a larger page file did not help.
The engine now makes room when that happens. A smaller `STRATA_EXPERT_MB`, here 6300, avoids it.

**Measured and dropped** for the CPU's share:

| Idea | Result [M] |
|---|---|
| Prefetching the weights, 0.5 to 8 KB ahead | 40 us of a step at best, 0.3% |
| Chunks of 64 rows instead of 128 | No difference |
| Waking the threads once for a request instead of twice | At most 60 us of a step could go, 0.5%. Not built |
| Choosing the kernels once instead of for each request | 0.1 ms of a step could go, under 1%. Not built |

### Measured and dropped: two changes to the kernels

Both were built, measured on top of the change above, and taken out again.

| Against the version with the change above | Fused hyper-connection kernels | The same and the int8 prompt kernel in 30 KB |
|---|---|---|
| Story and program, new text | -0.8%, -2.2% | -0.6%, -2.2% |
| Story and program, seen before | +1.0%, +2.4% | +0.1%, +2.0% |
| First token, about 370 and 1300 new tokens | +2.1%, +2.8% | +1.5%, +3.5% |
| A prompt of 28,737 tokens | -1.8% | +1.4% |
| Text | other in all 16 comparisons | the same as with the fused kernels alone |

**3 kernels instead of 12 for a hyper-connection read.**

- A check of two tokens fell from 1790 to 1060 kernels, but the time of the hyper-connections only from 2.2 to 1.9 ms, and a step did not get faster.
- So a small kernel costs much less here than the 1.1 to 1.7 us of the study: 730 fewer of them changed a step by less than 0.4 ms, up or down.
- The results differ in the last digit from those of the 12 kernels. Recomputing the failed test of the norm shows why: the old kernel fits a fused multiply-add in its sum of squares, the new one a separate product and sum. AMD's driver makes that choice for each kernel.
- A last digit is enough to change a text of 450 tokens. Whether the new texts are better or worse was not judged.
- A later fused kernel must spell out `fma` and `precise` where the old one is fused. A test on the CPU cannot see this difference.

**The int8 prompt kernel in 30 KB of shared memory instead of 40.**

- It needed 32% less time for the experts of a prompt (1.93 instead of 2.85 ms for each wait) and did not change a text.
- A long prompt still gained only 1.4%. In the profile of a prompt the card is idle for 58% of the time, most likely waiting for the copies of the experts it misses.
- It would be worth another look once the copies are no longer the limit.

### Measured and dropped: settings and driver features

Measured on 26 December.
One run varies by up to 10% on code, so differences under 3% are noise here.

| Idea | Result [M] |
|---|---|
| The copy engine reads experts from the mapped file | The driver refuses file pages (`ERROR_INVALID_EXTERNAL_HANDLE`) |
| Lighter barriers | 0.05 us for a small kernel, under 1% of a step |
| No conditional rendering | No difference beyond the noise: 2.1% slower on stories, 0.2% faster on code. It also guards against a very late CPU answer |
| Handing tokens to the CPU in RAM instead of card memory | Under 10 us for each handover, about 1% of a step |
| wave64 for the GEMV kernels | 8% slower |
| The graphics queue | 11% slower on stories, 3% on code |
| Normal queue priority | No difference |
| The four norms of a read in one batch, without fusing them | No difference |
| `--prefill-cpu` for short turns | The same for 335 new tokens, 22% slower for 1100 |

## Measuring it

```bash
# every kernel of a step, and what each wait consists of
STRATA_VK_PROF=1 rustystrata bench --model <file> --gpu --backend vulkan --pp 1024 --tg 256 --mtp 2
# only the waits, almost free: how much the timestamps of the first run cost
STRATA_VK_PROF=waits rustystrata bench ...
# the measurements of the card, about a minute
cargo run --release --example rdna4_probe
```

## Sources

- AMD, ["RDNA4" Instruction Set Architecture Reference Guide](https://docs.amd.com/api/khub/documents/uQpkEvk3pv~kfAb2x~j4uw/content), 7 April 2025. "ISA" and the section above.
- AMD's open Vulkan driver, the last public versions of 29 April 2025: [PAL](https://github.com/GPUOpen-Drivers/pal) `c5e80007`, [XGL](https://github.com/GPUOpen-Drivers/xgl) `e9782eb3`, [LLPC](https://github.com/GPUOpen-Drivers/llpc) `40cb8d95` (MIT).
- [Mesa](https://gitlab.freedesktop.org/mesa/mesa) `83f308a5`, `src/amd` (MIT).
- [rdna4-study](https://github.com/j0nsh1n/rdna4-study) `35cb41d5` (MIT): measurements of an RX 9070 XT. "Study" and the file above.
- [AMD Matrix Instruction Calculator](https://github.com/ROCm/amd_matrix_instruction_calculator) `94b1f16b` (MIT).
- Chips and Cheese: [RDNA 4 at Hot Chips](https://chipsandcheese.com/p/amds-rdna4-gpu-architecture-at-hot), [out-of-order memory](https://chipsandcheese.com/p/rdna-4s-out-of-order-memory-accesses), [dynamic registers](https://chipsandcheese.com/p/dynamic-register-allocation-on-amds).
- [Device report 40974](https://vulkan.gpuinfo.org/displayreport.php?id=40974): an RX 9070 XT on Windows with driver 25.8.1.
- Khronos, [Vulkan specification, synchronization](https://docs.vulkan.org/spec/latest/chapters/synchronization.html).
- Microsoft, [OpenExistingHeapFromFileMapping](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromfilemapping).
- [ROCm/clr](https://github.com/ROCm/clr), the HIP runtime.
