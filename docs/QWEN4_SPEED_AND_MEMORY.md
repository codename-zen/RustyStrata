# Qwen4-35B-A3B: speed and memory on a 16 GB AMD card

Three changes, measured on 24 December 2026 with an RX 9070 XT 16 GB, Ryzen 7 9700X, 32 GB RAM, Windows 11 and Vulkan.
The model file is GSQ-RCO IQ3_S (16.6 GB), with a 256K context, `--kv q8 --chunk 2048 --mtp 2 --copy-drafts --cache-ram 3072`.
Every run starts a new server with the same saved expert profile.
Replies are greedy.

A [second round](#second-round-a-smaller-file-drafts-and-long-chats) on 25 December tested a smaller file, drafts and chats up to 250K tokens.

## Before and after

"Before" is the version and the `16gb` profile of the day before: KV cache on the card, 4500 MB of experts.
"After" has the KV cache in RAM and 6900 MB of experts.
Averages of 3 runs before and 4 after, in turns, while the PC was also in use for other work.

| | Before | After | |
|---|---|---|---|
| Read a 60K prompt | 1178 tok/s | 2681 tok/s | 2.3x |
| First token of that prompt | 50.9 s | 22.4 s | |
| Write a story | 97 tok/s | 104 tok/s | +8% |
| Write code | 107 tok/s | 124 tok/s | +16% |
| Edit a file | 186 tok/s | 219 tok/s | +18% |
| Story, after 60K tokens | 90 tok/s | 96 tok/s | +6% |
| Code, after 60K tokens | 104 tok/s | 111 tok/s | +7% |
| Edit, after 60K tokens | 161 tok/s | 207 tok/s | +28% |
| Peak GPU memory, text | 11.00 GB | 10.97 GB | |
| Peak GPU memory, 2048x2048 image | 11.46 GB | 11.44 GB | |
| Working set after use | 13.2 GB | 5.1 GB | |
| KV cache in RAM (shared GPU memory) | 0 | 2.7 GB | |
| RAM available to other programs after use | 3.3 GB | 8.1 GB | |

Greedy replies to short prompts are the same text before and after, with the same settings.
After 60K tokens the text differs, as it does between two runs of the old version, because the experts on the card adapt.
Memory was read about once a second.
Tool calls (8 of 8), maths (6 of 6), pictures (3 of 3) and the facts in a 60K and a 150K prompt were right.
The six coding tasks sample at random: the old version failed 3 of 11 finished attempts, the new one 2 of 12.

Muse Glimmer 1.5 30B keeps its speed (45 tok/s, edits 131 to 145) and passes the same tests.

## 1. The KV cache in RAM, its space given to experts

Settings only: `--kv-host all` and `STRATA_EXPERT_MB=6900` instead of 4500.
The card then holds 5586 instead of 3635 of the 10496 experts, at the same peak.
The idea comes from [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (MIT); no code was taken.
Averages of 3 runs each, in turns, on a quiet PC, before the changes below:

| | KV on the card | KV in RAM | |
|---|---|---|---|
| Story / code / edit | 107 / 118 / 197 tok/s | 121 / 146 / 240 tok/s | +13 / +23 / +22% |
| The same after 60K tokens | 93 / 110 / 174 tok/s | 106 / 125 / 228 tok/s | +14 / +13 / +31% |
| Read a 60K prompt | 1227 tok/s | 1298 tok/s | +6% |
| First token of the next turn at 60K | 0.57 s | 0.41 s | |
| Experts found on the card | 78 to 86% | 93 to 94% | |

It costs 2.7 GB of RAM that Windows cannot take back.
Qwen4 reads only the blocks of the chat it selected, so the slower path to the RAM costs little.
A cache of KV blocks on the card was not built, because nothing is lost at 60K that it could win back.

## 2. Long prompts

Time per chunk of 2048 tokens, average over a 60K prompt, with the GPU waited for after each part (`STRATA_PF_PROF=1`):

| Part | Before | After |
|---|---|---|
| Attention | 820 ms | 76 ms |
| Selecting blocks | 75 ms | 39 ms |
| Expert matrices | 291 ms | 272 ms |
| DeltaNet layers | 187 ms | 162 ms |
| Copying experts, mostly hidden behind the GPU's work | 219 ms | 206 ms |

- **Attention.** Each query of Qwen4 selects 512 blocks of 4 positions.
  On Vulkan the kernel still walked every earlier position under a mask, so a chunk took longer the longer the prompt was.
  `attn_gather_cm` reads only the selected positions, as CUDA and HIP could already.
  60K reads at 2470 instead of 1300 tok/s with this change alone.
- **Selecting blocks.** The scores of 32 dot products are summed with 31 shuffles instead of 160. 60K reads 4% faster, 150K 11%.
- **Hyper-connections** quantize their input once instead of twice, and short prompts gather too: 2% together.
- **Expert matrices** already ran on the card's 8-bit matrix units.
  Their scales are now read once a lane on RDNA 4, with the same bits as a result: 6% less time in those kernels.

A 150K prompt reads at 2510 tok/s and starts to answer after 60 s.

## 3. RAM

Windows counts the pages of the model file that a program has touched as its memory.
Each expert that moves to the card is read from the file once, so after some use 12 of the 16.6 GB counted, also the experts that were on the card.
After each reply the server now takes the pages of those experts out of its working set, in the background.
They stay in the file cache, which Windows gives to other programs when they need it.
Writing costs less than 1% (3 undisturbed runs each: story 116.7 and 116.5, code 133.8 and 132.6, edit 234.9 and 233.9 tok/s).

This is for Windows and one chat at a time; `--parallel` slots do not do it.

## What did not help

| Idea | Result |
|---|---|
| HIP instead of Vulkan (before the changes) | reads 60K at 1429 instead of 1298 tok/s, 1.10x. Now it is slower than Vulkan. |
| `--chunk 4096` | reads 60K 9% faster, but needs 530 MB more, so 485 experts leave the card. Not used. |
| Copying more experts ahead (`STRATA_STAGE_EARLY=96`, `192`) | reads 3% and 15% slower |
| No copies beside the GPU's work (`STRATA_VK_NO_COPY_BESIDE=1`) | reads 6% slower, so copies overlap well already |
| f16 copies of the expert matrices, as for Muse Glimmer | not built: an expert has about 64 rows of a chunk, one or two workgroups, so there is no second use of the copy |
| Muse Glimmer's attention kernels | not usable as they are: they take heads of 128 dims, Qwen4 has 256. Their matrix layout is used by the new kernel. |
| Releasing the pages of an expert at once when it moves to the card | not used: it runs while the server writes. Between replies it frees the same memory. |
| Trimming the working set again after the file preload | no difference (3.3 and 3.4 GB) |

## Second round: a smaller file, drafts and long chats

Measured on 25 December 2026 on the same PC, with the settings of the `16gb` profile and no other program using the card.
The files had the same quantization and size as the public ones, but other weights.
Runs took turns, each on a new server with the same saved expert profile.
Each number is the average of 5 runs with 5 different prompts, unless a row says otherwise.

| Idea | Result |
|---|---|
| GSQ-RCO IQ3_XXS instead of IQ3_S | **Worth using**: writes 5 to 7% faster, 1.08 GB smaller file |
| Drafting two or three tokens sooner | Not used: stories get 4 to 10% slower |
| SilkMTP, a retrained draft head | Not used: at best 2% faster |
| Prompts of 200K and 250K with a `q8` KV cache, 3 each | Work: 58 of 60 facts found |
| 200K with a `q4` KV cache | Not used for now: 28 of 30 facts against 29 with `q8`, but reads 2.6 times slower |

### IQ3_XXS against IQ3_S

| | IQ3_S | IQ3_XXS | | IQ3_XXS, 6370 MB (3 runs) |
|---|---|---|---|---|
| Story | 115.5 tok/s | 123.1 tok/s | +6.6% | 120.1 tok/s |
| Code | 154.1 tok/s | 163.5 tok/s | +6.1% | 157.8 tok/s |
| Edit a file | 254.4 tok/s | 266.0 tok/s | +4.6% | 256.9 tok/s |
| Read a 60K prompt | 2792 tok/s | 2898 tok/s | +3.8% | 2845 tok/s |
| Story, code and edit after 60K | 102.6 / 134.8 / 238.5 tok/s | 105.6 / 140.3 / 243.6 tok/s | +2 to +4%, within the noise | 103.0 / 135.1 / 244.5 tok/s |
| Experts on the card, of 10496 | 5586 | 6037 | | 5576 |
| Peak GPU memory, text | 10.97 GB | 10.91 GB | | 10.39 GB |
| Peak GPU memory with small pictures | 11.20 GB | 11.15 GB | | |
| Peak working set | 11.9 GB | 9.7 GB | | 9.6 GB |
| Working set after use | 6.2 GB (5.0 to 7.9) | 5.3 GB (4.1 to 7.1) | | 5.1 GB (4.7 to 5.7) |

The percentages compare the same prompt in both files.
With `STRATA_EXPERT_MB=6370` IQ3_XXS holds as many experts as IQ3_S at 6900, needs 0.58 GB less on the card and is no slower.

Tools, an agent that fixes a bug, maths and code, 20 tasks a seed, sampled:

| Failed tasks | IQ3_S | IQ3_XXS |
|---|---|---|
| Seeds 1 and 2, as planned | 5 of 40 | 4 of 40 |
| Seeds 1 to 4 | 9 of 80 | 10 of 80 |

All failures are in the six coding tasks.
One of them, a JSON parser, failed 4 of 4 times with IQ3_XXS and 2 of 4 times with IQ3_S.
That is too few runs to tell a difference from chance.
All 6 pictures were read correctly with both files.

### Drafts

Accepted drafts today, copies included: story 56%, code 89%, edit 95% with IQ3_S, and 57%, 88% and 95% with IQ3_XXS.

`STRATA_MTP_ADAPT_THRESH=hi,mid` drafts more tokens after fewer accepted steps.
Change against `--mtp 2` with the normal rule, IQ3_XXS, original head:

| | Story | Code | Edit | Story and code together |
|---|---|---|---|---|
| `7,5`, `--mtp 2` | -6.4% | +2.3% | -0.3% | -2.2% |
| `9,7`, `--mtp 2` | -4.8% | +3.0% | +0.1% | -1.0% |
| `7,5`, `--mtp 3` | -9.9% | +4.9% | -7.6% | -2.8% |
| `9,7`, `--mtp 3` | -4.3% | +7.4% | -7.2% | +1.4% |

[SilkMTP](https://huggingface.co/SilenceKatharos/Qwen4-35B-A3B-SilkMTP-GGUF) (Apache-2.0) is a retrained draft head.
Its 30 tensors have the same shapes and types as those in the file, so a test copy of IQ3_XXS got them without a change to the engine.
Change against the original head, measured in turns with it:

| SilkMTP with | Story | Code | Edit | Story and code together |
|---|---|---|---|---|
| Normal rule, `--mtp 2` | -2.6% | -0.9% | -0.1% | -1.8% |
| `7,5`, `--mtp 2` | -3.9% | +4.9% | +0.1% | +0.4% |
| `9,7`, `--mtp 2` | 0.0% | +4.0% | 0.0% | +2.0% |
| `7,5`, `--mtp 3` | -8.4% | +9.1% | -7.6% | -0.1% |
| `9,7`, `--mtp 3` | -3.4% | +7.7% | -8.0% | +1.9% |

Its drafts are not accepted more often here: story 54% and code 87% with the normal rule.
It was trained for the original weights, so it may do better there.

**Greedy replies with drafts are not the same text as without.**
Of 16 short prompts, 2 replies were identical with the original head, 3 with SilkMTP, and 3 with IQ3_S and its own head.
Two runs with one setting gave the same text every time, and SilkMTP with drafts off gave the same text as the original file.
So the difference comes with drafting itself, not with the new head.
[COPY_DRAFTS.md](COPY_DRAFTS.md) describes it: checking several tokens at once gives slightly other numbers than single steps.

### Prompts of 200K and 250K

The prompts were source files and documents of this repository, with facts and near misses put between the lines.
Three prompts for each row, one after another on one server, IQ3_XXS.
Each prompt asked for 10 facts at different depths, then for 3 checksums, then for one answer that needs two facts far apart.

| | First token | Reading | Facts found | 3 checksums right | Two distant facts |
|---|---|---|---|---|---|
| 200K, `q8` | 83 to 88 s | 2274 to 2415 tok/s | 9, 10, 10 of 10 | 3 of 3 | 3 of 3 |
| 250K, `q8` | 111 to 115 s | 2177 to 2253 tok/s | 10, 10, 9 of 10 | 3 of 3 | 3 of 3 |
| 200K, `q4`, the same prompts | 225 to 227 s | 880 to 891 tok/s | 9, 10, 9 of 10 | 3 of 3 | 3 of 3 |

Both misses with `q8` gave another number of the same city.
The next question in such a chat started to answer after 0.4 to 0.5 s.
Peak GPU memory stayed at 10.90 GB.

With `q4` the KV cache takes 1.25 GB less RAM and the peak on the card is 0.25 GB lower.
It loses one fact more than `q8` in 30, which is too small a difference to judge.
It reads slowly because the fast attention kernel takes only `f16` and `q8`, so `q4` makes sense only after that kernel can read it.

## Not tested

- Other cards. The new attention kernel needs AMD's 16 x 16 x 16 matrices with the layout of RDNA 4 and an `f16` or `q8` cache; other cards keep the masked one.
- Prompts over 251K tokens.
- IQ3_XXS and SilkMTP with the original weights.
- `q4` with 250K, and long prompts with IQ3_S.
- The release of pages on a PC with less than 32 GB of RAM.
