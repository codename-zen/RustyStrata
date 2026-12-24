# Bundle: the model and its monitor

Scripts for Windows that set up, start, watch, check and stop Qwen4-35B-A3B or Muse Glimmer 1.5 30B.
They work with PowerShell 5.1, which is part of Windows.

## Use it

Run this once in each PowerShell window, so Windows allows the scripts:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

Then, from the repo folder:

```powershell
bundle\setup.ps1                  # once: builds the program, finds or downloads the model
bundle\start.ps1 -Profile 8gb     # starts the server and opens the monitor
bundle\check.ps1                  # tests a reply, a tool call, an image, speed and memory
bundle\monitor.ps1                # opens the monitor again
bundle\stop.ps1
```

Press `u` in the monitor to unload the model, for example before a game, and `l` to load it again.
The server stays on, and the next request also loads the model.
`start.ps1 -NoMonitor` starts the server without the monitor, for scripts.

On a PC with 16 GB of RAM, use `-Profile 8gb-ram16` with both `setup.ps1` and `start.ps1`.
Muse Glimmer needs a card with 16 GB: use `-Profile glimmer-16gb` with both.

`setup.ps1` shows the sizes and asks before it downloads anything.
A stopped download continues where it was, and each file is checked with SHA-256.
Files you already have are used if their names match.

| File | Size | Source |
|---|---|---|
| Model for `8gb` and `16gb`, GSQ-RCO IQ3_S | 16.6 GB | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Model for `8gb-ram16`, UD-IQ2_XXS | 11.9 GB | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Image input (`mmproj`) | 0.9 GB | the first repo |
| Muse Glimmer for `glimmer-16gb`, GSQ-RCO IQ3_XXS | 12.6 GB | [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) |
| Its image input (`mmproj`) | 2.1 GB | the same repo |
| Word table (`--ple`) | 11.5 GB | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ4_XS`, second file |

`setup.ps1` gets only the model of the profile you name, so `8gb-ram16` downloads 24.3 GB, `glimmer-16gb` 14.7 GB and the others 29.0 GB.
The word table stays on the SSD and needs no GPU memory.
The first repo also has one, but its smallest is 21.8 GB.

## Profiles

| Command | RAM of the PC | Free GPU memory needed | Context |
|---|---|---|---|
| `start.ps1 -Profile 8gb-ram16` | 16 GB | 5 GB | 64K |
| `start.ps1 -Profile 8gb-ram16 -GpuFreeGB 6` | 16 GB | 6 GB | 64K, faster |
| `start.ps1 -Profile 8gb` | 32 GB | 5 GB | 64K |
| `start.ps1 -Profile 8gb -GpuFreeGB 6` | 32 GB | 6 GB | 64K, faster |
| `start.ps1 -Profile 16gb` | 32 GB | 12 GB | 256K |
| `start.ps1 -Profile glimmer-16gb` | 32 GB, less was not tested | 12 GB | 128K, Muse Glimmer |

`start.ps1` stops with a message when less GPU memory is free. `-Force` starts anyway.
It only warns when too little RAM is free: the server still works then, but slower.
`-GpuFreeGB` gives the difference to the experts on the card, so it works with every Qwen4 profile. `glimmer-16gb` has its whole model on the card.

Each profile is two files in `profiles/`: a [preset](../docs/USAGE.md#presets) with the flags, and a `.env` file for
the settings that have no flag.

## Connect an agent

`start.ps1` prints the addresses and the place of the key file:

- OpenAI: `http://127.0.0.1:8080/v1`
- Anthropic: `http://127.0.0.1:8080`
- Key: `bundle\local\api-key.txt`, made on the first start. Only your Windows user can read it.

The server only listens on this computer.
The key, the log and the settings are in `bundle\local`, which git ignores.
Use `-Port 8081` if port 8080 is taken.

## Measured

Measured on 23 December 2026 with an RX 9070 XT 16 GB, Ryzen 7 9700X, 32 GB RAM, Windows 11, Vulkan.

> [!IMPORTANT]
> This shows that the `8gb` profile fits in the memory and works.
> It does not show the speed of an 8 GB card.
> The test card has more bandwidth and a faster link to the RAM than an RTX 4060, so expect lower speeds there.

| | 8gb | 8gb, `-GpuFreeGB 6` | 16gb |
|---|---|---|---|
| Writing, 3 runs (tokens/s) | 63, 87, 89 | 86, 114, 117 | 108, 143, 154 |
| First token, short prompt, 3 runs | 0.73, 0.40, 0.37 s | 0.52, 0.37, 0.33 s | 0.43, 0.33, 0.28 s |
| First token, new 60K prompt | 58.6 s | 56.8 s | 55.4 s |
| First token, next turn of that chat | 0.29 s | 0.26 s | 0.21 s |
| Same chat after an image in another chat | 1.18 s | 1.15 s | 0.96 s |
| Writing at 60K (tokens/s) | 77 | 96 | 110 |
| **Peak GPU memory**, text up to 60K | 4384 MB | 5420 MB | 10909 MB |
| **Peak GPU memory**, 1920x1080 image | 4712 MB | 5748 MB | 11237 MB |
| **Peak GPU memory**, largest image (2048x2048) | **4888 MB** | **5924 MB** | **11414 MB** |
| Peak RAM of the server | 14.7 GB | 14.6 GB | 14.1 GB |

- The long prompts, images and tool calls ran once per profile. The short text ran three times, and the first run is
  slower because the server is still learning which experts to keep on the card.
- All three found a fact near the start of the 60K prompt and made streamed OpenAI and Anthropic tool calls.
- The `16gb` profile has since got [`copy_drafts`](../docs/COPY_DRAFTS.md), which writes edits and quotes about 20% to 40%
  faster and needs about 220 MB more: 11623 MB with the largest image. The table was measured without it.
- Since 24 December the `16gb` profile keeps the KV cache in RAM and holds more experts on the card, at the same peak.
  A new 60K prompt starts to answer after about 22 s instead of 51 s, and writing is 6% to 28% faster.
  See [Qwen4: speed and memory](../docs/QWEN4_SPEED_AND_MEMORY.md).
- GPU memory is what Windows counts for the server process, read every 20 to 40 ms. 1 GB is 1024 MB.
- The RAM includes pages of the model file, which Windows can take back when another program needs them.
  It does not include the KV cache in RAM (0.8 GB with the `8gb` profile), which Windows lists as shared GPU memory.
  After `check.ps1` on top of these tests, the `8gb` profile was at 15.6 GB.
- The model file in the test had the same quantization and size as the public one, but other weights.

### Why these 8 GB settings

One run each, at 64K context with 900 MB of experts unless noted:

| Change | Peak GPU memory | Effect |
|---|---|---|
| Start: `chunk 2048`, `mtp 2` | 5301 MB | writes 83 tokens/s |
| `kv_host = "all"` | 4685 MB | same speed |
| `chunk = 1024` | 5008 MB | same writing speed, reads long prompts 27% slower |
| `mtp = 0` | 5094 MB | writes 28% slower |
| Images on the CPU | about 500 MB less during an image | a 1280x720 image takes 12 s; a 2048x2048 one did not finish in a minute |

So the profile keeps the KV cache in RAM and keeps the drafts, the chunk size and images on the card.
The saved memory goes to experts, which raise the writing speed.
128K also ran with `ctx = 131072` in the preset, with about 225 MB more GPU memory and 0.7 GB more RAM.

### On 16 GB of RAM

`8gb-ram16` uses a smaller file of the same model, and `cache_ram = 1024` instead of 3072.
The test PC has 32 GB, so 16 GB was simulated: a hard Windows limit kept the server at 10 GB.
That is 9.2 GB of its own memory and model file pages, plus 0.8 GB that Windows lists as shared GPU memory (mostly the KV cache).

| At a limit of 10 GB | UD-IQ2_XXS (`8gb-ram16`) | the same, `-GpuFreeGB 6` | GSQ-RCO IQ2_S | GSQ-RCO IQ3_S (`8gb`) |
|---|---|---|---|---|
| File size | 11.9 GB | 11.9 GB | 13.4 GB | 16.6 GB |
| Experts on the card | 1250 MB | 2274 MB | 1100 MB | 1100 MB |
| Writing, 3 runs (tokens/s) | 86, 78, 93 | 119, 100, 120 | 81, 66, 85 | 54, 54, 62 |
| First token, new 60K prompt | 53.3 s | 51.0 s | 52.6 s | 66.2 s |
| First token, next turn of that chat | 0.29 s | 0.23 s | 0.31 s | 0.46 s |
| Same chat after an image in another chat | 0.99 s | 0.93 s | 1.31 s | 2.67 s |
| Page faults during the 60K prompt | 3.8 GB | 3.7 GB | 5.8 GB | 19.5 GB |
| **Peak GPU memory** | **4846 MB** | **5872 MB** | 4537 MB | 4708 MB |
| Peak RAM without the limit | 12.4 GB | not measured | 13.2 GB | 15.9 GB |
| Tool tasks, 2 seeds of 24 | 48 of 48 | same file | 48 of 48 | 48 of 48 |
| Agent tasks with 31K tokens in the chat, 2 seeds of 8 | 16 of 16 | same file | 16 of 16 | 16 of 16 |
| Maths and code questions, 2 seeds of 20 | 39 of 40 | same file | 39 of 40 | 40 of 40 |
| Number read from a picture, 2 seeds of 3 | 6 of 6 | same file | 6 of 6 | 6 of 6 |

- The IQ3_S file in this test had the same quantization and size as the public one, but other weights.
- IQ2_S and IQ3_S ran with the settings of the `8gb` profile, but with `cache_ram = 1024`. All rows but the writing speed are one run.
- The quality sets ran without the RAM limit, with a fixed seed and the sampling of the profile. The sets with 31K tokens and
  the 8 hardest questions ran with more experts on the card, to save time.
- All files found both facts hidden in the 60K prompt, and made no invalid tool call. The two missed questions had the right
  answer in the wrong format. These sets are too easy to show a small loss of quality, so expect that the smaller file is
  somewhat worse on hard work.
- The GPU peak includes a 2048x2048 image for UD-IQ2_XXS, but only a 1920x1080 image for the other two files.
- Page faults count pages that the server touched and did not have. About 4 GB is normal for the prompt.
  The rest are pages that Windows dropped and needed again.
- **The speeds under the limit are too good.** Dropped pages stayed in the spare RAM of the test PC, so most came back without
  the SSD. On a real 16 GB PC they can come from the SSD. At 1 GB/s that adds about 15 s to the 60K prompt with IQ3_S,
  and almost nothing with UD-IQ2_XXS.
- With less RAM, UD-IQ2_XXS dropped more: at 9 GB the 60K prompt needed about 2.5 GB again, and at 8 GB about 3 GB.
  Each 400 tokens of text needed up to about 0.7 GB again at 9 GB, and up to 2 GB at 8 GB.

What the 10 GB holds with UD-IQ2_XXS after a 60K chat:

| Part | Size | Can Windows drop it? |
|---|---|---|
| Model file pages | 8.3 GB | yes, but the experts that are not on the card are read again when needed |
| Word table pages | about 0.1 GB | yes |
| The server's own memory, with parked chats | 0.5 to 1.3 GB | only to the page file |
| Shared GPU memory, mostly the KV cache | 0.8 GB | no |

Why these settings:

- `cache_ram = 1024` keeps one 60K chat (0.75 GB) while another request runs. With 512 that chat did not fit, and each
  image or side request made it read all 60K tokens again: 52 s instead of 1 s.
  With 1024 it was lost after about four short side requests in a row.
- `kv_host = "all"` still pays off. With the KV cache on the card and 630 MB of experts, the GPU peak was the same (4833 MB).
  The KV cache then needs 0.7 GB less RAM, but 0.6 GB more experts must stay in RAM, and writing was about 5% slower.

### Muse Glimmer (`glimmer-16gb`)

Measured on 24 December 2026 on the same PC.

| | `glimmer-16gb` |
|---|---|
| Writing a story or code (tokens/s) | 43 to 47 |
| Writing an edited file (tokens/s) | 130 to 143 |
| First token, short prompt | 0.25 s |
| First token, new 38K prompt | 33 s |
| First token, new 115K prompt | 114 s |
| First token, next turn of the 115K chat | 0.80 s |
| Writing at 115K (tokens/s) | 42 |
| Peak GPU memory, text | 10.6 GB |
| **Peak GPU memory**, largest image | **11528 MB** |
| RAM of the server | 0.1 to 0.4 GB, for a few seconds 12 GB of file pages while it loads |

- The rows up to the 38K prompt ran with 48K tokens of context.
- `start.ps1` asks for 12 GB of free GPU memory. `-Force` starts with less, but images may then be encoded on the CPU, which takes
  about 30 s each.
- Compared with llama.cpp and in more detail: [MODELS.md](../docs/MODELS.md#muse-glimmer-15-30b).

### Not tested

- **NVIDIA cards and CUDA.** `--gpu` takes CUDA when it loads, else Vulkan. CUDA needs memory of its own that is not in
  these numbers, so run `check.ps1` on your card. If it does not fit, lower `STRATA_EXPERT_MB` in the `.env` file of your profile.
- **The KV cache in RAM over a slower link.** An RTX 4060 has PCIe 4.0 x8. Long chats use the link the most.
- **A PC with 16 GB of RAM.** The limit above is only a simulation. Windows, the graphics driver and other programs share the
  same RAM there, and a slower SSD makes every dropped page cost more. Close what you do not need, such as a browser.
- **Even smaller files.** UD-IQ1_M (10.8 GB) and UD-IQ1_S (9.8 GB) use quantizations that the program supports.
  They were not tried, because UD-IQ2_XXS already fits.

The monitor shows `n/a` for the temperature and power of NVIDIA cards.

## Update

Windows cannot replace a program that is running, so `cargo build` fails while the server or the monitor is open.
Run `stop.ps1`, press `q` in the monitor, then:

```powershell
git pull
cargo build --release --locked
```

`bundle\test.ps1` checks the scripts and profiles without loading a model.
