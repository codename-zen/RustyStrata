# Bundle: the model and its monitor

Scripts for Windows that set up, start, watch, check and stop Qwen4-35B-A3B (GSQ-RCO IQ3_S).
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

`setup.ps1` shows the sizes and asks before it downloads anything.
A stopped download continues where it was, and each file is checked with SHA-256.
Files you already have are used if their names match.

| File | Size | Source |
|---|---|---|
| Model, IQ3_S | 16.6 GB | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Image input (`mmproj`) | 0.9 GB | the same repo |
| Word table (`--ple`) | 11.5 GB | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ4_XS`, second file |

The word table stays on the SSD and needs no GPU memory.
The first repo also has one, but its smallest is 21.8 GB.

## Profiles

| Command | Free GPU memory needed | Context |
|---|---|---|
| `start.ps1 -Profile 8gb` | 5 GB | 64K |
| `start.ps1 -Profile 8gb -GpuFreeGB 6` | 6 GB | 64K, faster |
| `start.ps1 -Profile 16gb` | 12 GB | 256K |

`start.ps1` stops with a message when less memory is free. `-Force` starts anyway.
`-GpuFreeGB` gives the difference to the experts on the card, so it works with any profile.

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
- GPU memory is what Windows counts for the server process, read every 20 to 40 ms. 1 GB is 1024 MB.
- The RAM includes pages of the model file, which Windows can take back when another program needs them.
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

### Not tested

- **NVIDIA cards and CUDA.** `--gpu` takes CUDA when it loads, else Vulkan. CUDA needs memory of its own that is not in
  these numbers, so run `check.ps1` on your card. If it does not fit, lower `STRATA_EXPERT_MB` in `profiles\8gb.env`.
- **The KV cache in RAM over a slower link.** An RTX 4060 has PCIe 4.0 x8. Long chats use the link the most.
- **16 GB of RAM.** The server used about 15 GB, so it would not fit next to Windows. Windows would read parts of the
  model from the SSD again and again, which is much slower. Use 32 GB.
- **Smaller files.** The model's repo also has IQ3_XXS (15.5 GB) and IQ2_S (13.4 GB). More of their experts would fit in
  the same memory. The scripts only look for IQ3_S.

The monitor shows `n/a` for the temperature and power of NVIDIA cards.

## Update

Windows cannot replace a program that is running, so `cargo build` fails while the server or the monitor is open.
Run `stop.ps1`, press `q` in the monitor, then:

```powershell
git pull
cargo build --release --locked
```

`bundle\test.ps1` checks the scripts and profiles without loading a model.
