<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img src="docs/media/logo-light.svg" alt="RustyStrata" width="380">
  </picture>
</p>

<h3 align="center">Run AI models that are too big for your graphics card.</h3>
<p align="center">A Rust engine for GGUF files, with a chat page and an API server.</p>

<p align="center">
  RustyStrata is a modified version of <a href="https://github.com/RustingStudio/RustingStrata">RustingStrata</a> by Vasyl Trefilov.<br>
  It is a separate project with its own maintainer, and the original author does not endorse it.
</p>

<p align="center">
  <a href="#what-is-different">What is different</a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#models">Models</a> ·
  <a href="#hardware">Hardware</a> ·
  <a href="#connect-your-tools">Tools</a> ·
  <a href="#speed">Speed</a> ·
  <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/RustingStudio/RustingStrata"><img src="https://img.shields.io/badge/based_on-RustingStrata_1.8.8-b7410e" alt="Based on RustingStrata 1.8.8"></a>
  <a href="#install"><img src="https://img.shields.io/badge/Rust-1.95%2B-59636e" alt="Rust 1.95 or newer"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-RustingStrata_1.0-59636e" alt="RustingStrata License 1.0"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/chat-page-dark.png">
    <img src="docs/media/chat-page-light.png" width="720" alt="The RustyStrata chat page: a request for a book swap invitation and the model's reply, with the speed below it">
  </picture>
  <br><sub>The chat page, running Qwen3.5-2B on a CPU.</sub>
</p>

## How it works

Many large models are made of small parts called experts, and each token needs only a few of them.
RustyStrata keeps the busiest experts on the graphics card.
The CPU runs the rest at the same time.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/how-it-works-dark.svg">
    <img src="docs/media/how-it-works-light.svg" width="560" alt="The graphics card runs the busiest experts while the CPU runs all the others from RAM. Together they make the next token.">
  </picture>
</p>

It runs on CUDA and Vulkan, and does not use ggml.

## What is different

Changes from the original RustingStrata:

**Images no longer wipe saved chats.**
With models that draft tokens ahead (`--mtp` or DFlash), an image in another request made the server read a long chat again from the start.
Now the chat is kept, and the next reply starts in seconds.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/image-fix-dark.svg">
    <img src="docs/media/image-fix-light.svg" width="560" alt="Bar chart of the wait before the next reply in an 85K-token chat after a separate image. Before the fix: 89 to 92 seconds. With the fix: 0.4 to 2.6 seconds.">
  </picture>
</p>

**[A monitor](docs/USAGE.md#monitor)** shows a running server in the terminal: speed, graphics card, memory and the latest requests.
One key unloads the model to free the memory for a game, another loads it again.

**[A ready-made setup](bundle/README.md)** runs Qwen4-35B-A3B on Windows, with profiles for 8 GB and 16 GB cards.

**Its own name, folders and updater.** RustyStrata never installs a build of the original project.
If you come from RustingStrata, [copy your folders first](docs/INSTALL.md#move-from-rustingstrata).

<details>
<summary><b>All changes, with their commits</b></summary>

RustyStrata starts from the original project's code of 22 December 2026 (4 commits after 1.8.8).
Its own version numbers start at 1.0.0.

| Commit | Change |
|---|---|
| [`1c5bbd22`](https://github.com/codename-zen/RustyStrata/commit/1c5bbd22) | The server parks a chat's state before it switches to an image prompt, and takes it back afterwards. An image added to a chat continues that chat. More in [Prompt caching](docs/USAGE.md#prompt-caching). |
| [`f65d8f56`](https://github.com/codename-zen/RustyStrata/commit/f65d8f56) | Adds a test on Qwen4 that compares replies before and after an image. |
| [`f25cc879`](https://github.com/codename-zen/RustyStrata/commit/f25cc879) | Makes the server's progress tests reliable when tests run in parallel. |
| [`0652ee68`](https://github.com/codename-zen/RustyStrata/commit/0652ee68) | Commands start without `--device` in debug builds. |
| [`2aefe4d5`](https://github.com/codename-zen/RustyStrata/commit/2aefe4d5) | Adds `monitor`. |
| [`02279b5f`](https://github.com/codename-zen/RustyStrata/commit/02279b5f) | Adds the `bundle` folder with profiles for 8 GB and 16 GB cards. |
| [`bd63e3fe`](https://github.com/codename-zen/RustyStrata/commit/bd63e3fe) | Adds a profile for 8 GB cards in PCs with 16 GB of RAM. |
| [`6ad07c01`](https://github.com/codename-zen/RustyStrata/commit/6ad07c01) | New name, folders and version. |
| [`b92a3f42`](https://github.com/codename-zen/RustyStrata/commit/b92a3f42) | `update` and the install scripts only use releases of this project. |

</details>

## Install

You need [Git](https://git-scm.com) and [Rust](https://rustup.rs) 1.95 or newer.
On Windows, install the Visual Studio C++ Build Tools first.

```bash
git clone https://github.com/codename-zen/RustyStrata
cd RustyStrata
cargo build --release --locked
```

To update, run `git pull` and build again.
There are no release files yet, so `rustystrata update` and the install scripts only say so.
[Full install guide](docs/INSTALL.md) · [Docker](docs/HOSTING.md#docker) · [Uninstall](docs/INSTALL.md#uninstall)

## Quick start

Start it with no arguments:

```bash
./target/release/rustystrata        # Linux
.\target\release\rustystrata.exe    # Windows
```

The chat page opens at `http://127.0.0.1:8080`.
Download a model from Hugging Face there, or pick one you already have.

<details>
<summary><b>Common commands</b></summary>

These assume `rustystrata` is on your `PATH`.

```bash
M=path/to/model.gguf

rustystrata interface                        # asks a few questions, then runs the command they make
rustystrata serve --gpu --open               # the chat page; it downloads models
rustystrata calibrate --model $M --dry-run   # preview what calibrate will measure
rustystrata calibrate --model $M             # once per model and machine: finds the fastest settings
rustystrata chat --model $M --gpu            # --think false turns thinking off, --temp 0.7 samples
rustystrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustystrata serve --model $M --gpu --addr 127.0.0.1:8080
rustystrata serve --model $M --gpu --pretty --graph --status-interval 250ms   # live metrics and speed graphs
rustystrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Without `--gpu` most models run on the CPU reference, which is slow and meant for checking.
On a machine without a usable graphics card, use `--fast-cpu`.
DeepSeek, GLM, Hy4 and Inkling 2 open the graphics card by themselves.
[Kaze-T1](docs/MODELS.md#kaze-t1-10m-a7m) runs on the CPU without extra flags.

Every command and flag is in [USAGE.md](docs/USAGE.md).

</details>

### Ready-made setup for Windows

The [bundle](bundle/README.md) sets up Qwen4-35B-A3B or Muse Glimmer 1.5 30B, starts it with the monitor, and checks that it works.
It has profiles for 8 GB and 16 GB cards.

```powershell
bundle\setup.ps1
bundle\start.ps1 -Profile 8gb
```

## Models

| Family | Models |
|---|---|
| **Qwen** | Qwen3, Qwen3-Next, Qwen3.5, Qwen3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B |
| **DeepSeek, GLM, Hy** | DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-flash |
| **Gemma, Muse** | Gemma 4, Muse Glimmer 1.5 |
| **More** | Inkling 2 Mini, Kolibri 1.1, GigaChat 4, NemoChonk Nano, MiniCPM5, Recursive Flint, Kaze-T1, Ternary Bonsai 2 |

Some models work on one backend only, or without sampling.
[Check your model and file type](docs/MODELS.md) · [Models that take images](docs/VISION.md#models-that-take-images)

## Hardware

| Your hardware | Runs with | Status |
|---|---|---|
| **NVIDIA Ampere or newer**, such as RTX 3060, A100, L40S, H100 | CUDA or Vulkan | Full test suite passes on these cards |
| **Older NVIDIA**: Turing, Tesla V100, Tesla P40 | CUDA | Runs. V100 and P40 need the CUDA 12.x toolkit |
| **AMD**, such as RX 9070 XT | Vulkan | Runs, with [known issues](docs/AMD.md#known-issues) |
| **AMD with ROCm** | [HIP](docs/HIP.md) | Experimental |
| **Intel Arc** | [Vulkan](docs/INTEL_ARC.md) | Experimental |
| **No usable graphics card** | [CPU](docs/USAGE.md#model-and-device) | Slower |

[Every card tried so far](docs/SUPPORTED_GPUS.md) · [Driver requirements](docs/INSTALL.md#gpu-requirements)

## Connect your tools

The server speaks the OpenAI and Anthropic APIs.

- **Open WebUI, Jan, SillyTavern, OpenCode, code editors:** `http://127.0.0.1:8080/v1`
- **Claude Code:** `http://127.0.0.1:8080`

<details>
<summary><b>Start Claude Code with a local model</b></summary>

Start the server with a key, then use the same key here:

```bash
rustystrata serve --model model.gguf --gpu --api-key secret

ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=secret ANTHROPIC_MODEL=local \
  ANTHROPIC_SMALL_FAST_MODEL=local claude
```

DeepSeek, GLM, Hy4, Inkling 2, Kolibri and Gemma 4 answer on the OpenAI address only.

</details>

[Server API](docs/USAGE.md#server-api) · [Run a server for other people](docs/HOSTING.md)

## Speed

Add `--pretty --graph` to `serve` to watch the speed live:

<p align="center">
  <img src="docs/media/terminal.png" width="600" alt="The terminal status panel with live graphs and numbers for reading the prompt (prefill) and writing the reply (decode)">
  <br><sub>Qwen3.5-2B on a CPU.</sub>
</p>

Or watch a server that already runs, with the graphics card, memory and the latest requests:

```sh
rustystrata monitor --api-key-file key.txt   # without the flag if the server has no key
```

<p align="center">
  <img src="docs/media/monitor.png" width="760" alt="The monitor in a terminal while a reply is written: writing and reading speed with graphs, GPU load, memory, temperature and power, CPU load, RAM, context, expert hits, and a table of recent requests">
  <br><sub>A test server with made-up requests and speeds. <a href="docs/USAGE.md#monitor">What it shows</a></sub>
</p>

The original RustingStrata against llama.cpp, with a model that does not fit in 12 GB of graphics memory:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/vs-llama-cpp-dark.svg">
    <img src="docs/media/vs-llama-cpp-light.svg" width="560" alt="Bar chart of tokens per second for RustingStrata and llama.cpp on an RTX 3060. RustingStrata writes replies faster with both files. It reads a prompt faster with the 25.2 GiB file and about as fast with the 11.7 GiB file.">
  </picture>
</p>

<details>
<summary><b>The numbers and how they were measured</b></summary>

These are the original project's measurements.
They were not repeated with RustyStrata.

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same file.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

Decode is writing the reply, and prefill is reading the prompt.

</details>

[All benchmarks](docs/BENCHMARKS.md) · [Many users at once](docs/BENCHMARKS.md#many-users-at-once)

## Docs

| Guide | What is in it |
|---|---|
| [Install](docs/INSTALL.md) | Build, GPU requirements, update, uninstall |
| [Usage](docs/USAGE.md) | Every command and flag, the chat page, the server API |
| [Models](docs/MODELS.md) | Supported files, and notes for each model |
| [Images](docs/VISION.md) | Image and video input |
| [Calibration](docs/CALIBRATION.md) | Find the fastest settings for your computer |
| [Hosting](docs/HOSTING.md) | Keys, limits, Docker, reverse proxy |
| [Two machines](docs/RPC.md) | Run some layers on another computer's graphics card |
| [LoRA](docs/LORA.md) | LoRA adapters |

[All docs](docs/README.md) · [Thanks](THANKS.md) · [Report a problem](https://github.com/codename-zen/RustyStrata/issues)

## Development

<details>
<summary><b>Build, test and find your way in the code</b></summary>

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra=--gpu --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

| Part | Where |
|---|---|
| Command line | `src/main.rs` |
| HTTP server | `src/serve.rs` |
| CPU reference forward | `src/model.rs` |
| GPU forward | `src/gpu_model.rs` |
| GPU backends | `src/cuda/`, `src/vulkan/`, `src/hip/` |

</details>

## License

[RustingStrata License 1.0](LICENSE.md), copyright (c) 2026 Vasyl Trefilov, the author of the original [RustingStrata](https://github.com/RustingStudio/RustingStrata).
RustyStrata is a modified version and stays under the same license.
You may use, change and share it, also for commercial services, as long as you keep the license and the credit.
You may not sell RustingStrata or RustyStrata itself.
