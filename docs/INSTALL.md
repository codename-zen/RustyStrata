# Install, update and uninstall

This fork has no release files, so you build it from source.

## Build from source

You need:

- [Git](https://git-scm.com) and [Rust](https://rustup.rs) 1.95 or newer.
- On Windows, the Visual Studio C++ Build Tools.
  On Linux, a C compiler such as gcc.
- A graphics driver for one of the backends [below](#gpu-requirements).

```bash
git clone https://github.com/codename-zen/RustingStrata
cd RustingStrata
cargo build --release --locked
```

The program is `target/release/rustingstrata`, or `target\release\rustingstrata.exe` on Windows.
Run it from there, or copy it to a folder on your `PATH`.

The build is tuned for the processor it runs on (`target-cpu=native` in `.cargo/config.toml`), so build on the computer that will use it.
The [Docker image](HOSTING.md#docker) is also built from this source, for x86-64-v3 processors.

To update, get the new source and build again:

```bash
git pull
cargo build --release --locked
```

## What installs the original build

These all fetch the release files of the [original project](https://github.com/RustingStudio/RustingStrata), without the changes in this fork:

| Command or file | What it does |
|---|---|
| `rustingstrata update` | Asks the original project for its latest release. If that version is newer, it replaces your binary with it. |
| `install.ps1`, `install.sh` | Download the original project's latest release file for Windows or Linux x86_64. |
| `rustingstrata-bin` (AUR) | The original project's Arch Linux package. |

`rustingstrata update --check` only says whether a newer original release is out.
`update` keeps the binary it replaced beside the new one, as `rustingstrata.old`.
`serve` also prints a line at start when a newer original release is out.
Set `STRATA_NO_UPDATE_CHECK=1` to turn that line off.

## GPU requirements

`--gpu` picks CUDA when it loads, else Vulkan.
`--backend cuda`, `--backend vulkan` or `--backend hip` chooses one.

| Backend | Needs |
|---|---|
| CUDA | An NVIDIA driver with the CUDA NVRTC library. Pascal (sm_61), Volta (sm_70), Turing (sm_75) and Ampere or newer (sm_80+). |
| Vulkan | A Vulkan 1.3 driver with int8/16/64 and subgroup size 32 or a fixed 64. shaderFloat64 is used where present; without it (Intel Arc) the FP64-free kernel variants run, see [INTEL_ARC.md](INTEL_ARC.md). |
| HIP | A ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`). Experimental: see [HIP.md](HIP.md). |

- The first CUDA run compiles the kernels (about 15 s) and caches them.
  HIP compiles for the card's `gfx` target on first use.
- CUDA 13 dropped Pascal and Volta, so a P40 or a V100 needs the 12.x toolkit.
  Maxwell and older cards use Vulkan.
- A Vulkan driver without one of the features is refused at start, with the list of what it lacks.
- A user runs Inkling 2 Mini on an Intel Arc B580 with Vulkan.

Every GPU tried so far is in [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md).

### NVRTC

NVRTC is the NVIDIA library that compiles the CUDA kernels.
It is found by name: `libnvrtc.so`, or `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll` on Windows (on `PATH` or under `%CUDA_PATH%\bin`).
`STRATA_NVRTC` names another file.
Without NVRTC the run falls back to Vulkan.

## Uninstall

Delete the folder you cloned, any copy of the binary you made, and the data folders.
The models folder can be large: keep it if other tools use the files.

Linux:

```bash
rm -r ~/.cache/rusting_strata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rusting_strata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\rusting_strata"
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders: delete them where you pointed them.
Models that the chat page found in the Hugging Face or llama.cpp cache stay there.

### An install of the original build

On Linux, delete `~/.local/bin/rustingstrata`, or run `yay -R rustingstrata-bin` for the AUR package.

On Windows, this removes the program, its Start menu entry and its `PATH` entry:

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```
