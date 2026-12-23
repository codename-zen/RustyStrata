# Install, update and uninstall

RustyStrata has no release files yet, so you build it from source.

## Build from source

You need:

- [Git](https://git-scm.com) and [Rust](https://rustup.rs) 1.95 or newer.
- On Windows, the Visual Studio C++ Build Tools.
  On Linux, a C compiler such as gcc.
- A graphics driver for one of the backends [below](#gpu-requirements).

```bash
git clone https://github.com/codename-zen/RustyStrata
cd RustyStrata
cargo build --release --locked
```

The program is `target/release/rustystrata`, or `target\release\rustystrata.exe` on Windows.
Run it from there, or copy it to a folder on your `PATH`.

The build is tuned for the processor it runs on (`target-cpu=native` in `.cargo/config.toml`), so build on the computer that will use it.
The [Docker image](HOSTING.md#docker) is also built from this source, for x86-64-v3 processors.

## Update

Get the new source and build again:

```bash
git pull
cargo build --release --locked
```

RustyStrata has no release files yet.
Until the first release, `rustystrata update`, `install.ps1` and `install.sh` say so and change nothing.
After that, they install the newest release of this project, and never a build of the original project.
`update` keeps the binary it replaced beside the new one, as `rustystrata.old`.
Set `STRATA_NO_UPDATE_CHECK=1` to turn off the line that `serve` prints when a newer release is out.

## Move from RustingStrata

RustyStrata uses its own folders and does not move the old ones.
To keep your models, calibration and usage totals, stop the server and copy these folders before the first start:

| System | Copy | To |
|---|---|---|
| Windows | `%LOCALAPPDATA%\rusting_strata` | `%LOCALAPPDATA%\rustystrata` |
| Linux | `~/.cache/rusting_strata` | `~/.cache/rustystrata` |
| Linux | `~/.local/share/rusting_strata` | `~/.local/share/rustystrata` |

With `XDG_CACHE_HOME` or `XDG_DATA_HOME` set, the folders are there instead.
The `STRATA_*` variables, presets, calibration files and prompt cache files work as before.
Scripts that start `rustingstrata` need the new name, `rustystrata`.
To remove the original program, follow [its own guide](https://github.com/RustingStudio/RustingStrata#uninstall).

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
rm -r ~/.cache/rustystrata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rustystrata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\rustystrata"
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders: delete them where you pointed them.
Models that the chat page found in the Hugging Face or llama.cpp cache stay there.

If you used `install.ps1`, this also removes the program, its Start menu entry and its `PATH` entry:

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustyStrata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustyStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustyStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

If you used `install.sh`, delete `~/.local/bin/rustystrata`.
