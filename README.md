# 🛡️ llama_guard

**A thermal & load guard for [llama.cpp](https://github.com/ggml-org/llama.cpp) on Windows.**
Run big local LLMs on a laptop for coding, without cooking it.

llama_guard sits between your tools (VS Code, browser chat) and `llama-server`. It forwards every request, watches CPU/GPU usage and temperature in real time, and throttles the hardware step by step when things get hot — **without ever stopping or cutting a reply**.

```
VS Code / browser  ──►  llama_guard (:8081)  ──►  llama-server (:8080)
                              │
                 monitors CPU/GPU usage + temperature
                 and throttles when things get hot
```

## ✨ Features

- **OpenAI-compatible API** at `http://127.0.0.1:8081/v1`, so it works with Continue, Cline, Roo Code and any OpenAI client
- **Browser chatbot**: llama.cpp's built-in web UI at `http://127.0.0.1:8081`
- **Live monitoring** of CPU usage, CPU temperature, GPU usage and GPU temperature
- **4 throttle levels** (COOL → WARM → HOT → CRITICAL) with hysteresis, so it doesn't flap between levels
- **Never cuts a reply**: long generations always finish, just slower when hot
- **Restores normal settings** when you close it
- Starts `llama-server` for you and waits until the model is loaded

## 🌡️ What each level does

| Level | Default trigger | CPU | GPU | Requests |
|---|---|---|---|---|
| **COOL** | normal | 100% | no limit | normal |
| **WARM** | CPU ≥ 88°C, GPU ≥ 78°C, or sustained high usage | turbo off (99%), low priority | clock ≤ 2100 MHz | normal |
| **HOT** | CPU ≥ 95°C or GPU ≥ 83°C | max 75% | clock ≤ 1500 MHz | 2 s pause before each new request |
| **CRITICAL** | CPU ≥ 100°C or GPU ≥ 87°C | max 50% | clock ≤ 900 MHz | new requests wait up to 30 s to cool, then run anyway |

- **CPU** is limited through the Windows power plan ("maximum processor state"). 99% disables turbo boost, which usually lowers temperature a lot.
- **GPU** is limited by locking the NVIDIA clock (works on laptop GPUs, where power limits are usually blocked). Lower clocks also mean lower voltage.
- The guard steps up immediately, but steps down only after temperatures stay **3°C below** the limit for about 10 seconds.
- Temperatures are averaged over 3 readings to ignore one-second spikes.

## 📋 Requirements

- Windows 10/11
- Python 3.10+
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server.exe`), a recent build
- NVIDIA GPU for GPU monitoring and control (optional; without one, only the CPU is managed)
- [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) for CPU temperature (Windows doesn't expose it to Python)

## 🚀 Setup

**1. Get the files**
```bash
git clone https://github.com/<your-username>/llama_guard.git
cd llama_guard
```

**2. Set up LibreHardwareMonitor**
Run it as administrator, then enable *Options → Remote Web Server → Run* (port **8085**).

**3. Edit `CONFIG`** at the top of `llama_guard.py`:
```python
"llama_server": r"C:\path\to\llama-server.exe",
"model": r"D:\models\your-model-00001-of-00002.gguf",
```
For a split GGUF, use the first file (`-00001-of-0000N.gguf`). If `llama-server` is on your PATH (for example, installed with `winget install ggml.llamacpp`), it's found automatically.

**4. Run it as administrator**
Right-click `start.bat` → **Run as administrator**. Admin rights are needed to change GPU clocks.

`start.bat` installs the dependencies (`fastapi uvicorn httpx psutil nvidia-ml-py`) and starts the guard. You'll see a live status line:

```
Guard ready  chat: http://127.0.0.1:8081   API: http://127.0.0.1:8081/v1   status: /guard/status
[COOL    ] CPU  31%  63C | GPU  69%  56C
>> COOL -> WARM (CPU temp 88C): CPU max 99%, prio low, GPU clock <= 2100MHz, no token cap
```

## 💻 Use it in VS Code

**Continue**: add this to `~/.continue/config.yaml`:
```yaml
models:
  - name: Local LLM
    provider: openai
    model: local
    apiBase: http://127.0.0.1:8081/v1
    apiKey: none
```

**Cline / Roo Code**: choose the *OpenAI Compatible* provider with base URL `http://127.0.0.1:8081/v1`.

> ⚠️ Always use port **8081**. Port 8080 goes straight to llama-server and bypasses the guard.

## ⚙️ Configuration

All settings live in the `CONFIG` dict at the top of `llama_guard.py`. Lists have one value per level: `[COOL, WARM, HOT, CRITICAL]`.

| Key | Default | Meaning |
|---|---|---|
| `limits.cpu_temp` | `[88, 95, 100]` | °C that triggers WARM / HOT / CRITICAL |
| `limits.gpu_temp` | `[78, 83, 87]` | °C that triggers WARM / HOT / CRITICAL |
| `limits.cpu_usage` / `gpu_usage` | `90` / `97` | 30 s average usage (%) that triggers WARM |
| `cpu_max_state` | `[100, 99, 75, 50]` | Windows max processor state (%) |
| `gpu_clock_mhz` | `[0, 2100, 1500, 900]` | GPU clock cap; `0` = no cap |
| `gpu_power_pct` | `[100, 85, 70, 55]` | GPU power limit (desktop GPUs) |
| `max_tokens` | `[0, 0, 0, 0]` | Reply length cap; `0` = never cut |
| `delay_s` | `[0, 0, 2, 5]` | Pause before each new request |
| `cooldown_wait_s` | `30` | Max wait for new requests at CRITICAL |
| `stop_at_critical` | `False` | `True` = cut running replies at CRITICAL |

**Tip:** if your model runs fully on the GPU, set the first `cpu_max_state` value to `99`. Turbo off costs almost no generation speed but removes most CPU temperature spikes. (Windows keeps this setting after the guard closes; set it back to `100` and restart the guard once to undo.)

## 🧪 Test the throttling

Temporarily set low limits, restart, and ask for a long answer:
```python
"limits": {"cpu_temp": [55, 62, 70], "gpu_temp": [50, 55, 60], ...
```
You should see the `>>` level changes within a minute. Check that the GPU limit is active with `nvidia-smi -q -d CLOCK`. Restore the normal limits afterwards.

## 📊 Example results

MSI Vector 16 HX (Core Ultra 9 275HX, RTX 5080 Laptop 16 GB, 16 GB RAM), Qwen4-35B-A3B UD-IQ2_XXS fully in VRAM, engram on SSD, MTP enabled:

- **Generation:** 65–100 tokens/s
- **Prompt processing:** 2,000+ tokens/s
- **Long replies:** 20,000+ tokens without interruption
- CPU throttling at HOT didn't reduce generation speed, because the model runs on the GPU

The `llama_args` in `CONFIG` show the full llama-server setup used for this.

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `file not found: llama-server` | Fix `llama_server` in `CONFIG`, or run `where llama-server` to find it |
| CPU temperature shows `--` | Start LibreHardwareMonitor as admin with the web server on port 8085; use a recent version |
| `GPU clock not set (...)` | Run as administrator; close MSI Center / Afterburner if they control GPU clocks |
| Browser shows garbled text | Hard-refresh with Ctrl+F5 |
| Replies aren't throttled / you see no `>>` lines | Make sure your client uses port **8081** |
| llama-server: unknown argument | Update llama.cpp (`winget upgrade ggml.llamacpp`) |

## 📄 License

MIT
