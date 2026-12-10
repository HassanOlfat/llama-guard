"""
llama_guard.py - thermal & load guard for llama.cpp on Windows 11

  VS Code / chatbot  -->  llama_guard (:8081)  -->  llama-server (:8080)
                                |
                   monitors CPU/GPU usage + temperature
                   and throttles when things get hot

Levels: 0 COOL, 1 WARM, 2 HOT, 3 CRITICAL
Actions per level: Windows max CPU state (99% = turbo off), llama-server
process priority, NVIDIA power limit, max_tokens cap, delay between
requests, and at CRITICAL: new requests wait and running ones are stopped.
"""
import asyncio, json, subprocess, time
from collections import deque
from contextlib import asynccontextmanager

import httpx, psutil, uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# ----------------------------- CONFIG ---------------------------------------
CONFIG = {
    "launch_server": True,   # False = llama-server is already running
    "llama_server": r"C:\Users\Hassan\AppData\Local\Microsoft\WinGet\Packages"
                    r"\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe"
                    r"\llama-server.exe",
    # Tuned for: Intel Ultra 9 275HX, RTX 5080 Laptop 16 GB, 16 GB RAM
    # For a split GGUF, point at the "-00001-of-0000N.gguf" file.
    "model": r"D:\AI\gguf files\Qwen4-35B-A3B-UD-IQ2_XXS"
             r"\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "llama_args": [
        "-ngl", "99",
        # IQ2_XXS fits fully in VRAM -> keep "0".
        # UD-IQ3_XXS: start at "12", lower it while VRAM stays under ~15 GB.
        "--n-cpu-moe", "0",
        "-c", "32768", "-t", "8",
        "-np", "1",                         # 1 user -> reuse prompt cache
        "--jinja",
        # Keep Qwen4's engram table on the SSD instead of RAM/VRAM
        "--load-mode", "mmap", "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        # Built-in MTP head: ~1.3x faster generation
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        # Thinking-mode sampling for coding (+ anti-loop for 2-bit)
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
        "--min-p", "0.01", "--presence-penalty", "1.5",
        "--host", "127.0.0.1", "--port", "8080"],
    "upstream": "http://127.0.0.1:8080",
    "proxy_port": 8081,
    "lhm_url": "http://127.0.0.1:8085/data.json",  # LibreHardwareMonitor

    # thresholds for WARM, HOT, CRITICAL (degrees C)
    # Intel HX laptop CPUs normally sit at 85-95C under load (max 105C)
    "limits": {"cpu_temp": [88, 95, 100], "gpu_temp": [78, 83, 87],
               # average usage (%) over ~30 s; only raises to WARM
               "cpu_usage": 90, "gpu_usage": 97},
    # per level:       COOL   WARM  HOT   CRITICAL
    "max_tokens":     [0,    0,    0,    0],     # 0 = never cut a reply
    "cpu_max_state":  [100,  99,   75,   50],    # % (99 disables turbo)
    "gpu_power_pct":  [100,  85,   70,   55],    # % of default power limit
    "gpu_clock_mhz":  [0,    2100, 1500, 900],   # 0 = no cap (laptop-safe)
    "delay_s":        [0,    0,    2,    5],     # pause before each request
    "cooldown_wait_s": 30,   # max pause before a NEW request at CRITICAL,
                             # then it runs anyway (never rejected)
    "stop_at_critical": False,  # True = cut a running reply at CRITICAL
    "cool_polls": 5,         # polls below a level before stepping down
    "poll_s": 2,
}
# ----------------------------------------------------------------------------

LEVELS = ["COOL", "WARM", "HOT", "CRITICAL"]
GEN_PATHS = {"v1/chat/completions", "v1/completions", "chat/completions",
             "completion", "completions"}
# content-encoding is NOT stripped: llama-server sends its web UI as gzip,
# and the browser needs that header to unpack it.
HOP = {"host", "content-length", "transfer-encoding", "connection",
       "accept-encoding"}
state = {"level": 0, "cpu_usage": 0.0, "cpu_temp": None,
         "gpu_usage": None, "gpu_temp": None, "actions": []}
llama_proc = None
client = httpx.AsyncClient(base_url=CONFIG["upstream"],
                           timeout=httpx.Timeout(None, connect=5))

try:
    import pynvml
    pynvml.nvmlInit()
    GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    GPU = None


# ----------------------------- SENSORS --------------------------------------
async def read_cpu_temp(c):
    try:
        data = (await c.get(CONFIG["lhm_url"], timeout=1)).json()
    except Exception:
        return None
    temps, keys = [], ("CPU Package", "Tctl", "Tdie", "CPU Core")

    def walk(n):
        v = str(n.get("Value", ""))
        t = n.get("Text", "")
        if "°C" in v and "Distance" not in t and any(k in t for k in keys):
            try:
                temps.append(float(v.split()[0].replace(",", ".")))
            except ValueError:
                pass
        for ch in n.get("Children", []):
            walk(ch)
    walk(data)
    return max(temps) if temps else None


def read_gpu():
    if not GPU:
        return None, None
    try:
        u = pynvml.nvmlDeviceGetUtilizationRates(GPU).gpu
        t = pynvml.nvmlDeviceGetTemperature(GPU, pynvml.NVML_TEMPERATURE_GPU)
        return u, t
    except pynvml.NVMLError:
        return None, None


# ----------------------------- ACTIONS --------------------------------------
def run(cmd):
    subprocess.run(cmd, capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)


def find_llama():
    if llama_proc and llama_proc.poll() is None:
        return psutil.Process(llama_proc.pid)
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower().startswith("llama-server"):
            return p


def apply_level(lvl):
    acts = []
    pct = CONFIG["cpu_max_state"][lvl]
    for sub in ("/setacvalueindex", "/setdcvalueindex"):
        run(["powercfg", sub, "SCHEME_CURRENT", "SUB_PROCESSOR",
             "PROCTHROTTLEMAX", str(pct)])
    run(["powercfg", "/setactive", "SCHEME_CURRENT"])
    acts.append(f"CPU max {pct}%")

    p = find_llama()
    if p:
        try:
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if lvl
                   else psutil.NORMAL_PRIORITY_CLASS)
            acts.append("prio " + ("low" if lvl else "normal"))
        except psutil.Error:
            pass

    if GPU:
        try:
            d = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(GPU)
            mn, _ = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(GPU)
            w = max(mn, d * CONFIG["gpu_power_pct"][lvl] // 100)
            pynvml.nvmlDeviceSetPowerManagementLimit(GPU, w)
            acts.append(f"GPU {w // 1000}W")
        except pynvml.NVMLError:
            pass  # laptop GPUs usually block power limits -> clocks below
        try:
            mhz = CONFIG["gpu_clock_mhz"][lvl]
            if mhz:
                pynvml.nvmlDeviceSetGpuLockedClocks(GPU, 210, mhz)
                acts.append(f"GPU clock <= {mhz}MHz")
            else:
                pynvml.nvmlDeviceResetGpuLockedClocks(GPU)
                acts.append("GPU clock normal")
        except pynvml.NVMLError as e:
            acts.append(f"GPU clock not set ({e})")

    cap = CONFIG["max_tokens"][lvl]
    acts.append(f"max_tokens {cap}" if cap else "no token cap")
    state["actions"] = acts


# ----------------------------- MONITOR LOOP ---------------------------------
def lvl_of(v, th):
    return 0 if v is None else sum(v >= t for t in th)


async def monitor():
    hc, hg = deque(maxlen=15), deque(maxlen=15)
    hct, hgt = deque(maxlen=3), deque(maxlen=3)  # smooth short spikes
    cool = 0
    psutil.cpu_percent(None)
    L = CONFIG["limits"]
    async with httpx.AsyncClient() as c:
        while True:
            await asyncio.sleep(CONFIG["poll_s"])
            cu = psutil.cpu_percent(None)
            ct = await read_cpu_temp(c)
            gu, gt = read_gpu()
            hc.append(cu); hg.append(gu or 0)
            if ct is not None: hct.append(ct)
            if gt is not None: hgt.append(gt)
            sct = sum(hct) / len(hct) if hct else None
            sgt = sum(hgt) / len(hgt) if hgt else None
            ac, ag = sum(hc) / len(hc), sum(hg) / len(hg)
            busy = ac >= L["cpu_usage"] or ag >= L["gpu_usage"]
            lc, lg = lvl_of(sct, L["cpu_temp"]), lvl_of(sgt, L["gpu_temp"])
            target = max(lc, lg, 1 if busy else 0)
            why = ([f"CPU temp {sct:.0f}C"] if lc else []) + \
                  ([f"GPU temp {sgt:.0f}C"] if lg else []) + \
                  ([f"avg usage CPU {ac:.0f}% / GPU {ag:.0f}%"] if busy else [])

            cur = new = state["level"]
            if target > cur:
                new, cool = target, 0
            elif max(lvl_of(None if sct is None else sct + 3, L["cpu_temp"]),
                     lvl_of(None if sgt is None else sgt + 3, L["gpu_temp"]),
                     1 if busy else 0) < cur:   # 3C margin before stepping down
                cool += 1
                if cool >= CONFIG["cool_polls"]:
                    new, cool = cur - 1, 0
            else:
                cool = 0  # in the 3C band or same level: hold

            state.update(cpu_usage=cu, cpu_temp=ct, gpu_usage=gu, gpu_temp=gt)
            if new != cur:
                state["level"] = new
                await asyncio.to_thread(apply_level, new)
                reason = ", ".join(why) if new > cur else "cooled down"
                print(f"\n>> {LEVELS[cur]} -> {LEVELS[new]} ({reason}): "
                      + ", ".join(state["actions"]))

            f = lambda v, u: "--" if v is None else f"{v:.0f}{u}"
            print(f"\r[{LEVELS[new]:8}] CPU {f(cu, '%'):>4} {f(ct, 'C'):>4} | "
                  f"GPU {f(gu, '%'):>4} {f(gt, 'C'):>4}   ", end="", flush=True)


# ----------------------------- PROXY ----------------------------------------
@asynccontextmanager
async def lifespan(app):
    global llama_proc
    if CONFIG["launch_server"]:
        import os, shutil
        exe = CONFIG["llama_server"]
        if not os.path.isfile(exe):
            exe = shutil.which("llama-server") or ""
        missing = [n for n, p in (("llama-server", exe),
                                  ("model", CONFIG["model"]))
                   if not os.path.isfile(p)]
        if missing:
            raise SystemExit(
                "\nERROR: file not found: " + ", ".join(missing) +
                f"\n  llama_server = {CONFIG['llama_server']}"
                f"\n  model        = {CONFIG['model']}"
                "\nFix the paths in CONFIG at the top of llama_guard.py.")
        CONFIG["llama_server"] = exe
        llama_proc = subprocess.Popen([CONFIG["llama_server"], "-m",
                                       CONFIG["model"], *CONFIG["llama_args"]])
        print("Starting llama-server ...")
        for _ in range(600):
            try:
                if (await client.get("/health")).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
    apply_level(0)
    task = asyncio.create_task(monitor())
    port = CONFIG["proxy_port"]
    print(f"Guard ready  chat: http://127.0.0.1:{port}   "
          f"API: http://127.0.0.1:{port}/v1   status: /guard/status")
    if not GPU:
        print("(no NVIDIA GPU found - GPU monitoring off)")
    yield
    task.cancel()
    apply_level(0)  # restore normal settings
    if llama_proc:
        llama_proc.terminate()


app = FastAPI(lifespan=lifespan)


@app.get("/guard/status")
async def guard_status():
    return {**state, "level_name": LEVELS[state["level"]]}


def cap_tokens(body, path, lv):
    try:
        data = json.loads(body)
        cap = CONFIG["max_tokens"][lv]
        if not cap:
            return body
        keys = ["n_predict"] if path == "completion" else ["max_tokens"]
        keys += [k for k in ("max_completion_tokens",) if k in data]
        for k in keys:
            cur = data.get(k)
            data[k] = cap if cur in (None, -1) else min(int(cur), cap)
        return json.dumps(data).encode()
    except (ValueError, TypeError, AttributeError):
        return body


@app.api_route("/{path:path}",
               methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"])
async def proxy(path: str, request: Request):
    body = await request.body()
    p = path.strip("/")
    is_gen = request.method == "POST" and p in GEN_PATHS

    if is_gen:
        t0 = time.time()
        # CRITICAL: pause a little to cool down, then run anyway
        while (state["level"] >= 3
               and time.time() - t0 < CONFIG["cooldown_wait_s"]):
            await asyncio.sleep(1)
        lv = state["level"]
        await asyncio.sleep(CONFIG["delay_s"][lv])
        body = cap_tokens(body, p, lv)

    url = "/" + path + (f"?{request.url.query}" if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    try:
        r = await client.send(client.build_request(
            request.method, url, headers=headers, content=body), stream=True)
    except httpx.HTTPError as e:
        return JSONResponse(status_code=502,
                            content={"error": {"message": f"llama-server: {e}"}})

    sse = "text/event-stream" in r.headers.get("content-type", "")

    async def stream():
        try:
            async for chunk in r.aiter_raw():
                if (CONFIG["stop_at_critical"] and is_gen
                        and state["level"] >= 3):  # optional hard stop
                    print("\n>> CRITICAL: stopped the running reply")
                    if sse:
                        yield (b'\n\ndata: {"choices":[{"index":0,"delta":'
                               b'{"content":"\\n\\n[stopped: system too hot]"},'
                               b'"finish_reason":"length"}]}\n\ndata: [DONE]\n\n')
                    break
                yield chunk
        finally:
            await r.aclose()  # closing the connection cancels llama.cpp

    return StreamingResponse(stream(), status_code=r.status_code, headers={
        k: v for k, v in r.headers.items() if k.lower() not in HOP})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=CONFIG["proxy_port"],
                log_level="warning")
