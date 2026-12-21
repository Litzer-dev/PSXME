"""Launch the PSXME local web studio and open it in the default browser."""

import os

# Silence noisy MediaPipe / TensorFlow Lite C++ INFO/WARNING logs
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import threading
import time
import webbrowser

import uvicorn


def _open_browser(url: str):
    time.sleep(1.0)
    webbrowser.open(url)


if __name__ == "__main__":
    from backend.hardware import HARDWARE

    host = "127.0.0.1"
    port = 8420
    url = f"http://{host}:{port}"
    print(f"PSXME Studio running at {url}")
    print(f"Accelerator: {HARDWARE.badge}")
    if HARDWARE.install_hint:
        print(f"Tip for GPU acceleration: {HARDWARE.install_hint}")
    threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
    uvicorn.run("backend.server:app", host=host, port=port, reload=False)
