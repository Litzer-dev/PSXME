"""Launch the PSXME local web studio and open it in the default browser."""

import threading
import time
import webbrowser

import uvicorn


def _open_browser(url: str):
    time.sleep(1.0)
    webbrowser.open(url)


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8420
    url = f"http://{host}:{port}"
    print(f"PSXME Studio running at {url}")
    threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
    uvicorn.run("backend.server:app", host=host, port=port, reload=False)
