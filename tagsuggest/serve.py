"""Start the API and the Streamlit UI together; Ctrl+C (or SIGTERM) stops both.

Run:  .venv/Scripts/python.exe -m tagsuggest.serve
The API listens on 127.0.0.1 only: the UI is the one reached from outside.
Both servers are started with `python -m`, as Windows application control blocks the .exe launchers.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

import httpx

UI_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.py")


def wait_until_ready(url: str, process: subprocess.Popen, timeout: float) -> bool:
    """Poll url until it answers 200. False if the process dies or the timeout is reached."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            if httpx.get(url, timeout=2).is_success:
                return True
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    return False


def stop(*processes: subprocess.Popen) -> None:
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def stop_on_sigterm() -> None:
    """Treat SIGTERM (docker stop, Render redeploy) like Ctrl+C: in a container this launcher is PID 1,
    and PID 1 ignores SIGTERM unless it installs a handler."""
    def handler(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--ui-address", default="localhost", help="0.0.0.0 to accept outside connections (Docker)")
    parser.add_argument("--headless", action="store_true", help="do not open a browser")
    parser.add_argument("--api-timeout", type=float, default=180, help="seconds to wait for the models to load")
    args = parser.parse_args(argv)
    stop_on_sigterm()

    api_url = f"http://127.0.0.1:{args.api_port}"
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "tagsuggest.api:app",
                            "--host", "127.0.0.1", "--port", str(args.api_port)])
    ui = None
    try:
        print(f"[serve] Waiting for the API ({api_url}) to load the models...", flush=True)
        if not wait_until_ready(f"{api_url}/health", api, args.api_timeout):
            print("[serve] The API did not start, see its log above.", file=sys.stderr)
            stop(api)
            return 1

        ui = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", UI_SCRIPT, "--server.port", str(args.ui_port),
             "--server.address", args.ui_address, "--server.headless", str(args.headless).lower(),
             "--browser.gatherUsageStats", "false"],
            # The API is internal: its URL would point to the visitor's own machine.
            env={**os.environ, "TAGSUGGEST_API_URL": api_url, "TAGSUGGEST_SHOW_API_URL": "0"})
        print(f"[serve] UI on http://{args.ui_address}:{args.ui_port} ; Ctrl+C to stop.", flush=True)

        # Run until one of them stops (or Ctrl+C), then stop the other.
        while api.poll() is None and ui.poll() is None:
            time.sleep(0.5)
        crashed = "API" if api.poll() is not None else "UI"
        print(f"[serve] The {crashed} stopped; stopping the other server.", file=sys.stderr)
        stop(api, ui)
        return 1
    except KeyboardInterrupt:
        print("[serve] Stopping...", flush=True)
        stop(*[p for p in (api, ui) if p is not None])
        return 0


if __name__ == "__main__":
    sys.exit(main())
