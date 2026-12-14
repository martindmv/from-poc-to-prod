import subprocess
import sys

from tagsuggest.serve import stop, wait_until_ready


def test_wait_gives_up_when_the_process_dies():
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    assert wait_until_ready("http://127.0.0.1:9/health", dead, timeout=30) is False


def test_wait_gives_up_after_timeout():
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert wait_until_ready("http://127.0.0.1:9/health", alive, timeout=1) is False
    finally:
        stop(alive)
    assert alive.poll() is not None


def test_sigterm_stops_like_ctrl_c():
    """In Docker the launcher is PID 1: without a handler, SIGTERM (docker stop, Render) is ignored."""
    import signal

    import pytest

    from tagsuggest.serve import stop_on_sigterm

    previous = signal.getsignal(signal.SIGTERM)
    try:
        stop_on_sigterm()
        with pytest.raises(KeyboardInterrupt):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    finally:
        signal.signal(signal.SIGTERM, previous)
