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
