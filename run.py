"""Launch both loopback services with the current interpreter."""
import os
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

os.chdir(Path(__file__).resolve().parent)
if Path(".deps").is_dir() and sys.prefix == sys.base_prefix:
    os.environ["PYTHONPATH"] = str(Path(".deps").resolve())
os.environ["API_URL"] = "http://127.0.0.1:8765"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 8765))
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8765"])
try:
    for attempt in range(120):
        if server.poll() is not None:
            sys.exit("API failed to start.")
        try:
            with urlopen(os.environ["API_URL"] + "/health", timeout=1) as response:
                if response.status == 200 and "approved_book" in json.load(response):
                    break
        except OSError:
            time.sleep(.5)
    else:
        sys.exit("API startup timed out.")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py",
                    "--server.address=127.0.0.1", "--server.port=8501",
                    "--server.headless=true", "--browser.gatherUsageStats=false"], check=True)
finally:
    server.terminate()
    server.wait()
