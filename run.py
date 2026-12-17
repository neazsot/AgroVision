"""Start the lightweight Streamlit app in its own virtual environment."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

root = Path(__file__).resolve().parent
os.chdir(root)
env = root / ".venv"
python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if sys.version_info[:2] < (3, 11):
    sys.exit("Установите Python 3.12 и повторите запуск.")
if not python.exists():
    venv.create(env, with_pip=True)
requirements = ["requirements.txt", "requirements-app.txt"]
digest = hashlib.sha256(b"".join(Path(p).read_bytes() for p in requirements)).hexdigest()
stamp = env / "agrovision-version"
if not stamp.exists() or stamp.read_text() != digest:
    subprocess.run([python, "-m", "pip", "install", "-r", requirements[0],
                    "-r", requirements[1]], check=True)
    stamp.write_text(digest)
os.environ["AGROVISION_LOCAL"] = "1"
if "--map-only" in sys.argv:
    os.environ["AGROVISION_MAP_ONLY"] = "1"
if os.getenv("REQUESTS_CA_BUNDLE"):
    for key in ("GDAL_CURL_CA_BUNDLE", "CURL_CA_BUNDLE"):
        os.environ.setdefault(key, os.environ["REQUESTS_CA_BUNDLE"])
sys.exit(subprocess.call([python, "-m", "streamlit", "run", "app/main.py",
                          "--server.address=127.0.0.1", "--server.headless=true",
                          "--browser.gatherUsageStats=false"]))
