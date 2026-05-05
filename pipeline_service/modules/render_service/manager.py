from __future__ import annotations

import subprocess
import time
import urllib.request
import urllib.error
from pathlib import Path

from logger_config import logger

_NODE_DIR = Path(__file__).parent   # pipeline_service/modules/render_service/


class RenderServiceManager:
    """
    Manages the lifecycle of the Node.js render service as a subprocess.

    On startup: runs `npm install` (if node_modules missing) then starts
    `node src/server.js`. Polls /ping until ready before returning.

    On shutdown: terminates the process cleanly.
    """

    def __init__(self, port: int = 80) -> None:
        self.port = port
        self._proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self._ensure_deps()

        env = {"PORT": str(self.port), "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
        self._proc = subprocess.Popen(
            ["node", "src/server.js"],
            cwd=str(_NODE_DIR),
            env=env,
        )
        logger.info(f"Render service started (pid={self._proc.pid}, port={self.port})")
        self._wait_ready()

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait()
            except subprocess.TimeoutExpired:
                self._proc.kill()
            logger.info("Render service stopped")
        self._proc = None

    def _ensure_deps(self) -> None:
        if not (_NODE_DIR / "node_modules").exists():
            logger.info("Installing render service npm dependencies…")
            subprocess.run(
                ["npm", "install", "--omit=dev"],
                cwd=str(_NODE_DIR),
                check=True,
            )

    def _wait_ready(self) -> None:
        while True:
            if self._proc.poll() is not None:
                raise RuntimeError(f"Render service exited unexpectedly (code={self._proc.returncode})")
            try:
                with urllib.request.urlopen(f"{self.url}/ping", timeout=None) as r:
                    if r.status == 200:
                        logger.info(f"Render service ready at {self.url}")
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2)
