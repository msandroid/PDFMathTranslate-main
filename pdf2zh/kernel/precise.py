"""Precise kernel — pdf2zh_next (v2). Desktop: venv subprocess; iOS: in-process or embedded subprocess."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from pdf2zh.kernel.platform import (
    default_next_bundle_dir,
    embedded_python_executable,
    is_ios_embedded,
    pdf2zh_next_importable,
    precise_inprocess_usable,
    resolve_next_root,
)
from pdf2zh.kernel.v2_bridge import request_to_cli_args, request_to_env
from pdf2zh.kernel.protocol import TranslateRequest, TranslateResult

logger = logging.getLogger(__name__)

_SUBMODULE_DIR = default_next_bundle_dir()
_VENV_DIR = _SUBMODULE_DIR / ".venv"
_WORKER_SCRIPT = Path(__file__).resolve().parent / "v2_worker.py"


def _venv_python() -> str:
    if sys.platform == "win32":
        return str(_VENV_DIR / "Scripts" / "python.exe")
    return str(_VENV_DIR / "bin" / "python")


class PreciseKernel:
    """Kernel adapter for pdf2zh_next."""

    @property
    def name(self) -> str:
        return "precise"

    @property
    def version(self) -> str:
        if not self.is_available():
            return "unknown"
        try:
            import pdf2zh_next

            return getattr(pdf2zh_next, "__version__", "unknown")
        except Exception:
            return "unknown"

    def is_available(self) -> bool:
        if is_ios_embedded():
            return precise_inprocess_usable()
        if pdf2zh_next_importable():
            return True
        root = resolve_next_root()
        if root and (root / "pyproject.toml").exists():
            return True
        return (
            _SUBMODULE_DIR.is_dir()
            and (_SUBMODULE_DIR / "pyproject.toml").exists()
            and Path(_venv_python()).exists()
        )

    def ensure_venv(self) -> None:
        if is_ios_embedded() or pdf2zh_next_importable():
            if not pdf2zh_next_importable() and resolve_next_root() is None:
                raise RuntimeError(
                    "pdf2zh_next is not available in the embedded Python runtime. "
                    "Bundle pdf2zh_next into site-packages or set PDF2ZH_NEXT_ROOT."
                )
            return

        if (
            not _SUBMODULE_DIR.is_dir()
            or not (_SUBMODULE_DIR / "pyproject.toml").exists()
        ):
            raise RuntimeError(
                "PDFMathTranslate-next submodule not found. "
                "Run: git submodule update --init "
                "PDFMathTranslate/pdf2zh/kernel/PDFMathTranslate-next.git"
            )

        if Path(_venv_python()).exists() and self._package_importable():
            return

        logger.info("Creating precise kernel venv...")
        subprocess.run(
            [sys.executable, "-m", "venv", str(_VENV_DIR)],
            check=True,
            timeout=60,
        )

        logger.info("Installing pdf2zh_next into venv...")
        subprocess.run(
            [_venv_python(), "-m", "pip", "install", "-e", str(_SUBMODULE_DIR)],
            check=True,
            timeout=300,
            cwd=str(_SUBMODULE_DIR),
        )

        logger.info("Precise kernel venv ready.")

    def _package_importable(self) -> bool:
        try:
            result = subprocess.run(
                [_venv_python(), "-c", "import pdf2zh_next"],
                capture_output=True,
                timeout=30,
                cwd=str(_SUBMODULE_DIR),
                env={**os.environ, "PYTHONPATH": str(_SUBMODULE_DIR)},
            )
            return result.returncode == 0
        except Exception:
            return False

    def _build_subprocess_env(self, request: TranslateRequest) -> dict[str, str]:
        env = os.environ.copy()
        root = resolve_next_root() or _SUBMODULE_DIR
        if root.is_dir():
            env["PYTHONPATH"] = str(root)
        env.update(request_to_env(request))
        return env

    def _translate_inprocess(
        self,
        request: TranslateRequest,
        callback: Any = None,
    ) -> list[TranslateResult]:
        cli_args = request_to_cli_args(request)
        extra_env = request_to_env(request)

        def _cb(event: dict) -> None:
            if callback:
                callback(event)

        from pdf2zh.kernel.v2_runner import run_translation

        payload = run_translation(
            cli_args,
            next_root=resolve_next_root(),
            extra_env=extra_env,
            progress_callback=_cb if callback else None,
        )
        return self._results_from_payload(payload)

    def _results_from_payload(self, payload: dict) -> list[TranslateResult]:
        results = []
        for r in payload.get("results", []):
            results.append(
                TranslateResult(
                    mono_pdf=Path(r["mono_pdf"]) if r.get("mono_pdf") else None,
                    dual_pdf=Path(r["dual_pdf"]) if r.get("dual_pdf") else None,
                    time_cost=float(
                        r.get("time_cost", payload.get("time_cost", 0.0))
                    ),
                )
            )
        return results

    def _translate_subprocess(
        self,
        request: TranslateRequest,
        callback: Any = None,
    ) -> list[TranslateResult]:
        cli_args = request_to_cli_args(request)
        input_json = json.dumps(cli_args)
        env = self._build_subprocess_env(request)

        if is_ios_embedded():
            python_bin = embedded_python_executable()
            cwd = str(resolve_next_root() or _SUBMODULE_DIR)
        else:
            self.ensure_venv()
            python_bin = _venv_python()
            cwd = str(_SUBMODULE_DIR)

        cmd = [python_bin, str(_WORKER_SCRIPT)]
        logger.info("Starting precise kernel subprocess: %s", " ".join(cmd))

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=env,
        )

        stderr_lines: list[str] = []
        try:
            assert proc.stdin is not None
            assert proc.stderr is not None
            assert proc.stdout is not None
            proc.stdin.write(input_json)
            proc.stdin.close()

            for line in proc.stderr:
                line = line.strip()
                if not line:
                    continue
                stderr_lines.append(line)
                try:
                    event = json.loads(line)
                    if isinstance(event, dict) and callback:
                        callback(event)
                except (json.JSONDecodeError, ValueError):
                    print(line, file=sys.stderr, flush=True)

            stdout = proc.stdout.read()
            proc.wait()

        except Exception:
            proc.kill()
            raise

        if proc.returncode != 0:
            detail = "\n".join(stderr_lines[-20:]) if stderr_lines else "(no stderr)"
            raise RuntimeError(
                f"Precise kernel subprocess failed (exit {proc.returncode}):\n{detail}"
            )

        try:
            result_data = json.loads(stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"Invalid JSON from worker: {stdout[:200]}")

        return self._results_from_payload(result_data)

    def translate(
        self,
        request: TranslateRequest,
        callback: Any = None,
        cancellation_event: Optional[asyncio.Event] = None,
    ) -> list[TranslateResult]:
        del cancellation_event
        if pdf2zh_next_importable() or is_ios_embedded():
            try:
                return self._translate_inprocess(request, callback)
            except Exception as inproc_err:
                if is_ios_embedded():
                    raise RuntimeError(
                        "Precise kernel cannot run on iOS: in-process execution failed and "
                        "subprocess is unsupported. Use the fast translate_stream path."
                    ) from inproc_err
                logger.warning(
                    "Precise in-process failed (%s); trying subprocess",
                    inproc_err,
                )
        self.ensure_venv()
        return self._translate_subprocess(request, callback)

    async def translate_async(
        self,
        request: TranslateRequest,
        callback: Any = None,
        cancellation_event: Optional[asyncio.Event] = None,
    ) -> list[TranslateResult]:
        return await asyncio.to_thread(
            self.translate, request, callback, cancellation_event
        )


def setup_precise_cli() -> None:
    """CLI entry point: provision the precise kernel venv (desktop only)."""
    logging.basicConfig(level=logging.INFO)
    PreciseKernel().ensure_venv()
