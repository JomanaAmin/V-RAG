from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from importlib.util import find_spec
from pathlib import Path
from typing import Any


SERVING_DIR = Path(__file__).resolve().parent
RAG_DIR = SERVING_DIR.parents[2]
DEFAULT_MODEL_PATH = (
    RAG_DIR
    / "Qwen3.5-9B-abliterated-Q4_K_M"
    / "Qwen3.5-9B-abliterated-Q4_K_M.gguf"
)
DEFAULT_MODEL_REPO = "v-rag/qwen3.5-9b-abliterated"
LM_STUDIO_HOST = os.getenv("LM_STUDIO_HOST", "127.0.0.1")
LM_STUDIO_PORT = int(os.getenv("LM_STUDIO_PORT", "1234"))
RAG_HOST = os.getenv("RAG_HOST", "127.0.0.1")
RAG_PORT = int(os.getenv("RAG_PORT", "8000"))
CONTEXT_LENGTH = int(os.getenv("LMS_CONTEXT_LENGTH", "8192"))
GPU_RESERVE_GIB = float(os.getenv("LMS_GPU_RESERVE_GIB", "1.5"))
GPU_STEP_PERCENT = 5
MODEL_IDENTIFIER = "v-rag-qwen"
REQUIRED_MODULES = {
    "fastapi": "fastapi",
    "numpy": "numpy",
    "sentence_transformers": "sentence-transformers",
    "uvicorn": "uvicorn",
}


def _check_python_dependencies() -> None:
    missing = [
        package
        for module, package in REQUIRED_MODULES.items()
        if find_spec(module) is None
    ]
    if missing:
        requirements = SERVING_DIR / "requirements.txt"
        raise RuntimeError(
            f"Missing Python dependencies for {sys.executable}: {', '.join(missing)}.\n"
            f"Install them into this interpreter with:\n"
            f'"{sys.executable}" -m pip install -r "{requirements}"'
        )


def _resolve_lms() -> str:
    executable = shutil.which("lms")
    if not executable:
        raise FileNotFoundError(
            "LM Studio's 'lms' command was not found. Install LM Studio, run it once "
            "to initialize it, and ensure its CLI is on PATH."
        )
    return executable


def _resolve_model_path() -> Path:
    configured = os.getenv("RAG_MODEL_PATH")
    model = Path(configured).expanduser().resolve() if configured else DEFAULT_MODEL_PATH
    if not model.is_file():
        raise FileNotFoundError(
            f"GGUF model not found: {model}. Set RAG_MODEL_PATH to its location."
        )
    return model


def _run_lms(lms: str, *arguments: str, include_stderr: bool = False) -> str:
    result = subprocess.run(
        [lms, *arguments],
        cwd=SERVING_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
    if result.returncode:
        raise RuntimeError(
            f"`lms {' '.join(arguments)}` failed with exit code {result.returncode}:\n{output}"
        )
    if include_stderr:
        return output
    return result.stdout.strip()


def _json_command(lms: str, *arguments: str) -> Any:
    output = _run_lms(lms, *arguments)
    try:
        return json.loads(output)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"`lms {' '.join(arguments)}` did not return valid JSON.") from exc


def _model_entries(lms: str) -> list[dict[str, Any]]:
    entries = _json_command(lms, "ls", "--json")
    if not isinstance(entries, list):
        raise RuntimeError("`lms ls --json` returned an unexpected model list.")
    return [entry for entry in entries if isinstance(entry, dict)]


def _resolve_model_key(lms: str, model_path: Path) -> str:
    model_repo = os.getenv("LMS_MODEL_REPO", DEFAULT_MODEL_REPO)

    def find_key() -> str | None:
        for entry in _model_entries(lms):
            if entry.get("type") != "llm":
                continue
            model_key = str(entry.get("modelKey", ""))
            model_path_in_store = str(entry.get("path", "")).replace("\\", "/")
            model_path_matches = (
                model_path_in_store.casefold().startswith(f"{model_repo}/".casefold())
                and Path(model_path_in_store).name.casefold() == model_path.name.casefold()
            )
            key_matches = model_key.split("@", 1)[0].casefold() == model_repo.casefold()
            if key_matches or model_path_matches:
                return model_key
        return None

    model_key = find_key()
    if model_key:
        return model_key

    print(f"Registering GGUF from {model_path} in LM Studio using a hard link...")
    _run_lms(
        lms,
        "import",
        str(model_path),
        "--hard-link",
        "--user-repo",
        model_repo,
        "--yes",
    )
    model_key = find_key()
    if not model_key:
        raise RuntimeError(
            f"LM Studio import completed, but model key {model_repo!r} was not found "
            "in `lms ls --json`."
        )
    return model_key


def _api_models() -> list[str] | None:
    url = f"http://{LM_STUDIO_HOST}:{LM_STUDIO_PORT}/v1/models"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    models = data.get("data", []) if isinstance(data, dict) else []
    return [
        str(model["id"])
        for model in models
        if isinstance(model, dict) and model.get("id")
    ]


def _ensure_headless_server(lms: str) -> None:
    print(_run_lms(lms, "daemon", "up", "--json"))
    if _api_models() is not None:
        print(f"LM Studio server is already responding on {LM_STUDIO_HOST}:{LM_STUDIO_PORT}.")
        return

    print(f"Starting the headless LM Studio server on port {LM_STUDIO_PORT}...")
    _run_lms(
        lms,
        "server",
        "start",
        "--port",
        str(LM_STUDIO_PORT),
        "--bind",
        LM_STUDIO_HOST,
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if _api_models() is not None:
            return
        time.sleep(1)
    raise TimeoutError("LM Studio server did not become ready within 60 seconds.")


def _gpu_memory() -> tuple[str, int] | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    result = subprocess.run(
        [
            nvidia_smi,
            "--query-gpu=index,name,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")

    devices = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) != 3:
            continue
        try:
            devices.append((int(parts[0]), parts[1], int(parts[2])))
        except ValueError:
            continue
    if not devices:
        raise RuntimeError("nvidia-smi did not report any NVIDIA GPUs.")

    requested_index = int(os.getenv("LMS_GPU_INDEX", str(devices[0][0])))
    for index, name, free_mib in devices:
        if index == requested_index:
            return name, free_mib
    raise RuntimeError(f"GPU index {requested_index} was not reported by nvidia-smi.")


def _run_estimate(lms: str, model_key: str, gpu_ratio: float | None) -> str:
    command = [
        "load",
        model_key,
        "--context-length",
        str(CONTEXT_LENGTH),
        "--estimate-only",
    ]
    if gpu_ratio is not None:
        command.extend(["--gpu", f"{gpu_ratio:.2f}"])
    return _run_lms(lms, *command, include_stderr=True)


def _estimated_gpu_mib(output: str) -> float:
    match = re.search(
        r"Estimated GPU Memory:\s*([\d.]+)\s*(MiB|GiB|MB|GB)",
        output,
        re.IGNORECASE,
    )
    if not match:
        raise RuntimeError(f"Could not parse LM Studio's GPU estimate:\n{output}")
    value = float(match.group(1))
    unit = match.group(2).casefold()
    if unit == "mib":
        return value
    if unit == "mb":
        return value * 1_000_000 / 1_048_576
    if unit == "gb":
        return value * 1_000_000_000 / 1_048_576
    return value * 1024


def _choose_gpu_offload(lms: str, model_key: str) -> tuple[float | None, str]:
    gpu = _gpu_memory()
    override = os.getenv("LMS_GPU_OFFLOAD")
    if override is not None:
        ratio = float(override)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("LMS_GPU_OFFLOAD must be between 0 and 1.")
        estimate = _run_estimate(lms, model_key, ratio)
        if gpu:
            reserve_mib = GPU_RESERVE_GIB * 1024
            available_budget = gpu[1] - reserve_mib
            if _estimated_gpu_mib(estimate) > available_budget:
                raise RuntimeError(
                    f"Requested {ratio:.0%} GPU offload exceeds available VRAM after "
                    f"the {GPU_RESERVE_GIB:g} GiB reserve."
                )
        return ratio, estimate

    if not gpu:
        print("nvidia-smi not found; asking LM Studio to choose GPU placement automatically.")
        return None, _run_estimate(lms, model_key, None)

    name, free_mib = gpu
    reserve_mib = GPU_RESERVE_GIB * 1024
    available_budget = free_mib - reserve_mib
    print(
        f"GPU: {name}; free {free_mib / 1024:.2f} GiB; "
        f"reserving {GPU_RESERVE_GIB:g} GiB."
    )
    if available_budget <= 0:
        raise RuntimeError("Free VRAM is below the configured safety reserve.")

    for percent in range(100, -1, -GPU_STEP_PERCENT):
        ratio = percent / 100
        estimate = _run_estimate(lms, model_key, ratio)
        if _estimated_gpu_mib(estimate) <= available_budget:
            print(f"Selected GPU offload: {percent}% at context {CONTEXT_LENGTH:,}.")
            return ratio, estimate
    raise RuntimeError(
        "The model estimate does not fit in available VRAM, even with 0% GPU offload."
    )


def _loaded_model(lms: str, model_path: Path, model_key: str) -> str | None:
    records = _json_command(lms, "ps", "--json")
    if not isinstance(records, list):
        raise RuntimeError("`lms ps --json` returned an unexpected loaded-model list.")
    expected_name = model_path.name.casefold()
    for record in records:
        if not isinstance(record, dict):
            continue
        fields = {str(key).casefold(): value for key, value in record.items()}
        identifier = fields.get("identifier") or fields.get("modelkey") or model_key
        loaded_path = str(fields.get("path", "")).replace("\\", "/").casefold()
        if expected_name in loaded_path or str(identifier).casefold() == model_key.casefold():
            return str(identifier)
    return None


def _load_model(
    lms: str,
    model_key: str,
    gpu_ratio: float | None,
) -> str:
    command = [
        "load",
        model_key,
        "--context-length",
        str(CONTEXT_LENGTH),
        "--identifier",
        MODEL_IDENTIFIER,
        "--yes",
    ]
    if gpu_ratio is not None:
        command.extend(["--gpu", f"{gpu_ratio:.2f}"])
    output = _run_lms(lms, *command, include_stderr=True)
    if output:
        print(output)
    return MODEL_IDENTIFIER


def main() -> int:
    _check_python_dependencies()
    lms = _resolve_lms()
    model_path = _resolve_model_path()
    _run_lms(lms, "daemon", "up", "--json")
    model_key = _resolve_model_key(lms, model_path)
    _ensure_headless_server(lms)

    model_id = _loaded_model(lms, model_path, model_key)
    if model_id:
        print(f"Reusing already loaded model {model_id}; its current load settings are unchanged.")
    else:
        gpu_ratio, estimate = _choose_gpu_offload(lms, model_key)
        print(estimate)
        model_id = _load_model(lms, model_key, gpu_ratio)

    os.environ["RAG_LLM_BASE_URL"] = f"http://{LM_STUDIO_HOST}:{LM_STUDIO_PORT}/v1"
    os.environ["RAG_LLM_MODEL"] = model_id
    os.environ.setdefault("RAG_EMBEDDING_DEVICE", "cpu")
    os.environ.setdefault("RAG_PIPELINE_DIR", str(SERVING_DIR.parent))
    sys.path.insert(0, str(SERVING_DIR))
    os.chdir(SERVING_DIR)

    import uvicorn

    print(f"Starting RAG API at http://{RAG_HOST}:{RAG_PORT} using {model_id}.")
    uvicorn.run("app:app", host=RAG_HOST, port=RAG_PORT)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
