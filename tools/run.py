"""Run the FastFlowLM-to-Vulkan bridge and a matching pure-Vulkan baseline."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

from transfer import convert

CONTEXT_LENGTH = 32768


@contextmanager
def child(command, **options):
    with subprocess.Popen(command, **options) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def loopback_port():
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        return bound.getsockname()[1]


def ready(process, port, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("FastFlowLM exited while loading")
        try:
            with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=0.5) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.15)
    raise TimeoutError("FastFlowLM did not become ready")


class VulkanWorker:
    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self.output = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.wait_for("READY")

    def _read(self):
        for line in self.process.stdout:
            self.output.put(line.rstrip("\r\n"))
        self.output.put(None)

    def wait_for(self, prefix):
        answer = ""
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.output.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as error:
                raise TimeoutError(f"Timed out waiting for Vulkan {prefix}") from error
            if line is None:
                raise RuntimeError(f"Vulkan worker exited while waiting for {prefix}")
            if line.startswith("ANSWER "):
                answer = line[7:]
            if line.startswith(prefix):
                return line[len(prefix):], answer

    def request(self, action, prompt, state, prefix, *extra):
        quoted = (json.dumps(str(path), ensure_ascii=False) for path in (prompt, state))
        line = " ".join((action, *quoted, *(str(value) for value in extra)))
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        return self.wait_for(prefix)

    def generate(self, mode, prompt, output, state="-", start=0):
        metrics, answer = self.request(mode, prompt, state, "RESULT ", output, f"{start:.9f}")
        return {**json.loads(metrics), "answer": answer}


def handoff(args, vulkan, flm, channel, prompt):
    snapshot, token_ids, translated = (
        channel / name for name in ("state.bin", "in-flight.tokens", "vulkan.bin")
    )
    for name in ("state.bin", "in-flight.tokens", "error"):
        (channel / name).unlink(missing_ok=True)
    count, _ = vulkan.request("tokens", prompt, channel / "request.tokens", "TOKENS ")
    deadline = time.monotonic() + args.timeout
    while not snapshot.is_file():
        error = channel / "error"
        if error.is_file():
            raise RuntimeError(error.read_text())
        if flm.poll() is not None:
            raise RuntimeError("FastFlowLM exited before exporting the state")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for FastFlowLM state")
        time.sleep(0.003)

    available = time.monotonic()
    tokens, start, prefill_finished = convert(snapshot, token_ids, translated)
    translated_at = time.monotonic()
    if tokens != int(count) - 1:
        raise RuntimeError("Expected exactly one unprocessed prompt token")
    result = vulkan.generate("split", prompt, args.max_tokens, translated, start)
    result.update(npu_prefill_tokens=tokens,
                  prefill_s=prefill_finished - start,
                  snapshot_s=available - prefill_finished,
                  translate_s=translated_at - available,
                  snapshot_bytes=snapshot.stat().st_size)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("flm", "npu-model", "vulkan-worker", "cpu-backend",
                 "vulkan-backend", "gguf"):
        parser.add_argument("--" + flag, required=True, type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--flm-worker", type=lambda value: Path(value).resolve(strict=True),
                        help="Linux preload module. Omit with an embedded FastFlowLM build.")
    parser.add_argument("--prompt", type=lambda value: Path(value).resolve(strict=True),
                        action="append", required=True)
    parser.add_argument("--expect", action="append", default=[])
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--xclbin-folder", default="Qwen3.5-4B-NPU2")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.max_tokens >= CONTEXT_LENGTH or args.timeout <= 0:
        parser.error("max-tokens or timeout is outside the supported range")
    return args


def main():
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    port = loopback_port()
    with ExitStack() as cleanup:
        channel = Path(cleanup.enter_context(tempfile.TemporaryDirectory(
            prefix="ryzen-bridge-", dir=args.work_root)))
        flm_log = cleanup.enter_context((args.log_dir / "fastflowlm.log").open("w"))
        vk_log = cleanup.enter_context((args.log_dir / "vulkan.log").open("w"))
        flm_env = {**env, "FLM_BRIDGE_DIRECTORY": str(channel)}
        if args.flm_worker:
            flm_env["LD_PRELOAD"] = str(args.flm_worker)
        flm = cleanup.enter_context(child(
            [args.flm, "serve", "--host", "127.0.0.1", "--port", str(port),
             "--model-dir", args.npu_model, "--family", "qwen3.5",
             "--xclbin-folder", args.xclbin_folder, "-c", str(CONTEXT_LENGTH),
             "--prefix-slots", "0"],
            stdout=flm_log, stderr=subprocess.STDOUT,
            env=flm_env))
        ready(flm, port, args.timeout)
        if not (channel / "attached").exists():
            raise RuntimeError("FastFlowLM loaded without the bridge export worker")
        gpu = cleanup.enter_context(child(
            [args.vulkan_worker, args.cpu_backend, args.vulkan_backend, args.gguf, "2048", "2048"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=vk_log,
            encoding="utf-8", errors="replace", env=env))
        vulkan = VulkanWorker(gpu, args.timeout)
        for i, prompt in enumerate(args.prompt):
            modes = ("gpu", "split") if i % 2 == 0 else ("split", "gpu")
            results = {}
            for mode in modes:
                result = (handoff(args, vulkan, flm, channel, prompt) if mode == "split"
                          else vulkan.generate(mode, prompt, args.max_tokens))
                result.pop("markers", None)
                result["expected_hits"] = sum(marker in result["answer"] for marker in args.expect)
                results[mode] = result
            print(json.dumps({"prompt": prompt.name, **results}, ensure_ascii=False), flush=True)
            if args.expect and results["split"]["expected_hits"] != len(args.expect):
                raise RuntimeError(f"Vulkan handoff missed an expected answer for {prompt.name}")
        gpu.stdin.write("quit\n")
        gpu.stdin.flush()
        gpu.wait(timeout=10)


if __name__ == "__main__":
    main()
