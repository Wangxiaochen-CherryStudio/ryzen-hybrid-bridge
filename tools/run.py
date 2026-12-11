"""Run the FastFlowLM-to-Vulkan bridge and a matching pure-Vulkan baseline."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time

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


def wait_for_file(process, path, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        error = path.parent / "error"
        if error.is_file():
            raise RuntimeError(error.read_text(encoding="utf-8"))
        if process.poll() is not None:
            raise RuntimeError(f"FastFlowLM exited while waiting for {path.name}. See fastflowlm.log.")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for FastFlowLM {path.name}")
        time.sleep(0.003)


@contextmanager
def bridge_child(command, channel, **options):
    with child(command, **options) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                try:
                    (channel / "quit").touch()
                    wait_for_file(process, channel / "stopped", 5)
                except (OSError, RuntimeError):
                    # If a kernel is stuck, bypass process teardown while it still owns the engine.
                    if process.poll() is None:
                        process.kill()
                        process.wait()


class VulkanWorker:
    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self.output = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.wait_for("READY")

    def _read(self):
        for line in self.process.stdout:
            self.output.put((line.rstrip("\r\n"), time.perf_counter()))
        self.output.put((None, None))

    def wait_for(self, prefix):
        answer = ""
        first = None
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line, received = self.output.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as error:
                raise TimeoutError(f"Timed out waiting for Vulkan {prefix}") from error
            if line is None:
                raise RuntimeError(f"Vulkan worker exited while waiting for {prefix}")
            if line == "FIRST":
                first = received
            if line.startswith("ANSWER "):
                answer = line[7:]
            if line.startswith(prefix):
                return line[len(prefix):], answer, first

    def request(self, action, prompt, state, prefix, *extra):
        quoted = (json.dumps(str(path), ensure_ascii=False) for path in (prompt, state))
        line = " ".join((action, *quoted, *(str(value) for value in extra)))
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        return self.wait_for(prefix)

    def generate(self, mode, prompt, output, state="-", start=None):
        if start is None:
            start = time.perf_counter()
        metrics, answer, first = self.request(mode, prompt, state, "RESULT ", output)
        result = json.loads(metrics)
        if result["generated"] and first is None:
            raise RuntimeError("Vulkan worker must be rebuilt to report the first token")
        return {**result, "ttft_s": first - start if first is not None else None, "answer": answer}


def handoff(args, vulkan, flm, channel, prompt):
    request = Path(tempfile.mkdtemp(prefix="request-", dir=channel))
    snapshot, token_ids, translated = (
        request / name for name in ("state.bin", "in-flight.tokens", "vulkan.bin")
    )
    start = time.perf_counter()
    count, _, _ = vulkan.request("tokens", prompt, request / "request.tokens", "TOKENS ")
    wait_for_file(flm, snapshot, args.timeout)
    translate_start = time.perf_counter()
    tokens, prefill_s, snapshot_s = convert(snapshot, token_ids, translated, require_durations=True)
    translate_s = time.perf_counter() - translate_start
    if tokens != int(count) - 1:
        raise RuntimeError("Expected exactly one unprocessed prompt token")
    result = vulkan.generate("split", "-", args.max_tokens, translated, start)
    result.update(npu_prefill_tokens=tokens,
                  prefill_s=prefill_s,
                  snapshot_s=snapshot_s,
                  translate_s=translate_s,
                  snapshot_bytes=snapshot.stat().st_size)
    shutil.rmtree(request)
    return result


def jsonable(value):
    """Paths and the like become strings; numbers stay numbers."""
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    return value if isinstance(value, (bool, int, float, str, type(None))) else str(value)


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
    parser.add_argument("--batch", type=int, default=2048,
                        help="Vulkan n_batch. Only the pure-Vulkan baseline prefills in bulk.")
    parser.add_argument("--ubatch", type=int, default=2048, help="Vulkan n_ubatch.")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.max_tokens >= CONTEXT_LENGTH or args.timeout <= 0:
        parser.error("max-tokens or timeout is outside the supported range")
    if not 1 <= args.ubatch <= args.batch <= CONTEXT_LENGTH:
        parser.error("batch and ubatch must satisfy 1 <= ubatch <= batch <= context length")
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
        flm_log = cleanup.enter_context((args.log_dir / "fastflowlm.log").open("wb"))
        vk_log = cleanup.enter_context((args.log_dir / "vulkan.log").open("wb"))
        # The two logs above stay binary: they carry a child process's raw
        # output, whatever encoding it chose. This one is ours, so it is text.
        # The comparison is the point of the run, and leaving it only on stdout
        # means a run is not reproducible from its own log directory.
        results_log = cleanup.enter_context(
            (args.log_dir / "results.jsonl").open("w", encoding="utf-8", newline="\n"))
        results_log.write(json.dumps({"arguments": {name: jsonable(value) for name, value
                                                    in sorted(vars(args).items())}},
                                     ensure_ascii=False) + "\n")
        flm_env = {**env, "FLM_BRIDGE_DIRECTORY": str(channel)}
        if args.flm_worker:
            flm_env["LD_PRELOAD"] = str(args.flm_worker)
        flm = cleanup.enter_context(bridge_child(
            [args.flm, "serve", "--host", "127.0.0.1", "--port", str(port),
             "--model-dir", args.npu_model, "--family", "qwen3.5",
             "--xclbin-folder", args.xclbin_folder, "-c", str(CONTEXT_LENGTH),
             "--prefix-slots", "0"],
            channel, stdout=flm_log, stderr=subprocess.STDOUT,
            env=flm_env))
        attached = channel / "attached"
        wait_for_file(flm, attached, args.timeout)
        if attached.read_text(encoding="utf-8") != "2":
            raise RuntimeError("FastFlowLM bridge worker must be rebuilt to use the new protocol")
        gpu = cleanup.enter_context(child(
            [args.vulkan_worker, args.cpu_backend, args.vulkan_backend, args.gguf,
             str(args.batch), str(args.ubatch)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=vk_log,
            encoding="utf-8", errors="replace", env=env))
        vulkan = VulkanWorker(gpu, args.timeout)
        for i, prompt in enumerate(args.prompt):
            modes = ("gpu", "split") if i % 2 == 0 else ("split", "gpu")
            results = {}
            for mode in modes:
                result = (handoff(args, vulkan, flm, channel, prompt) if mode == "split"
                          else vulkan.generate(mode, prompt, args.max_tokens))
                result["expected_hits"] = sum(marker in result["answer"] for marker in args.expect)
                results[mode] = result
            line = json.dumps({"prompt": prompt.name, **results}, ensure_ascii=False)
            print(line, flush=True)
            results_log.write(line + "\n")
            results_log.flush()
            # The pure-Vulkan run is the control. Timings from a control that
            # could not answer the prompt say nothing about the handoff, so
            # hold both runs to the same bar rather than only the bridged one.
            for mode in modes:
                if args.expect and results[mode]["expected_hits"] != len(args.expect):
                    raise RuntimeError(
                        f"The {mode} run missed an expected answer for {prompt.name}"
                        + (" (the pure-Vulkan control is broken, so the comparison is void)"
                           if mode == "gpu" else ""))
        gpu.stdin.write("quit\n")
        gpu.stdin.flush()
        gpu.wait(timeout=10)


if __name__ == "__main__":
    main()
