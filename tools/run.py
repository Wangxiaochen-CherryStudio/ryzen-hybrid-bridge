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
                except (OSError, RuntimeError, TimeoutError):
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


def parse_tokens_reply(reply):
    parts = reply.split()
    total = int(parts[0])
    npu_tokens = int(parts[1]) if len(parts) > 1 else total - 1
    return total, npu_tokens


def handoff(args, vulkan, flm, channel, prompt):
    transfer_mode = getattr(args, "transfer", "python")
    max_gpu_tail = getattr(args, "max_gpu_tail", 0)
    min_bridge_tokens = getattr(args, "min_bridge_tokens", 0)
    request = Path(tempfile.mkdtemp(prefix="request-", dir=channel))
    timed_out = False
    try:
        snapshot, token_ids, translated = (
            request / name for name in ("state.bin", "in-flight.tokens", "vulkan.bin")
        )
        start = time.perf_counter()
        extra = (max_gpu_tail, min_bridge_tokens) if (transfer_mode != "python" or max_gpu_tail or min_bridge_tokens) else ()
        count, _, _ = vulkan.request("tokens", prompt, request / "request.tokens", "TOKENS ", *extra)
        total_tokens, npu_tokens = parse_tokens_reply(count)
        if npu_tokens == 0:
            result = vulkan.generate("gpu", "-", args.max_tokens, start=start)
            result.update(npu_prefill_tokens=0, prefill_s=0.0, snapshot_s=0.0,
                          translate_s=0.0, snapshot_bytes=0, bypassed=True)
            return result
        if transfer_mode == "direct":
            wait_for_file(flm, translated, args.timeout)
            meta = json.loads((request / "meta.json").read_text(encoding="utf-8"))
            if meta["npu_prefill_tokens"] != npu_tokens:
                raise RuntimeError("Expected matching NPU prefix token count")
            result = vulkan.generate("split", "-", args.max_tokens, translated, start)
            result.update(npu_prefill_tokens=npu_tokens,
                          prefill_s=meta["prefill_s"],
                          snapshot_s=meta["snapshot_s"],
                          translate_s=0.0,
                          snapshot_bytes=meta["checkpoint_bytes"])
            return result
        wait_for_file(flm, snapshot, args.timeout)
        translate_start = time.perf_counter()
        tokens, prefill_s, snapshot_s = convert(snapshot, token_ids, translated, require_durations=True)
        translate_s = time.perf_counter() - translate_start
        if tokens != npu_tokens or (not extra and tokens != total_tokens - 1):
            raise RuntimeError("Expected matching NPU prefix token count")
        result = vulkan.generate("split", "-", args.max_tokens, translated, start)
        result.update(npu_prefill_tokens=tokens,
                      prefill_s=prefill_s,
                      snapshot_s=snapshot_s,
                      translate_s=translate_s,
                      snapshot_bytes=snapshot.stat().st_size)
        return result
    except TimeoutError:
        timed_out = True
        raise
    finally:
        if not timed_out:
            shutil.rmtree(request, ignore_errors=True)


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
    parser.add_argument("--mode", choices=("both", "split", "gpu"), default="both")
    parser.add_argument("--transfer", choices=("direct", "python"), default="direct",
                        help="direct writes llama_state_seq directly in C++; python uses FLM2 + transfer.py.")
    parser.add_argument("--kv-type", choices=("f16", "bf16"), default="f16")
    parser.add_argument("--max-gpu-tail", type=int, default=256,
                        help="Align NPU prefill down to 512 when remainder <= max-gpu-tail; 0 disables.")
    parser.add_argument("--min-bridge-tokens", type=int, default=0,
                        help="Bypass NPU when total tokens < threshold; 0 disables.")
    parser.add_argument("--batch", type=int, default=2048,
                        help="Vulkan n_batch. Used for pure-Vulkan prefill and aligned tail prefill.")
    parser.add_argument("--ubatch", type=int, default=2048, help="Vulkan n_ubatch.")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.max_tokens >= CONTEXT_LENGTH or args.timeout <= 0:
        parser.error("max-tokens or timeout is outside the supported range")
    if not 1 <= args.ubatch <= args.batch <= CONTEXT_LENGTH:
        parser.error("batch and ubatch must satisfy 1 <= ubatch <= batch <= context length")
    if not 0 <= args.max_gpu_tail <= 512:
        parser.error("max-gpu-tail must be between 0 and 512")
    if args.min_bridge_tokens < 0:
        parser.error("min-bridge-tokens must be non-negative")
    if args.kv_type == "bf16" and args.transfer != "direct":
        parser.error("--kv-type bf16 requires --transfer direct")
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
        vk_log = cleanup.enter_context((args.log_dir / "vulkan.log").open("wb"))
        # The process logs above stay binary: they carry a child process's raw
        # output, whatever encoding it chose. results.jsonl is ours, so it is text.
        results_log = cleanup.enter_context(
            (args.log_dir / "results.jsonl").open("w", encoding="utf-8", newline="\n"))
        results_log.write(json.dumps({"arguments": {name: jsonable(value) for name, value
                                                    in sorted(vars(args).items())}},
                                     ensure_ascii=False) + "\n")
        flm = None
        if args.mode != "gpu":
            flm_log = cleanup.enter_context((args.log_dir / "fastflowlm.log").open("wb"))
            bridge_format = "flm2" if args.transfer == "python" else f"vulkan-{args.kv_type}"
            flm_env = {**env, "FLM_BRIDGE_DIRECTORY": str(channel), "FLM_BRIDGE_FORMAT": bridge_format}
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
             str(args.batch), str(args.ubatch), args.kv_type],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=vk_log,
            encoding="utf-8", errors="replace", env=env))
        vulkan = VulkanWorker(gpu, args.timeout)
        for i, prompt in enumerate(args.prompt):
            if args.mode == "both":
                modes = ("gpu", "split") if i % 2 == 0 else ("split", "gpu")
            else:
                modes = (args.mode,)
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
