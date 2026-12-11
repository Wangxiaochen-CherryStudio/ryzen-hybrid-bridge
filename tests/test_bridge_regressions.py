import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import embed_flm
import flm_source
import run
import transfer


def write_snapshot(path, *, bad_kv=False, bad_kv_inf=False, bad_conv=False, bad_gdn=False,
                   magic=transfer.DURATION_SNAPSHOT_MAGIC):
    n = 2
    with path.open("wb") as output:
        output.write(transfer.SNAPSHOT_HEADER.pack(magic, n, n, transfer.LAYER_COUNT, 1.25, 0.5))
        for layer in range(transfer.LAYER_COUNT):
            if layer in transfer.ATTENTION:
                output.write(struct.pack("<Q", 0))
                for _ in range(2):
                    output.write(struct.pack("<Q", n * transfer.KV_WIDTH))
                    first = 0x7FC0 if bad_kv else (0x7F80 if bad_kv_inf else 0x7F7F)
                    output.write(struct.pack("<HH", first, 0xFF7F))
                    output.write(bytes(n * transfer.KV_WIDTH * 2 - 4))
            else:
                size = transfer.KERNEL * transfer.CHANNELS + 2 * transfer.VALUE_HEADS * transfer.HEAD_DIM ** 2
                output.write(struct.pack("<Q", size))
                if bad_conv and layer == 0:
                    output.write(struct.pack("<H", 0x7FC0))
                    output.seek(size * 2 - 2, io.SEEK_CUR)
                elif bad_gdn and layer == 0:
                    output.seek(transfer.KERNEL * transfer.CHANNELS * 2, io.SEEK_CUR)
                    output.write(struct.pack("<f", float("inf")))
                    output.seek(2 * transfer.VALUE_HEADS * transfer.HEAD_DIM ** 2 * 2 - 4, io.SEEK_CUR)
                else:
                    output.seek(size * 2, io.SEEK_CUR)
                output.write(struct.pack("<QQ", 0, 0))
    return n


class TransferTests(unittest.TestCase):
    def test_finite_fp16_and_releasable_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot, tokens, target = (root / name for name in ("state.bin", "tokens", "vulkan.bin"))
            n = write_snapshot(snapshot)
            tokens.write_bytes(struct.pack("<ii", 11, 22))
            self.assertEqual(transfer.convert(snapshot, tokens, target, require_durations=True), (n, 1.25, 0.5))
            snapshot.unlink()
            with transfer.mapped_file(target) as data:
                keys, values, _, _ = transfer.gpu_reference(data, n)
            for layer in transfer.ATTENTION:
                for tensor in (keys[layer], values[layer]):
                    np.testing.assert_array_equal(tensor[:2], [65504.0, -65504.0])
                    self.assertTrue(np.isfinite(tensor).all())
            target.unlink()

    def test_conversion_error_releases_map_with_traceback_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot, tokens, target = (root / name for name in ("state.bin", "tokens", "vulkan.bin"))
            write_snapshot(snapshot, bad_kv=True)
            tokens.write_bytes(struct.pack("<ii", 11, 22))
            try:
                transfer.convert(snapshot, tokens, target)
            except ValueError as error:
                self.assertIn("contains NaN", str(error))
                snapshot.unlink()
                target.unlink()
            else:
                self.fail("NaN reached the FP16 checkpoint")

    def test_non_finite_inf_and_recurrent_states_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokens = root / "tokens"
            tokens.write_bytes(struct.pack("<ii", 11, 22))
            for idx, flag in enumerate(("bad_kv_inf", "bad_conv", "bad_gdn")):
                snapshot = root / f"state-{idx}.bin"
                target = root / f"out-{idx}.bin"
                write_snapshot(snapshot, **{flag: True})
                with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                    transfer.convert(snapshot, tokens, target)

    def test_offline_flm1_snapshot_is_still_convertible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot, tokens, target = (root / name for name in ("state.bin", "tokens", "vulkan.bin"))
            n = write_snapshot(snapshot, magic=transfer.LEGACY_SNAPSHOT_MAGIC)
            tokens.write_bytes(struct.pack("<ii", 11, 22))
            with self.assertRaisesRegex(ValueError, "rebuilt to export durations"):
                transfer.convert(snapshot, tokens, target, require_durations=True)
            self.assertEqual(transfer.convert(snapshot, tokens, target), (n, 1.25, 0.5))


class ProtocolTests(unittest.TestCase):
    def test_ttft_uses_time_at_first_notification(self):
        class Process:
            stdin = io.StringIO()
            stdout = io.StringIO('READY\nFIRST\nANSWER hello\nRESULT {"generated": 1}\n')

        with patch.object(run.time, "perf_counter", side_effect=[100, 101.5, 200, 201]):
            worker = run.VulkanWorker(Process(), 1)
            result = worker.generate("split", "-", 1, "state.bin", start=100)
        self.assertEqual(result["ttft_s"], 1.5)
        self.assertEqual(result["answer"], "hello")

    def test_late_state_cannot_complete_next_request_with_same_token_count(self):
        with tempfile.TemporaryDirectory() as directory:
            channel = Path(directory)
            prompt = channel / "prompt.txt"
            requests = []
            process = SimpleNamespace(poll=lambda: None)
            options = SimpleNamespace(timeout=0, max_tokens=10)

            def request(action, _prompt, tokens_file, _prefix):
                current = tokens_file.parent
                requests.append(current)
                if len(requests) == 2:
                    (requests[0] / "state.bin").write_bytes(b"late first snapshot")
                    (current / "state.bin").write_bytes(b"correct second snapshot")
                return "3", "", None

            def convert(snapshot, tokens_file, target, *, require_durations):
                self.assertTrue(require_durations)
                self.assertEqual(snapshot.read_bytes(), b"correct second snapshot")
                self.assertEqual(snapshot.parent, tokens_file.parent)
                self.assertEqual(snapshot.parent, target.parent)
                return 2, 1.0, 0.5

            worker = SimpleNamespace(request=request, generate=lambda *_: {})
            with patch.object(run, "convert", side_effect=convert):
                with self.assertRaises(TimeoutError):
                    run.handoff(options, worker, process, channel, prompt)
                result = run.handoff(options, worker, process, channel, prompt)

            self.assertNotEqual(requests[0], requests[1])
            self.assertEqual(result["npu_prefill_tokens"], 2)
            self.assertTrue((requests[0] / "state.bin").is_file())
            self.assertFalse(requests[1].exists())

    def test_direct_handoff_and_short_prompt_bypass(self):
        self.assertEqual(run.parse_tokens_reply("7383"), (7383, 7382))
        self.assertEqual(run.parse_tokens_reply("7383 7168"), (7383, 7168))
        with tempfile.TemporaryDirectory() as directory:
            channel = Path(directory)
            prompt = channel / "prompt.txt"
            process = SimpleNamespace(poll=lambda: None)

            seen_requests = []

            def direct_request(action, _prompt, tokens_file, _prefix, *extra):
                self.assertEqual(extra, (256, 0))
                req = tokens_file.parent
                seen_requests.append(req)
                (req / "vulkan.bin").write_bytes(b"direct-ckpt")
                (req / "meta.json").write_text(json.dumps({
                    "npu_prefill_tokens": 7168,
                    "prefill_s": 4.3,
                    "snapshot_s": 0.06,
                    "checkpoint_bytes": 11,
                }), encoding="utf-8")
                return "7383 7168", "", None

            worker = SimpleNamespace(
                request=direct_request,
                generate=lambda mode, _p, _m, state, _s: {"mode": mode, "state": str(state)},
            )
            options = SimpleNamespace(timeout=1, max_tokens=10, transfer="direct", max_gpu_tail=256, min_bridge_tokens=0)
            result = run.handoff(options, worker, process, channel, prompt)
            self.assertEqual(result["npu_prefill_tokens"], 7168)
            self.assertEqual(result["translate_s"], 0.0)
            self.assertEqual(result["snapshot_bytes"], 11)
            self.assertFalse(seen_requests[0].exists())

            bypass_calls = []
            worker_bypass = SimpleNamespace(
                request=lambda *_a: ("100 0", "", None),
                generate=lambda mode, p, _m, **kw: bypass_calls.append((mode, p, kw)) or {"mode": mode},
            )
            options_bypass = SimpleNamespace(timeout=1, max_tokens=10, transfer="direct", max_gpu_tail=256, min_bridge_tokens=256)
            res_bypass = run.handoff(options_bypass, worker_bypass, process, channel, prompt)
            self.assertTrue(res_bypass["bypassed"])
            self.assertEqual(bypass_calls[0][0], "gpu")
            self.assertEqual(bypass_calls[0][1], "-")

    def test_direct_handoff_surfaces_enospc_and_recovers_next_request(self):
        with tempfile.TemporaryDirectory() as directory:
            channel = Path(directory)
            prompt = channel / "prompt.txt"
            process = SimpleNamespace(poll=lambda: None)
            requests = []

            def direct_request(action, _prompt, tokens_file, _prefix, *extra):
                req = tokens_file.parent
                requests.append(req)
                if len(requests) == 1:
                    (req / "error").write_text(
                        "FastFlowLM failed to export the state: could not allocate direct checkpoint: "
                        "No space left on device (ENOSPC). See fastflowlm.log.",
                        encoding="utf-8",
                    )
                    return "7383 7168", "", None
                (req / "vulkan.bin").write_bytes(b"direct-ckpt")
                (req / "meta.json").write_text(json.dumps({
                    "npu_prefill_tokens": 512,
                    "prefill_s": 0.4,
                    "snapshot_s": 0.02,
                    "checkpoint_bytes": 11,
                }), encoding="utf-8")
                return "600 512", "", None

            worker = SimpleNamespace(
                request=direct_request,
                generate=lambda mode, _p, _m, state, _s: {"mode": mode, "state": str(state)},
            )
            options = SimpleNamespace(timeout=1, max_tokens=10, transfer="direct", max_gpu_tail=256, min_bridge_tokens=0)
            with self.assertRaisesRegex(RuntimeError, "ENOSPC"):
                run.handoff(options, worker, process, channel, prompt)
            self.assertFalse(requests[0].exists())

            recovered = run.handoff(options, worker, process, channel, prompt)
            self.assertEqual(recovered["npu_prefill_tokens"], 512)
            self.assertFalse(requests[1].exists())

    def test_embed_preserves_utf8_and_writes_lf(self):
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory)
            source = checkout / "src/common/AutoModel/modeling_qwen3_5vl.cpp"
            source.parent.mkdir(parents=True)
            source.write_bytes((
                '#include "oga/oga_vision.hpp"\r\n'
                '// 预填 — UTF-8\r\n'
                '    this->_prefix_attach(this->lm_engine, api, kImageSoftTokenId);\r\n'
            ).encode("utf-8"))
            # The pin check moved into flm_source, so stub the revision lookup
            # there. A bare temp directory is not a git checkout, which now only
            # warns, but pinning it keeps this test on the matching-revision
            # path rather than the unverifiable one.
            with patch.object(flm_source, "revision", return_value=flm_source.REVISION), \
                 patch.object(sys, "argv", ["embed_flm.py", str(checkout)]), \
                 patch("builtins.print"):
                embed_flm.main()
            self.assertIn("// 预填 — UTF-8", source.read_text(encoding="utf-8"))
            for path in (source, source.with_name("ryzen_bridge_worker.inc")):
                self.assertNotIn(b"\r\n", path.read_bytes())


if __name__ == "__main__":
    unittest.main()
