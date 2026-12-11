import io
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


def write_snapshot(path, *, bad_kv=False, magic=transfer.DURATION_SNAPSHOT_MAGIC):
    n = 2
    with path.open("wb") as output:
        output.write(transfer.SNAPSHOT_HEADER.pack(magic, n, n, transfer.LAYER_COUNT, 1.25, 0.5))
        for layer in range(transfer.LAYER_COUNT):
            if layer in transfer.ATTENTION:
                output.write(struct.pack("<Q", 0))
                for _ in range(2):
                    output.write(struct.pack("<Q", n * transfer.KV_WIDTH))
                    first = 0x7FC0 if bad_kv else 0x7F7F
                    output.write(struct.pack("<HH", first, 0xFF7F))
                    output.write(bytes(n * transfer.KV_WIDTH * 2 - 4))
            else:
                size = transfer.KERNEL * transfer.CHANNELS + 2 * transfer.VALUE_HEADS * transfer.HEAD_DIM ** 2
                output.write(struct.pack("<Q", size))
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
