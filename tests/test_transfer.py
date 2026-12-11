"""Round-trip checks for the FastFlowLM to llama.cpp state conversion.

The reordering in ``transfer.convert`` is the part of the bridge most likely
to break silently: ``VALUE_ORDER``, ``CHANNEL_ORDER`` and the per-head
transpose produce a well-formed file whatever permutation they apply, so a
mistake there costs output quality without raising anything. These tests
build a synthetic snapshot in the layout ``src/flm_worker.cpp`` emits, run the
real converter, parse the result with the project's own ``gpu_reference``
reader and invert every reordering. No NPU, GPU or model weights involved.
"""
import struct

import numpy as np
import pytest

import transfer

# FLM2 is what a current flm_worker.cpp writes, so it is what these tests
# build. Its two header doubles are durations rather than the absolute
# timestamps FLM1 carried; the FLM1 path stays covered by
# test_bridge_regressions.test_offline_flm1_snapshot_is_still_convertible.
MAGIC = transfer.DURATION_SNAPSHOT_MAGIC
PREFILL_S = 2.25
SNAPSHOT_S = 0.75
RECURRENT_ELEMENTS = (transfer.KERNEL * transfer.CHANNELS
                      + 2 * transfer.VALUE_HEADS * transfer.HEAD_DIM**2)


def truncate_to_bf16(values):
    """The exact inverse of transfer.bf16_to_f32, which truncates rather than rounds."""
    return (values.astype("<f4").view("<u4") >> 16).astype("<u2")


def build_snapshot(path, n, seed=0):
    """Write a snapshot matching flm_worker.cpp and return the source buffers."""
    rng = np.random.default_rng(seed)
    payload = {}
    with path.open("wb") as out:
        out.write(transfer.SNAPSHOT_HEADER.pack(
            MAGIC, n, n, transfer.LAYER_COUNT, PREFILL_S, SNAPSHOT_S))
        for layer in range(transfer.LAYER_COUNT):
            if layer in transfer.ATTENTION:
                buffers = [np.empty(0, dtype="<u2"),
                           truncate_to_bf16(rng.standard_normal(n * transfer.KV_WIDTH)),
                           truncate_to_bf16(rng.standard_normal(n * transfer.KV_WIDTH))]
            else:
                # The recurrent slot packs a bf16 convolution history followed by
                # raw float32 delta-rule matrices, which transfer.py reads with
                # .view("<f4") rather than through bf16_to_f32.
                conv = truncate_to_bf16(rng.standard_normal(transfer.KERNEL * transfer.CHANNELS))
                delta = rng.standard_normal(
                    (transfer.VALUE_HEADS, transfer.HEAD_DIM, transfer.HEAD_DIM)).astype("<f4")
                buffers = [np.concatenate([conv, delta.view("<u2").ravel()]),
                           np.empty(0, dtype="<u2"), np.empty(0, dtype="<u2")]
            for buffer in buffers:
                out.write(struct.pack("<Q", len(buffer)))
                out.write(buffer.tobytes())
            payload[layer] = buffers
    return payload


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """Convert one synthetic snapshot and parse it back."""
    n = 7
    directory = tmp_path_factory.mktemp("bridge")
    snapshot, tokens_path, target = (directory / name for name in
                                     ("state.bin", "in-flight.tokens", "vulkan.bin"))
    payload = build_snapshot(snapshot, n)
    tokens = np.arange(100, 100 + n, dtype="<i4")
    tokens.tofile(tokens_path)

    assert transfer.convert(snapshot, tokens_path, target,
                            require_durations=True) == (n, PREFILL_S, SNAPSHOT_S)

    data = target.read_bytes()
    keys, values, conv, delta = transfer.gpu_reference(data, n)
    return dict(n=n, tokens=tokens, payload=payload, data=data,
                keys=keys, values=values, conv=conv, delta=delta)


def test_orders_are_permutations():
    """A dropped or duplicated index would quietly corrupt one head or channel."""
    assert sorted(transfer.VALUE_ORDER.tolist()) == list(range(transfer.VALUE_HEADS))
    assert sorted(transfer.CHANNEL_ORDER.tolist()) == list(range(transfer.CHANNELS))
    assert sorted(transfer.ATTENTION + transfer.RECURRENT) == list(range(transfer.LAYER_COUNT))


def test_header_and_cell_metadata(converted):
    n, data = converted["n"], converted["data"]
    assert struct.unpack_from("<4I", data) == (0xAF143CD8, 0, 1, n)
    meta = np.frombuffer(data, dtype="<i4", offset=16, count=n * 6).reshape(n, 6)
    assert np.array_equal(meta[:, 0], np.arange(n)), "cell positions"
    assert np.array_equal(meta[:, 1], np.ones(n)), "sequence count per cell"
    assert np.array_equal(meta[:, 4], converted["tokens"]), "token ids"


def test_kv_keeps_its_layout_and_in_range_precision(converted):
    """Attention layers pass through bf16_to_f16 with no reordering.

    Scope: values that already fit in f16. The fixture is standard normal, so
    nothing here reaches the f16 limit and nothing here is NaN -- the assert
    below pins that down rather than leaving it to luck, because a wider
    fixture would silently turn this into a test of the saturating path.
    That path, and the NaN rejection, belong to
    test_bridge_regressions.test_finite_fp16_and_releasable_snapshot.
    """
    payload = converted["payload"]
    for layer in transfer.ATTENTION:
        for slot, found in ((1, converted["keys"]), (2, converted["values"])):
            source = payload[layer][slot]
            magnitudes = np.abs(transfer.bf16_to_f32(source))
            assert (magnitudes < transfer.F16_MAX).all(), "fixture outgrew this test's scope"
            assert np.array_equal(found[layer], transfer.bf16_to_f16(source)), \
                f"layer {layer} slot {slot}"


def test_convolution_reorder_inverts(converted):
    """conv is written as c[:, CHANNEL_ORDER].T; undoing both recovers the source."""
    inverse = np.argsort(transfer.CHANNEL_ORDER)
    for layer in transfer.RECURRENT:
        source = transfer.bf16_to_f32(
            converted["payload"][layer][0][:transfer.KERNEL * transfer.CHANNELS]
        ).reshape(transfer.KERNEL, transfer.CHANNELS)
        written = converted["conv"][layer].reshape(transfer.CHANNELS, transfer.KERNEL)
        assert np.array_equal(written.T[:, inverse], source), f"layer {layer}"


def test_delta_reorder_inverts(converted):
    """delta is written as s[VALUE_ORDER].transpose(0, 2, 1)."""
    inverse = np.argsort(transfer.VALUE_ORDER)
    shape = (transfer.VALUE_HEADS, transfer.HEAD_DIM, transfer.HEAD_DIM)
    for layer in transfer.RECURRENT:
        source = converted["payload"][layer][0][
            transfer.KERNEL * transfer.CHANNELS:].view("<f4").reshape(shape)
        written = converted["delta"][layer].reshape(shape)
        assert np.array_equal(written[inverse].transpose(0, 2, 1), source), f"layer {layer}"


def test_reorders_actually_move_data(converted):
    """Guard against a permutation collapsing to the identity and hiding a regression."""
    layer = transfer.RECURRENT[0]
    shape = (transfer.VALUE_HEADS, transfer.HEAD_DIM, transfer.HEAD_DIM)
    source = converted["payload"][layer][0][
        transfer.KERNEL * transfer.CHANNELS:].view("<f4").reshape(shape)
    assert not np.array_equal(converted["delta"][layer].reshape(shape), source)
    assert not np.array_equal(transfer.CHANNEL_ORDER, np.arange(transfer.CHANNELS))


@pytest.mark.parametrize("field, value, message", [
    (0, 0x464C4D30, "magic"),
    (2, 6, "position count"),
    (3, transfer.LAYER_COUNT + 1, "layer count"),
])
def test_corrupt_header_is_rejected(tmp_path, field, value, message):
    snapshot = tmp_path / "state.bin"
    build_snapshot(snapshot, 7)
    data = bytearray(snapshot.read_bytes())
    struct.pack_into("<I", data, field * 4, value)
    snapshot.write_bytes(data)
    (tmp_path / "t.bin").write_bytes(np.arange(7, dtype="<i4").tobytes())
    with pytest.raises(ValueError):
        transfer.convert(snapshot, tmp_path / "t.bin", tmp_path / "out.bin")


def test_trailing_bytes_are_rejected(tmp_path):
    snapshot = tmp_path / "state.bin"
    build_snapshot(snapshot, 7)
    with snapshot.open("ab") as out:
        out.write(b"\0" * 8)
    (tmp_path / "t.bin").write_bytes(np.arange(7, dtype="<i4").tobytes())
    with pytest.raises(ValueError):
        transfer.convert(snapshot, tmp_path / "t.bin", tmp_path / "out.bin")


def test_token_count_mismatch_is_rejected(tmp_path):
    """The one unprocessed prompt token must line up with the exported prefix."""
    snapshot = tmp_path / "state.bin"
    build_snapshot(snapshot, 7)
    (tmp_path / "t.bin").write_bytes(np.arange(6, dtype="<i4").tobytes())
    with pytest.raises(ValueError, match="Token count"):
        transfer.convert(snapshot, tmp_path / "t.bin", tmp_path / "out.bin")


def test_truncated_layer_buffer_is_rejected(tmp_path):
    snapshot = tmp_path / "state.bin"
    build_snapshot(snapshot, 7)
    data = snapshot.read_bytes()
    snapshot.write_bytes(data[:-64])
    (tmp_path / "t.bin").write_bytes(np.arange(7, dtype="<i4").tobytes())
    with pytest.raises(ValueError):
        transfer.convert(snapshot, tmp_path / "t.bin", tmp_path / "out.bin")
