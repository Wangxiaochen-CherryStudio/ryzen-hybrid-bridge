from contextlib import contextmanager
import mmap
from pathlib import Path
import struct
import sys

import numpy as np

KERNEL = 3
CHANNELS = 8192
HEAD_DIM = 128
VALUE_HEADS = 32
KV_WIDTH = 1024
LAYER_COUNT = 32
ATTENTION = tuple(range(3, LAYER_COUNT, 4))
RECURRENT = tuple(i for i in range(LAYER_COUNT) if i not in ATTENTION)
VALUE_ORDER = np.arange(VALUE_HEADS).reshape(16, 2).T.ravel()
CHANNEL_ORDER = np.r_[np.arange(4096), (4096 + VALUE_ORDER[:, None] * HEAD_DIM + np.arange(HEAD_DIM)).ravel()]
SNAPSHOT_HEADER = struct.Struct("<4I2d")
LEGACY_SNAPSHOT_MAGIC = 0x464C4D31
DURATION_SNAPSHOT_MAGIC = 0x464C4D32
F16_MAX = np.finfo(np.float16).max


def bf16_to_f32(data):
    return (data.astype(np.uint32) << 16).view(np.float32)


@contextmanager
def mapped_file(path):
    with Path(path).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        yield data


def bf16_to_f16(data):
    values = bf16_to_f32(data)
    if not np.isfinite(values).all():
        raise ValueError("FastFlowLM attention cache contains NaN or Inf")
    np.clip(values, -F16_MAX, F16_MAX, out=values)
    return values.astype("<f2")


def read_flm_layout(data, *, require_durations=False):
    magic, n, positions, layers, time_a, time_b = SNAPSHOT_HEADER.unpack_from(data)
    if magic == LEGACY_SNAPSHOT_MAGIC and require_durations:
        raise ValueError("FastFlowLM worker must be rebuilt to export durations")
    if magic not in (LEGACY_SNAPSHOT_MAGIC, DURATION_SNAPSHOT_MAGIC) or positions != n or layers != LAYER_COUNT:
        raise ValueError("Unexpected FastFlowLM text snapshot")
    offset = SNAPSHOT_HEADER.size
    buffers = []
    for layer in range(layers):
        expected = (0, n * KV_WIDTH, n * KV_WIDTH) if layer in ATTENTION else (
            KERNEL * CHANNELS + 2 * VALUE_HEADS * HEAD_DIM**2, 0, 0)
        row = []
        for size in expected:
            count, = struct.unpack_from("<Q", data, offset)
            offset += 8
            end = offset + count * 2
            if count != size or end > len(data):
                raise ValueError(f"Unexpected layout in layer {layer}")
            row.append(slice(offset, end))
            offset = end
        buffers.append(row)
    if offset != len(data):
        raise ValueError("Unexpected data after FastFlowLM layer buffers")
    return n, time_a, time_b, buffers


def read_flm(data):
    n, time_a, time_b, layout = read_flm_layout(data)
    return n, time_a, time_b, [[np.frombuffer(data[region], dtype="<u2") for region in layer] for layer in layout]


def gpu_reference(data, n):
    if struct.unpack_from("<4I", data) != (0xAF143CD8, 0, 1, n):
        raise ValueError("Unexpected llama.cpp checkpoint")
    offset = 16 + n * 24
    if struct.unpack_from("<4I", data, offset) != (0, len(ATTENTION), 0, 0):
        raise ValueError("Unexpected Vulkan KV header")
    offset += 16
    groups = []
    for layers, dtype, elements, count in [
        (ATTENTION, "<f2", KV_WIDTH, n),
        (ATTENTION, "<f2", KV_WIDTH, n),
        (RECURRENT, "<f4", CHANNELS * KERNEL, 1),
        (RECURRENT, "<f4", VALUE_HEADS * HEAD_DIM**2, 1),
    ]:
        if len(groups) == 2:
            if struct.unpack_from("<5I", data, offset) != (1, n - 1, 0, 0, LAYER_COUNT):
                raise ValueError("Unexpected Vulkan recurrent header")
            offset += 20
        found = {}
        for layer in layers:
            itemsize = np.dtype(dtype).itemsize
            if struct.unpack_from("<iQ", data, offset) != (1 if itemsize == 2 else 0, elements * itemsize):
                raise ValueError("Unexpected GPU row format")
            offset += 12
            end = offset + elements * itemsize * count
            found[layer] = np.frombuffer(data[offset:end], dtype=dtype, count=elements * count)
            offset = end
        groups.append(found)
    if offset != len(data):
        raise ValueError("Unparsed bytes in GPU state")
    return groups


def diagnose(npu, reference, n):
    keys, values, conv, delta = reference
    def cos(a, b):
        a = a.astype("float32", copy=False).ravel()
        b = b.astype("float32", copy=False).ravel()
        return round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), 4)
    for layer in (0, 1, 2, 4):
        r = npu[layer][0]
        c = bf16_to_f32(r[:KERNEL * CHANNELS]).reshape(KERNEL, CHANNELS)
        s = r[KERNEL * CHANNELS:].view("<f4").reshape(VALUE_HEADS, HEAD_DIM, HEAD_DIM)
        cv = []
        for history in (c, c[::-1]):
            for reordered in (history, history[:, CHANNEL_ORDER]):
                cv.append(cos(conv[layer], reordered.T))
        ss = [cos(delta[layer], x) for x in (s, s.transpose(0, 2, 1), s[VALUE_ORDER], s[VALUE_ORDER].transpose(0, 2, 1))]
        print("layer", layer, "conv 0/reorder/reverse/both", cv, "delta 0/T/reorder/both", ss)
    for layer in (3, 7, 15, 31):
        for kind, arr in (("K", keys[layer]), ("V", values[layer])):
            f = bf16_to_f32(npu[layer][1 if kind == "K" else 2]).reshape(n, 4, 256)
            v = arr.reshape(n, 4, 256)
            stats = [cos(a, b) for a, b in ((f[0], v[0]), (f[-1], v[-1]), (f[1:30, :, :64], v[1:30, :, :64]), (f[1:30, :, 64:], v[1:30, :, 64:]))]
            print("layer", layer, kind, "first/last/rope/plain", stats)


def convert(npu_path, tokens_path, target, *, require_durations=False):
    """Write a Vulkan checkpoint and return the token count and two timing fields.

    FLM2 stores local prefill and snapshot durations. Offline FLM1 conversion
    preserves its original timestamps for callers inspecting older snapshots.
    """
    with mapped_file(npu_path) as data:
        n, time_a, time_b, layout = read_flm_layout(data, require_durations=require_durations)
        write_checkpoint(data, layout, n, tokens_path, target)
    return n, time_a, time_b


def write_array(out, array):
    """Append `array` to `out` in C order.

    ndarray.tofile() falls back to one fwrite per element when the array is
    not C-contiguous. Both recurrent payloads end up that way: the gather on
    CHANNEL_ORDER or VALUE_ORDER does copy, but the transpose that follows it
    only relabels the strides, so what reaches tofile() is laid out the wrong
    way round. Materialising the copy first turns ~12.6M single-element writes
    into one memcpy and one write.
    """
    out.write(np.ascontiguousarray(array))


def write_checkpoint(data, layout, n, tokens_path, target):
    # Read one tensor at a time. NumPy views own a bytes slice, so a conversion
    # error can retain the view in a traceback without locking the snapshot.
    def words(layer, kind):
        return np.frombuffer(data[layout[layer][kind]], dtype="<u2")

    tokens = np.fromfile(tokens_path, dtype="<i4")
    if len(tokens) != n:
        raise ValueError("Token count does not match FastFlowLM's prefix")
    meta = np.zeros((n, 6), dtype="<i4")
    meta[:, 0] = meta[:, 2] = meta[:, 3] = np.arange(n)
    meta[:, 1] = 1
    meta[:, 4] = tokens
    target = Path(target)
    with target.open("wb") as out:
        out.write(struct.pack("<4I", 0xAF143CD8, 0, 1, n))
        meta.tofile(out)
        out.write(struct.pack("<4I", 0, len(ATTENTION), 0, 0))
        for kind in (1, 2):
            for layer in ATTENTION:
                out.write(struct.pack("<iQ", 1, KV_WIDTH * 2))
                bf16_to_f16(words(layer, kind)).tofile(out)
        out.write(struct.pack("<5I", 1, n - 1, 0, 0, LAYER_COUNT))
        for layer in RECURRENT:
            out.write(struct.pack("<iQ", 0, KERNEL * CHANNELS * 4))
            c = bf16_to_f32(words(layer, 0)[:KERNEL * CHANNELS]).reshape(KERNEL, CHANNELS)
            if not np.isfinite(c).all():
                raise ValueError("FastFlowLM conv state contains NaN or Inf")
            write_array(out, c[:, CHANNEL_ORDER].T)
        for layer in RECURRENT:
            out.write(struct.pack("<iQ", 0, VALUE_HEADS * HEAD_DIM**2 * 4))
            s = words(layer, 0)[KERNEL * CHANNELS:].view("<f4").reshape(VALUE_HEADS, HEAD_DIM, HEAD_DIM)
            if not np.isfinite(s).all():
                raise ValueError("FastFlowLM GDN state contains NaN or Inf")
            write_array(out, s[VALUE_ORDER].transpose(0, 2, 1))


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        with mapped_file(sys.argv[2]) as npu, mapped_file(sys.argv[3]) as gpu:
            n, _, _, snapshots = read_flm(npu)
            diagnose(snapshots, gpu_reference(gpu, n), n)
    else:
        convert(*sys.argv[1:4])
