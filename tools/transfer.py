import mmap
from pathlib import Path
import struct
import sys
import time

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


def bf16_to_f32(data):
    return (data.astype(np.uint32) << 16).view(np.float32)


def read_flm(data):
    magic, n, positions, layers, start, prefill_finished = struct.unpack_from("<4I2d", data)
    if magic != 0x464C4D31 or positions != n or layers != LAYER_COUNT:
        raise ValueError("Unexpected FastFlowLM text snapshot")
    offset = 32
    buffers = []
    for layer in range(layers):
        row = []
        for _ in range(3):
            count, = struct.unpack_from("<Q", data, offset)
            offset += 8
            row.append(np.frombuffer(data, dtype="<u2", offset=offset, count=count))
            offset += count * 2
        expected = (0, n * KV_WIDTH, n * KV_WIDTH) if layer in ATTENTION else (
            KERNEL * CHANNELS + 2 * VALUE_HEADS * HEAD_DIM**2, 0, 0)
        if tuple(len(x) for x in row) != expected:
            raise ValueError(f"Unexpected layout in layer {layer}")
        buffers.append(row)
    if offset != len(data):
        raise ValueError("Unexpected data after FastFlowLM layer buffers")
    return n, start, prefill_finished, buffers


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
            found[layer] = np.frombuffer(data, dtype=dtype, offset=offset, count=elements * count)
            offset += elements * itemsize * count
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


def convert(npu_path, tokens_path, target):
    with Path(npu_path).open("rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    n, start, prefill_finished, buffers = read_flm(data)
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
                bf16_to_f32(buffers[layer][kind]).astype("<f2").tofile(out)
        out.write(struct.pack("<5I", 1, n - 1, 0, 0, LAYER_COUNT))
        for layer in RECURRENT:
            out.write(struct.pack("<iQ", 0, KERNEL * CHANNELS * 4))
            c = bf16_to_f32(buffers[layer][0][:KERNEL * CHANNELS]).reshape(KERNEL, CHANNELS)
            c[:, CHANNEL_ORDER].T.tofile(out)
        for layer in RECURRENT:
            out.write(struct.pack("<iQ", 0, VALUE_HEADS * HEAD_DIM**2 * 4))
            s = buffers[layer][0][KERNEL * CHANNELS:].view("<f4").reshape(VALUE_HEADS, HEAD_DIM, HEAD_DIM)
            s[VALUE_ORDER].transpose(0, 2, 1).tofile(out)
    return n, start, prefill_finished


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        with open(sys.argv[2], "rb") as npu, open(sys.argv[3], "rb") as gpu:
            n, _, _, snapshots = read_flm(mmap.mmap(npu.fileno(), 0, access=mmap.ACCESS_READ))
            diagnose(snapshots, gpu_reference(mmap.mmap(gpu.fileno(), 0, access=mmap.ACCESS_READ), n), n)
    else:
        convert(*sys.argv[1:4])
