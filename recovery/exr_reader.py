import struct
import zlib

import numpy as np

# The harness's offset basis, not the standard FNV-1a one.
FNV_BASIS_HARNESS = 1469598103934665603
FNV_PRIME = 1099511628211


def fnv1a64_harness(b: bytes) -> str:
    h = FNV_BASIS_HARNESS
    mask = (1 << 64) - 1
    for x in b:
        h ^= x
        h = (h * FNV_PRIME) & mask
    return "%016x" % h


def _cstr(buf, pos):
    end = buf.index(b"\0", pos)
    return buf[pos:end].decode("latin-1"), end + 1


def read_exr(path):
    buf = open(path, "rb").read()
    magic, ver = struct.unpack_from("<iI", buf, 0)
    assert magic == 20000630, "not an EXR"
    assert (ver & 0xff) == 2 and (ver >> 8) == 0, "unsupported EXR version/flags 0x%x" % ver
    pos = 8
    attrs = {}
    while True:
        name, pos = _cstr(buf, pos)
        if name == "":
            break
        typ, pos = _cstr(buf, pos)
        size = struct.unpack_from("<i", buf, pos)[0]; pos += 4
        attrs[name] = (typ, buf[pos:pos + size]); pos += size
    chl = attrs["channels"][1]; p = 0; channels = []
    while chl[p] != 0:
        cname, p = _cstr(chl, p)
        ptype, plin, xs, ys = struct.unpack_from("<iBxxxii", chl, p); p += 16
        assert xs == 1 and ys == 1, "subsampling unsupported"
        channels.append((cname, ptype))
    comp = attrs["compression"][1][0]
    assert comp in (0, 3), "only NO/ZIP compression supported, got %d" % comp
    xmin, ymin, xmax, ymax = struct.unpack_from("<iiii", attrs["dataWindow"][1])
    w, h = xmax - xmin + 1, ymax - ymin + 1
    lines_per_chunk = 16 if comp == 3 else 1
    nchunks = (h + lines_per_chunk - 1) // lines_per_chunk
    offsets = struct.unpack_from("<%dQ" % nchunks, buf, pos)
    bpp = {1: 2, 2: 4, 0: 4}
    dt = {1: np.float16, 2: np.float32, 0: np.uint32}
    out = {c: np.empty((h, w), dtype=np.float32) for c, _ in channels}
    line_bytes = sum(w * bpp[t] for _, t in channels)
    for off in offsets:
        y, size = struct.unpack_from("<ii", buf, off)
        raw = buf[off + 8: off + 8 + size]
        nl = min(lines_per_chunk, ymin + h - y)
        expect = nl * line_bytes
        if comp == 3 and size < expect:
            d = np.frombuffer(zlib.decompress(raw), dtype=np.uint8)
            assert d.size == expect
            d64 = d.astype(np.int64); d64[1:] -= 128
            d = (np.cumsum(d64) & 0xff).astype(np.uint8)
            half = (d.size + 1) // 2
            data = np.empty(d.size, dtype=np.uint8)
            data[0::2] = d[:half]; data[1::2] = d[half:]
        else:
            data = np.frombuffer(raw, dtype=np.uint8)
            assert data.size == expect
        p = 0
        for li in range(nl):
            row = y - ymin + li
            for cname, t in channels:
                n = w * bpp[t]
                out[cname][row] = np.frombuffer(data[p:p + n].tobytes(), dtype=dt[t]).astype(np.float32)
                p += n
    return out, w, h


def read_accum_rgb(path):
    ch, w, h = read_exr(path)
    return np.stack([ch["R"], ch["G"], ch["B"]], -1)


def payload_hash(path):
    ch, w, h = read_exr(path)
    rgba = np.stack([ch["R"], ch["G"], ch["B"], ch["A"]], -1).astype(np.float32)
    return fnv1a64_harness(rgba.tobytes())


if __name__ == "__main__":
    import json, sys
    p = sys.argv[1]
    sc = json.load(open(p + ".json"))["resolved_config"]["accum_payload_fnv1a64"]
    mine = payload_hash(p)
    print("sidecar", sc, "reader", mine, "MATCH" if sc == mine else "MISMATCH")
