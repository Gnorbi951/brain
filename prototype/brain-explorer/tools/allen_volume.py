"""Stdlib-only reader for BrainGlobe's uncompressed multi-page TIFF volumes (one page per slice)."""
import struct
from array import array

TYPES = {3: ('H', 2), 4: ('I', 4)}

def pages(path):
    """-> list of (width, height, bytes_per_sample, [(strip_offset, strip_bytes)...]) per page."""
    fh = open(path, 'rb'); head = fh.read(8)
    assert head[:4] == b'II*\0', 'expected a little-endian classic TIFF'
    off = struct.unpack('<I', head[4:])[0]; out = []
    while off:
        fh.seek(off); n = struct.unpack('<H', fh.read(2))[0]; tags = {}
        for _ in range(n):
            tag, typ, cnt, val = struct.unpack('<HHII', fh.read(12))
            if typ in TYPES and cnt == 1:
                tags[tag] = [val & 0xFFFF if typ == 3 else val]
            elif typ in TYPES:
                code, size = TYPES[typ]; here = fh.tell(); fh.seek(val)
                tags[tag] = list(struct.unpack('<%d%s' % (cnt, code), fh.read(cnt * size))); fh.seek(here)
        assert tags.get(259, [1])[0] == 1, 'compressed TIFF not supported'
        out.append((tags[256][0], tags[257][0], tags[258][0] // 8, list(zip(tags[273], tags[279]))))
        off = struct.unpack('<I', fh.read(4))[0]
    return out

def read_box(path, p0, p1, r0, r1, c0, c1):
    """Labels for pages p0..p1-1, rows r0..r1-1, columns c0..c1-1 -> dict (p, r) -> array of columns."""
    P = pages(path); fh = open(path, 'rb'); out = {}
    for p in range(p0, p1):
        w, h, bps, strips = P[p]
        assert bps == 4
        raw = b''
        for o, nb in strips:
            fh.seek(o); raw += fh.read(nb)
        for r in range(r0, r1):
            a = array('I'); a.frombytes(raw[(r * w + c0) * 4:(r * w + c1) * 4]); out[(p, r)] = a
    return out
