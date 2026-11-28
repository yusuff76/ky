#!/usr/bin/env python3
"""List and export the PSVI golden data of a frame capture (KYTY_PSVI_GOLD=1; format:
workers/PSVIGOLD/NOTES.md, section FORMAT). Standard library only (zstd: Python 3.14
compression.zstd, else the zstd command line tool).

  gold_dump.py DIR summary                      capture, gpu-state, golden, oracle overview
  gold_dump.py DIR passes [--frame F]           one line per pass / flip
  gold_dump.py DIR state [--all]                gpu-state images (selected ones unless --all)
  gold_dump.py DIR export PASS [-t I] [-o F]    pass PASS, target I (default 0) to PNG
  gold_dump.py DIR export-final [-o F]          the last flip (presented frame) to PNG
  gold_dump.py DIR export-state ID [-s I]       gpu-state image ID (slot id), subresource I
  gold_dump.py DIR verify                       final frame == reference, pass images, ranges,
                                                pass count vs the oracle's op stream
Export options: --layer N, --step N (keep every N-th pixel), --exposure X (float formats),
--channel r|g|b|a (one channel as grey).
DIR is the capture folder (holding gpu-state/, golden/, oracle/), or a replay's gold folder.
"""
import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib

BLOB_MAGIC = 0x424C474B

try:
    from compression import zstd as _zstd  # Python 3.14+
except ImportError:  # pragma: no cover
    _zstd = None


def zstd_decompress(data, raw):
    if _zstd is not None:
        return _zstd.decompress(data)
    if shutil.which("zstd") is None:
        sys.exit("need Python 3.14 (compression.zstd) or the zstd command line tool")
    out = subprocess.run(["zstd", "-d", "-c"], input=data, stdout=subprocess.PIPE, check=True).stdout
    if len(out) != raw:
        sys.exit("zstd: size mismatch")
    return out


def read_blob(path, offset):
    with open(path, "rb") as f:
        f.seek(offset)
        magic, chunks, raw = struct.unpack("<IIQ", f.read(16))
        if magic != BLOB_MAGIC:
            sys.exit(f"{path}@{offset}: not a blob (magic 0x{magic:08x})")
        out = bytearray()
        for _ in range(chunks):
            craw, packed = struct.unpack("<II", f.read(8))
            part = zstd_decompress(f.read(packed), craw)
            if len(part) != craw:
                sys.exit("chunk size mismatch")
            out += part
        if len(out) != raw:
            sys.exit("blob size mismatch")
        return bytes(out)


def load_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"warning: {path}: a truncated line (run ended while writing?)", file=sys.stderr)
    return out


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def golden_dir(d):
    return d if os.path.exists(os.path.join(d, "passes.jsonl")) else os.path.join(d, "golden")


# ---------------------------------------------------------------------------------------------
# Texel decoding: vk::to_string format names ("R16G16B16A16Sfloat", "B10G11R11UfloatPack32", ...)

def half_list(b):
    return list(memoryview(b).cast("e"))


def parse_format(name):
    """-> (channels [(letter, bits)], kind, packed) channels in memory order for byte formats,
    MSB->LSB for packed ones."""
    m = re.match(r"^((?:[RGBADSX]\d+)+)(Unorm|Snorm|Uint|Sint|Sfloat|Srgb|Ufloat|Uscaled|Sscaled)?(UnormPack32|Pack32|Pack16|Pack8)?$", name)
    if not m:
        # Depth/stencil combined, e.g. D32SfloatS8Uint: depth aspect data only.
        m2 = re.match(r"^D(\d+)(Unorm|Sfloat)S8Uint$", name)
        if m2:
            return [("D", int(m2.group(1)))], m2.group(2), False
        return None
    chans = [(c[0], int(c[1:])) for c in re.findall(r"[RGBADSX]\d+", m.group(1))]
    kind = m.group(2) or ("Unorm" if m.group(3) == "UnormPack32" else "Uint")
    if m.group(3) == "UnormPack32":
        kind = "Unorm"
    packed = m.group(3) is not None
    return chans, kind, packed


def decode(raw, fmt_name, width, height, aspect, row_bytes, texel_bytes, layer=0, layers=1, depth=1):
    """-> (channels dict letter->list of floats (or ints) per pixel, kind)."""
    slice_bytes = row_bytes * height
    base = layer * slice_bytes * depth
    data = raw[base:base + slice_bytes]
    n = width * height
    if row_bytes != width * texel_bytes:
        data = b"".join(data[y * row_bytes:y * row_bytes + width * texel_bytes] for y in range(height))
    if aspect == "stencil":
        return {"S": list(data[:n])}, "Uint"
    if aspect == "depth":
        if texel_bytes == 2:
            return {"D": [v / 65535.0 for v in memoryview(data).cast("H")]}, "depth"
        if fmt_name.startswith("X8D24") or fmt_name.startswith("D24"):
            return {"D": [(v & 0xFFFFFF) / 16777215.0 for v in memoryview(data).cast("I")]}, "depth"
        return {"D": list(memoryview(data).cast("f"))}, "depth"
    if fmt_name == "B10G11R11UfloatPack32":
        def uf(v, mbits):
            e = v >> mbits
            mant = v & ((1 << mbits) - 1)
            if e == 0:
                return mant / (1 << mbits) * 2.0 ** -14
            if e == 31:
                return 65504.0
            return (1 + mant / (1 << mbits)) * 2.0 ** (e - 15)
        words = memoryview(data).cast("I")
        return {"R": [uf(w & 0x7FF, 6) for w in words], "G": [uf((w >> 11) & 0x7FF, 6) for w in words],
                "B": [uf((w >> 22) & 0x3FF, 5) for w in words]}, "Sfloat"
    if fmt_name == "E5B9G9R9UfloatPack32":
        out = {"R": [], "G": [], "B": []}
        for w in memoryview(data).cast("I"):
            e = (w >> 27) - 15 - 9
            s = 2.0 ** e
            out["R"].append((w & 0x1FF) * s)
            out["G"].append(((w >> 9) & 0x1FF) * s)
            out["B"].append(((w >> 18) & 0x1FF) * s)
        return out, "Sfloat"
    parsed = parse_format(fmt_name)
    if parsed is None:
        raise ValueError(f"format {fmt_name} not supported by this tool")
    chans, kind, packed = parsed
    if packed:
        total = sum(b for _, b in chans)
        code = {8: "B", 16: "H", 32: "I"}[total]
        words = memoryview(data).cast(code)
        out = {}
        shift = total
        for letter, bits in chans:
            shift -= bits
            mask = (1 << bits) - 1
            vals = [(w >> shift) & mask for w in words]
            if kind == "Unorm":
                vals = [v / mask for v in vals]
            out[letter] = vals
        return out, ("Unorm" if kind == "Unorm" else kind)
    bits = chans[0][1]
    if any(b != bits for _, b in chans):
        raise ValueError(f"format {fmt_name}: mixed channel sizes not supported")
    count = len(chans)
    if bits == 8:
        vals = memoryview(data).cast("b" if kind in ("Snorm", "Sint") else "B")
    elif bits == 16:
        vals = half_list(data) if kind == "Sfloat" else memoryview(data).cast("h" if kind in ("Snorm", "Sint") else "H")
    elif bits == 32:
        vals = memoryview(data).cast("f" if kind == "Sfloat" else ("i" if kind == "Sint" else "I"))
    else:
        raise ValueError(f"format {fmt_name}: {bits}-bit channels not supported")
    vals = list(vals)
    out = {}
    for i, (letter, _) in enumerate(chans):
        ch = vals[i::count]
        if kind in ("Unorm", "Srgb"):
            mx = (1 << bits) - 1
            ch = [v / mx for v in ch]
        elif kind == "Snorm":
            mx = (1 << (bits - 1)) - 1
            ch = [max(-1.0, v / mx) * 0.5 + 0.5 for v in ch]
        out[letter] = ch
    return out, kind


def to_rgb8(chans, kind, exposure=1.0, channel=None):
    """Tone-maps decoded channels to 8-bit RGB rows (list of bytes)."""
    n = len(next(iter(chans.values())))

    def norm(vals):
        finite = [v for v in vals if isinstance(v, int) or math.isfinite(v)]
        if not finite:
            return [0] * len(vals)
        lo, hi = min(finite), max(finite)
        if hi <= lo:
            return [0 if hi == 0 else 255] * len(vals)
        return [int(255 * (v - lo) / (hi - lo)) if (isinstance(v, int) or math.isfinite(v)) else 255 for v in vals]

    def tonemap(vals):
        out = []
        for v in vals:
            if not math.isfinite(v):
                out.append(255)
                continue
            v = max(0.0, v * exposure)
            v = v / (1.0 + v)
            out.append(int(255 * v ** (1 / 2.2) + 0.5))
        return out

    def unorm(vals):
        return [0 if v != v else int(255 * min(1.0, max(0.0, v)) + 0.5) for v in vals]

    if "D" in chans or "S" in chans:
        key = "D" if "D" in chans else "S"
        vals = chans[key]
        if key == "D":
            # Depth: stretch the values present (cleared background excluded when it dominates).
            finite = sorted(v for v in vals if math.isfinite(v))
            if finite:
                lo = finite[int(len(finite) * 0.01)]
                hi = finite[int(len(finite) * 0.99) - 1 if len(finite) > 1 else 0]
                if hi <= lo:
                    lo, hi = finite[0], finite[-1]
                span = (hi - lo) or 1.0
                g = [int(255 * min(1.0, max(0.0, (v - lo) / span))) if math.isfinite(v) else 255 for v in vals]
            else:
                g = [0] * n
        else:
            g = norm(vals)
        return g, g, g
    if channel is not None:
        letter = channel.upper()
        if letter not in chans:
            sys.exit(f"channel {channel} not in this format ({''.join(chans)})")
        vals = chans[letter]
        g = tonemap(vals) if kind in ("Sfloat", "Ufloat") else (norm(vals) if kind in ("Uint", "Sint") else unorm(vals))
        return g, g, g
    conv = tonemap if kind in ("Sfloat", "Ufloat") else (norm if kind in ("Uint", "Sint") else unorm)
    letters = [c for c in "RGB" if c in chans]
    if not letters:
        letters = [c for c in chans if c not in "AX"] or list(chans)
    planes = [conv(chans[c]) for c in letters]
    while len(planes) < 3:
        planes.append(planes[0] if len(letters) == 1 else [0] * n)
    return planes[0], planes[1], planes[2]


def write_png(path, width, height, r, g, b, step=1):
    w = (width + step - 1) // step
    h = (height + step - 1) // step
    rows = bytearray()
    for y in range(0, height, step):
        rows.append(0)
        base = y * width
        for x in range(0, width, step):
            i = base + x
            rows += bytes((r[i], g[i], b[i]))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(bytes(rows), 6)))
        f.write(chunk(b"IEND", b""))
    return w, h


def export_target(datafile, t, out, args):
    if t.get("status") != "ok":
        sys.exit(f"target status {t.get('status')}: no data")
    raw = read_blob(datafile, t["offset"])
    fmt = t.get("format_name") or t.get("view_format_name")
    layer = getattr(args, "layer", 0) or 0
    chans, kind = decode(raw, fmt, t["width"], t["height"], t.get("aspect", "color"), t["row_bytes"],
                         t["texel_bytes"], layer, t.get("layers", 1), t.get("depth", 1))
    r, g, b = to_rgb8(chans, kind, args.exposure, args.channel)
    w, h = write_png(out, t["width"], t["height"], r, g, b, args.step)
    print(f"{out}: {w}x{h} from {fmt} {t.get('aspect', 'color')} {t['width']}x{t['height']} ({kind})")


# ---------------------------------------------------------------------------------------------

def cmd_summary(d):
    hdr = load_json(os.path.join(d, "header.json"))
    if hdr:
        print(f"capture: {hdr.get('frames')} frames, {hdr.get('calls')} calls, start flip {hdr.get('start_flip')}, "
              f"snapshot {hdr.get('snapshot_bytes', 0) / 2**20:.0f} MiB, reference {hdr.get('reference_width')}x{hdr.get('reference_height')}")
    if os.path.exists(os.path.join(d, "flushed.txt")):
        with open(os.path.join(d, "flushed.txt")) as f:
            lines = [l.split() for l in f if l.strip()]
        print(f"flushed.txt: {len(lines)} ranges, {sum(int(b, 16) for _, b in lines) / 2**20:.1f} MiB written back")
    st = load_json(os.path.join(d, "gpu-state", "summary.json"))
    if st:
        print(f"gpu-state: {st['images_written']} of {st['images_in_cache']} images, {st['subresources']} subresources, "
              f"{st['raw_bytes'] / 2**20:.1f} MiB raw, {st['packed_bytes'] / 2**20:.1f} MiB packed, skipped {st['skipped_by']}, "
              f"{st['seconds']} s; buffer flush {st.get('buffer_flush')}")
        imgs = [i for i in load_jsonl(os.path.join(d, "gpu-state", "images.jsonl")) if i["selected"]]
        kinds = {}
        for i in imgs:
            k = ("depth" if i["flags"]["depth"] else "color") + ("/rt" if i["flags"]["render_target"] else "") + \
                ("/gpu" if i["flags"]["gpu_modified"] else "")
            kinds[k] = kinds.get(k, 0) + 1
        print(f"  selected images by kind: {kinds}")
    gd = golden_dir(d)
    gs = load_json(os.path.join(gd, "summary.json"))
    passes = load_jsonl(os.path.join(gd, "passes.jsonl"))
    if gs:
        print(f"golden: {gs['passes']} entries ({gs['flips']} flips), {gs['images']} images ({gs['dedup']} dedup), "
              f"{gs['raw_bytes'] / 2**20:.1f} MiB raw, {gs['packed_bytes'] / 2**20:.1f} MiB packed, selection {gs['selection']}, "
              f"cap hit {gs['cap_hit']}, not selected {gs['not_selected']}, capped {gs['capped']}, lost {gs['lost']}, "
              f"other {gs['other']}, readback {gs['readback_s']} s, window {gs['window_s']} s, end {gs['end']}")
        for f in gs.get("per_frame", []):
            print(f"  frame {f['frame']}: {f['passes']} passes, {f['images']} images, {f['packed_bytes'] / 2**20:.1f} MiB packed")
    elif passes:
        print(f"golden: {len(passes)} entries (no summary.json: window not closed)")
    osum = load_json(os.path.join(d, "oracle", "summary.json"))
    if osum:
        print(f"oracle: {json.dumps({k: osum[k] for k in osum if k in ('ops', 'segments', 'sync', 'frames')})[:400]}")


def cmd_passes(d, frame):
    for p in load_jsonl(os.path.join(golden_dir(d), "passes.jsonl")):
        if frame is not None and p["frame"] != frame:
            continue
        tg = " ".join(f"{t['role'][0]}{t.get('slot', 0)}:{t['guest_address']}:{t.get('format_name', t['view_format_name'])}:"
                      f"{t['width']}x{t['height']}:{t['status']}" for t in p["targets"])
        print(f"pass {p['pass']:5d} f{p['frame']} #{p['frame_pass']:<4d} {p['kind']:4s} ops {p['first_op']}..{p['last_op']} "
              f"end={p['end']:<10s} {tg}")


def cmd_state(d, show_all):
    for i in load_jsonl(os.path.join(d, "gpu-state", "images.jsonl")):
        if not show_all and not i["selected"]:
            continue
        k, b = i["key"], i["backing"]
        subs = i["subresources"]
        ok = sum(1 for s in subs if s["status"] == "ok")
        print(f"id {i['id']:5d} {k['address']} {k['width']}x{k['height']}x{k['depth']} L{k['levels']} A{k['layers']} "
              f"{b['format_name']} tile {k['tile_mode']} {i['reason']} subres {ok}/{len(subs)} "
              f"{sum(s['raw_bytes'] for s in subs) / 2**20:.1f} MiB")


def find_pass(d, number):
    for p in load_jsonl(os.path.join(golden_dir(d), "passes.jsonl")):
        if p["pass"] == number:
            return p
    sys.exit(f"pass {number} not found")


def cmd_export(d, args):
    p = find_pass(d, args.pass_number)
    t = p["targets"][args.target]
    out = args.output or f"pass{p['pass']}_t{args.target}_{t['role']}.png"
    export_target(os.path.join(golden_dir(d), "data.bin"), t, out, args)


def cmd_export_final(d, args):
    fin = load_json(os.path.join(golden_dir(d), "final.json"))
    if fin is None:
        sys.exit("no final.json")
    t = fin["targets"][0]
    export_target(os.path.join(golden_dir(d), "data.bin"), t, args.output or "final.png", args)


def cmd_export_state(d, args):
    for i in load_jsonl(os.path.join(d, "gpu-state", "images.jsonl")):
        if i["id"] == args.image_id:
            s = dict(i["subresources"][args.sub])
            s["format_name"] = i["backing"]["format_name"]
            export_target(os.path.join(d, "gpu-state", "data.bin"), s, args.output or f"state{i['id']}_s{args.sub}.png", args)
            return
    sys.exit("image not found")


def display_rgba(raw, fmt, width, height):
    """The reference.rgba conversion of frameCapture.cpp ReadDisplay."""
    words = memoryview(raw[:width * height * 4]).cast("I")
    out = bytearray(width * height * 4)
    if fmt in ("B8G8R8A8Unorm", "B8G8R8A8Srgb"):
        out[0::4] = raw[2:width * height * 4:4]
        out[1::4] = raw[1:width * height * 4:4]
        out[2::4] = raw[0:width * height * 4:4]
    elif fmt in ("A2B10G10R10UnormPack32", "A2R10G10B10UnormPack32"):
        abgr = fmt == "A2B10G10R10UnormPack32"
        lo = bytes(((w >> 2) & 0xFF) for w in words)
        mid = bytes(((w >> 12) & 0xFF) for w in words)
        hi = bytes(((w >> 22) & 0xFF) for w in words)
        out[0::4] = lo if abgr else hi
        out[1::4] = mid
        out[2::4] = hi if abgr else lo
    else:
        out[0::4] = raw[0:width * height * 4:4]
        out[1::4] = raw[1:width * height * 4:4]
        out[2::4] = raw[2:width * height * 4:4]
    out[3::4] = b"\xff" * (width * height)
    return bytes(out)


def cmd_verify(d):
    gd = golden_dir(d)
    passes = load_jsonl(os.path.join(gd, "passes.jsonl"))
    problems = 0
    # 1. final frame against the reference
    fin = load_json(os.path.join(gd, "final.json"))
    ref_path = os.path.join(d, "reference.rgba")
    if fin and os.path.exists(ref_path):
        t = fin["targets"][0] if fin["targets"] else None
        if t is None or t["status"] != "ok":
            print("final: no display image"); problems += 1
        else:
            raw = read_blob(os.path.join(gd, "data.bin"), t["offset"])
            mine = display_rgba(raw, t["format_name"], t["width"], t["height"])
            with open(ref_path, "rb") as f:
                ref = f.read()
            if len(ref) != len(mine):
                print(f"final: size differs from the reference ({len(mine)} vs {len(ref)} bytes)"); problems += 1
            else:
                diff = sum(1 for i in range(0, len(ref), 4) if mine[i:i + 3] != ref[i:i + 3])
                total = len(ref) // 4
                print(f"final (pass {fin['pass']}, flip {fin.get('flip')}): {total - diff} of {total} pixels identical "
                      f"to reference.rgba ({100.0 * (total - diff) / total:.4f}%)")
                if diff:
                    problems += 1
    else:
        print("final: no final.json or no reference.rgba")
    # 2. pass images non-empty, ranges contiguous
    empty = 0
    ok = 0
    prev_last = None
    gaps = 0
    for p in passes:
        if prev_last is not None and p["first_op"] >= 0 and p["first_op"] != prev_last + 1:
            gaps += 1
        if p["last_op"] >= 0 or p["kind"] == "flip":
            prev_last = p["last_op"] if p["kind"] == "pass" else p["first_op"] - 1
        for t in p["targets"]:
            if t["status"] != "ok" or t.get("dedup"):
                continue
            ok += 1
            if t["raw_bytes"] == 0:
                empty += 1
    print(f"passes: {len(passes)} entries, {ok} distinct images, {empty} empty, {gaps} range gaps")
    problems += empty + gaps
    statuses = {}
    for p in passes:
        for t in p["targets"]:
            statuses[t["status"]] = statuses.get(t["status"], 0) + 1
    print(f"target statuses: {statuses}")
    # 3. pass boundaries against the oracle's op stream
    odir = os.path.join(d, "oracle")
    if not os.path.exists(odir):
        odir = os.path.join(os.path.dirname(os.path.abspath(d)), "oracle")
    ops_path = os.path.join(odir, "ops.bin")
    hdr = load_json(os.path.join(odir, "header.json"))
    if os.path.exists(ops_path) and hdr:
        size = hdr["ops"]["record_size"]
        fields = {f["name"]: f["offset"] for f in hdr["ops"]["fields"]}
        with open(ops_path, "rb") as f:
            blob = f.read()
        n = len(blob) // size
        sigs = []
        for i in range(n):
            r = blob[i * size:(i + 1) * size]
            flags = struct.unpack_from("<I", r, fields["flags"])[0]
            frame = struct.unpack_from("<I", r, fields["frame_index"])[0]
            if not flags & (1 << 5):
                sigs.append((i, frame, None))
                continue
            cc = struct.unpack_from("<I", r, fields["color_count"])[0]
            cols = tuple(struct.unpack_from("<QIIIII", r, fields["colors"] + 32 * k)[:5] for k in range(min(cc, 8)))
            dz = struct.unpack_from("<QQIIII", r, fields["depth"])
            depth = None if dz[0] == 0xFFFFFFFFFFFFFFFF else (dz[0], dz[1], dz[2], dz[4], dz[5])
            sigs.append((i, frame, (cols, depth)))
        # gold boundaries opened by a target change
        opened = {p["opening_op"] for p in passes if p["kind"] == "pass" and p["opening_op"] >= 0}
        prev = None
        prev_frame = None
        oracle_changes = set()
        for i, frame, s in sigs:
            if s is None:
                continue
            if frame != prev_frame:
                prev = None
                prev_frame = frame
            if prev is not None and s != prev:
                oracle_changes.add(i)
            prev = s
        missing = sorted(oracle_changes - opened)
        extra = sorted(opened - oracle_changes)
        # an extra gold boundary is explained when its opening op has no oracle targets, or when
        # an op without oracle targets lies between it and the previous op with targets
        frame_starts = set()
        unexplained = []
        for o in extra:
            j = o - 1
            while j >= 0 and sigs[j][2] is None:
                j -= 1
            explained = sigs[o][2] is None or j < o - 1 or j < 0 or sigs[j][1] != sigs[o][1]
            if not explained:
                unexplained.append(o)
        print(f"oracle: {n} ops, {len(oracle_changes)} target-set changes between ops with targets; gold passes "
              f"opened by a target change: {len(opened)}; changes gold has no boundary for: {len(missing)}"
              f"{' ' + str(missing[:10]) if missing else ''}; gold boundaries the oracle shows no change at: "
              f"{len(extra)} ({len(extra) - len(unexplained)} at ops without oracle targets or next to them,"
              f" {len(unexplained)} unexplained{' ' + str(unexplained[:10]) if unexplained else ''})")
        problems += len(missing)
    else:
        print("oracle: no ops.bin")
    print("verify:", "OK" if problems == 0 else f"{problems} problem(s)")
    return 0 if problems == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary")
    sp = sub.add_parser("passes")
    sp.add_argument("--frame", type=int)
    sp = sub.add_parser("state")
    sp.add_argument("--all", action="store_true")

    def export_opts(p):
        p.add_argument("-o", "--output")
        p.add_argument("--layer", type=int, default=0)
        p.add_argument("--step", type=int, default=1)
        p.add_argument("--exposure", type=float, default=1.0)
        p.add_argument("--channel")
    sp = sub.add_parser("export")
    sp.add_argument("pass_number", type=int)
    sp.add_argument("-t", "--target", type=int, default=0)
    export_opts(sp)
    sp = sub.add_parser("export-final")
    export_opts(sp)
    sp = sub.add_parser("export-state")
    sp.add_argument("image_id", type=int)
    sp.add_argument("-s", "--sub", type=int, default=0)
    export_opts(sp)
    sub.add_parser("verify")
    args = ap.parse_args()
    d = args.dir
    if args.cmd == "summary":
        cmd_summary(d)
    elif args.cmd == "passes":
        cmd_passes(d, args.frame)
    elif args.cmd == "state":
        cmd_state(d, args.all)
    elif args.cmd == "export":
        cmd_export(d, args)
    elif args.cmd == "export-final":
        cmd_export_final(d, args)
    elif args.cmd == "export-state":
        cmd_export_state(d, args)
    elif args.cmd == "verify":
        sys.exit(cmd_verify(d))


if __name__ == "__main__":
    main()
