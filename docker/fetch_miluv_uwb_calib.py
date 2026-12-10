"""Fetch selected sessions of MILUV uwb_calib.zip (figshare+, CC BY 4.0) without
downloading the whole 13 GB archive: parallel HTTP range requests on the deflated
zip members, streamed inflate, CRC check.

usage: fetch_miluv_uwb_calib.py OUTDIR SESSION [SESSION ...]
       SESSION e.g. bias_calibration_tags0 bias_calibration_tags1
Writes OUTDIR/uwb_calib/<SESSION>/*.bag and the authors' uwb_calib_results.pickle.
"""
import os, sys, struct, zlib, concurrent.futures as cf
import requests, remotezip

URL = "https://ndownloader.figshare.com/files/52317848"  # uwb_calib.zip
CH = 32 * 2**20

def get(a, b):
    for _ in range(10):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={a}-{b}"}, timeout=180)
            if r.status_code == 206 and len(r.content) == b - a + 1:
                return r.content
        except Exception:
            pass
    raise RuntimeError(f"range {a}-{b} failed")

def main(outdir, sessions):
    with remotezip.RemoteZip(URL) as z:
        infos = [i for i in z.infolist()
                 if any(f"/{s}/" in i.filename for s in sessions) and not i.is_dir()]
    for i in infos:
        out = os.path.join(outdir, i.filename)
        if os.path.exists(out) and os.path.getsize(out) == i.file_size:
            print("have", i.filename, flush=True); continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        h = get(i.header_offset, i.header_offset + 29)
        n, m = struct.unpack("<HH", h[26:30])
        start = i.header_offset + 30 + n + m
        cs = i.compress_size
        ranges = [(start + o, min(start + o + CH, start + cs) - 1) for o in range(0, cs, CH)]
        d = zlib.decompressobj(-15) if i.compress_type == 8 else None
        crc = 0
        with open(out + ".part", "wb") as f, cf.ThreadPoolExecutor(16) as ex:
            for blob in ex.map(lambda r: get(*r), ranges):
                x = d.decompress(blob) if d else blob
                crc = zlib.crc32(x, crc); f.write(x)
            if d:
                x = d.flush(); crc = zlib.crc32(x, crc); f.write(x)
        if crc != i.CRC:
            raise SystemExit(f"CRC mismatch for {i.filename}")
        os.rename(out + ".part", out)
        print("ok", i.filename, i.file_size, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["bias_calibration_tags0"])
