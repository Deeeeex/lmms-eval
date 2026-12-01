"""Fetch selected published Charades MP4 members by byte range, with archive CRC verification."""

import argparse
import hashlib
import io
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from selection import DATASET_REVISION

ROOT = f"https://huggingface.co/datasets/lmms-eval/charades_sta/resolve/{DATASET_REVISION}"
ARCHIVES = [("Charades_v1_480_part_%d.zip" % (i + 1), size)
            for i, size in enumerate((5290856542, 5289547767, 5290465115, 478125255))]
TAIL_BYTES = 1 << 20


def read_range(archive, start, end):
    url = f"{ROOT}/{archive}?range={start}-{end}"
    for attempt in range(3):
        try:
            req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urlopen(req, timeout=45) as resp:
                if resp.status != 206 or not resp.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                    raise ValueError("Server did not honor the requested range")
                data = resp.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise ValueError("Unexpected range length")
                return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


class TailView(io.RawIOBase):
    """Expose the original absolute address space to zipfile while keeping only its trailer."""
    def __init__(self, size, tail):
        self.size, self.tail, self.offset = size, tail, 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def read(self, size=-1):
        start = self.offset - (self.size - len(self.tail))
        if start < 0:
            raise ValueError("Central directory exceeds downloaded trailer")
        self.offset = self.size if size < 0 else min(self.size, self.offset + size)
        return self.tail[start:] if size < 0 else self.tail[start:start+size]


def archive_index(item, cache):
    name, size = item
    cached = cache / f"{name}.tail"
    if cached.is_file():
        tail = cached.read_bytes()
    else:
        tail = read_range(name, size - TAIL_BYTES, size - 1)
        cached.write_bytes(tail)
    with zipfile.ZipFile(TailView(size, tail)) as archive:
        result = {}
        for info in archive.infolist():
            if not info.filename.endswith(".mp4"):
                continue
            key = Path(info.filename).name
            assert key not in result
            result[key] = (name, info)
    return result


def fetch(names, cache_dir, video_dir):
    cache_dir, video_dir = Path(cache_dir), Path(video_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        indices = list(pool.map(lambda item: archive_index(item, cache_dir), ARCHIVES))
    merged = {}
    for part in indices:
        assert not merged.keys() & part.keys()
        merged.update(part)

    def extract(name):
        archive, info = merged[name]
        dest = video_dir / name
        if dest.is_file():
            data = dest.read_bytes()
        else:
            header_size = 30 + len(info.filename.encode())
            length = info.compress_size + header_size
            header_and_data = read_range(archive, info.header_offset, info.header_offset + length - 1)
            fields = struct.unpack("<4s5H3I2H", header_and_data[:30])
            assert fields[0] == b"PK\x03\x04" and fields[3] == info.compress_type
            assert header_and_data[30:30+fields[-2]] == info.filename.encode()
            if fields[-1]:
                offset = info.header_offset + 30 + fields[-2] + fields[-1]
                compressed = read_range(archive, offset, offset + info.compress_size - 1)
            else:
                compressed = header_and_data[header_size:]
            data = zlib.decompress(compressed, -15) if info.compress_type == zipfile.ZIP_DEFLATED else compressed
        assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
        if not dest.is_file():
            dest.write_bytes(data)
        return dict(video=name, archive=archive, header_offset=info.header_offset, compressed_bytes=info.compress_size,
                    bytes=len(data), crc32=f"{info.CRC:08x}", sha256=hashlib.sha256(data).hexdigest())

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(extract, names))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    selected = json.loads(args.manifest.read_text())["pairs"]
    media = fetch([x["video"] for x in selected], args.work / "archives", args.work / "videos")
    args.receipt.write_text(json.dumps(media, indent=2) + "\n")
    print(f"Verified {len(media)} archive members, {sum(x['bytes'] for x in media)} source bytes")
