"""Fetch bounded public CSV samples. Run explicitly to refresh the cached extracts."""
import csv
import io
import struct
import zlib
from pathlib import Path

CALGARY = "https://data.calgary.ca/resource/35ra-9556.csv"
US = "https://huggingface.co/datasets/nateraw/us-accidents/resolve/main/US_Accidents_Dec21_updated.csv"
JAMS = "https://www.kaggle.com/api/v1/datasets/download/sobhanmoosavi/us-traffic-congestions-2016-2022"
WINDOWS = {0: 10, 150: 2, 350: 2, 550: 2, 750: 2, 810: 1, 850: 1,
           880: 1, 900: 1, 920: 1, 950: 2}
MB = 1_000_000
EXTRA = (32, 41, 53, 64, 76, 89, 101, 903, 918, 944)


def name(pos):
    return Path(f"us_{pos * MB}.csv" if pos else "us_part.csv")


def rows(file, size, offset=0):
    # Drop both boundary lines (header or partial record at the beginning).
    with file.open("rb") as stream:
        stream.seek(offset)
        data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Incomplete download: {file}")
    text = data.split(b"\n", 1)[1].rsplit(b"\n", 1)[0].decode("utf8")
    yield from csv.reader(io.StringIO(text))


def fetch():
    import requests
    params = {"$select": "start_dt_utc,description", "$where": "start_dt_utc < '2026-01-01'",
              "$limit": 200000, "$order": "start_dt_utc,id"}
    r = requests.get(CALGARY, params=params, timeout=120)
    r.raise_for_status()
    Path("calgary.csv").write_bytes(r.content)
    for pos in (*WINDOWS, *EXTRA):
        # Include independent evaluation windows used by check_impact.py.
        length = 2 if pos in EXTRA else (30 if pos == 0 else 3 if WINDOWS[pos] == 2 else 1)
        span = f"{pos*MB}-{(pos+length)*MB-1}"
        with requests.get(US, headers={"Range": "bytes=" + span}, stream=True, timeout=120) as r:
            if r.status_code != 206 or not r.headers["Content-Range"].startswith("bytes " + span + "/"):
                raise ValueError("Unexpected US-Accidents range")
            if len(r.content) != length * MB:
                raise ValueError("Incomplete range")
            name(pos).write_bytes(r.content)
    with requests.get(JAMS, stream=True, timeout=120) as r:
        r.raise_for_status()
        chunks = r.iter_content(32768)
        header = next(chunks)
        if header[:4] != b"PK\x03\x04" or header[8:10] != b"\x08\x00":
            raise ValueError("Expected a DEFLATE zip entry")
        start = 30 + sum(struct.unpack_from("<HH", header, 26))
        decoder = zlib.decompressobj(-15)
        data = bytearray(decoder.decompress(header[start:]))
        for chunk in chunks:
            data.extend(decoder.decompress(chunk))
            if len(data) >= 4 * MB:
                break
        Path("congestion.csv").write_bytes(data[:4*MB])


if __name__ == "__main__":
    fetch()
