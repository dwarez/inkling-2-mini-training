"""Recover per-example JSON files from one HF Jobs log."""

import argparse
import base64
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


ARTIFACT = re.compile(r"artifact ([\w-]+\.json) (\d+) ([A-Za-z0-9+/=]+)$")


def recover(lines, directory):
    chunks = defaultdict(dict)
    for line in lines:
        match = ARTIFACT.search(line.strip())
        if match:
            name, offset, data = match.groups()
            chunks[name][int(offset)] = data
    if not chunks:
        raise ValueError("No evaluation artifacts found")
    directory.mkdir(parents=True, exist_ok=True)
    for name, parts in chunks.items():
        payload = []
        length = 0
        for offset, data in sorted(parts.items()):
            if offset != length:
                raise ValueError(f"Missing chunk in {name} at offset {length}")
            payload.append(data)
            length += len(data)
        content = gzip.decompress(base64.b64decode("".join(payload), validate=True))
        json.loads(content)
        (directory / name).write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with args.log.open() as log:
        recover(log, args.output_dir)


if __name__ == "__main__":
    main()
