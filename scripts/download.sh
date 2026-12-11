#!/bin/bash
# Download all data needed for this environment (idempotent; skips what exists).
#
# Estimated total download size: 0.04 GB (enwik8.zip, 36 MB)
# Estimated disk usage after extraction: 0.14 GB
#
# Data: enwik8 (first 10^8 bytes of an English Wikipedia XML dump), the
# standard byte-level language-modelling corpus, from Matt Mahoney's
# Large Text Compression Benchmark.  Train = bytes [0, 95M), validation =
# bytes [95M, 100M).  The hidden test text is held by eval/test/ only.
# No model weights are downloaded: every model is trained from scratch.

set -e

cd "$(dirname "$0")/.."
mkdir -p data/downloads

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python

if [ ! -f data/downloads/enwik8 ] || [ "$(stat -c %s data/downloads/enwik8)" != "100000000" ]; then
  if [ ! -f data/downloads/enwik8.zip ]; then
    curl -fsSL -o data/downloads/enwik8.zip.part https://mattmahoney.net/dc/enwik8.zip
    mv data/downloads/enwik8.zip.part data/downloads/enwik8.zip
  fi
  "$PY" -I -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract('enwik8', sys.argv[2])" \
    data/downloads/enwik8.zip data/downloads
fi

"$PY" -I -c "
import hashlib, sys
h = hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest()
assert h == sys.argv[2], f'enwik8 checksum mismatch: {h}'
print('enwik8 OK')
" data/downloads/enwik8 "$(cat data/enwik8.sha256)"
