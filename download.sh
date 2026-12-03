#!/usr/bin/env bash
cd "$(dirname "$0")"
set -eu

mkdir -p data
expected_size=1000000000
expected_sha1=2996e86fb978f93cca8f566cc56998923e7fe581
target=data/enwik9

verify_file() {
    python3 - "$1" "$expected_size" "$expected_sha1" <<'PY'
import hashlib
import os
import sys

path, expected_size, expected_sha1 = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if not os.path.isfile(path):
    raise SystemExit(1)
size = os.path.getsize(path)
digest = hashlib.file_digest(open(path, "rb"), "sha1").hexdigest()
if size != expected_size or digest != expected_sha1:
    print(f"verification failed for {path}: size={size}, sha1={digest}", file=sys.stderr)
    raise SystemExit(1)
print(f"verified {path}: size={size}, sha1={digest}")
PY
}

if [ -e "$target" ]; then
    verify_file "$target"
    exit 0
fi

tmpdir=$(mktemp -d data/.enwik9-download.XXXXXX)
trap 'rm -rf "$tmpdir"' EXIT
archive="$tmpdir/enwik9.zip"
raw="$tmpdir/enwik9"

downloaded=0
for url in \
    https://mattmahoney.net/dc/enwik9.zip \
    https://archive.org/download/enwik9/enwik9.zip
do
    echo "downloading $url"
    if curl -fL --retry 3 -o "$archive" "$url"; then
        downloaded=1
        break
    fi
    echo "download failed from $url" >&2
done

if [ "$downloaded" -ne 1 ]; then
    echo "could not download enwik9.zip from any source" >&2
    exit 1
fi

unzip -p "$archive" enwik9 > "$raw"
verify_file "$raw"
mv "$raw" "$target"
rm -f "$archive"
echo "installed $target"
