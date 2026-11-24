#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p -- "$repo_dir/data"
temp_file="$(mktemp "$repo_dir/data/.cedict.XXXXXX")"
trap 'rm -f -- "$temp_file"' EXIT

curl -fLsS https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.txt.gz -o "$temp_file"
mv -f -- "$temp_file" "$repo_dir/data/cedict.txt.gz"
