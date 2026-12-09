#!/usr/bin/env bash
#
# Golden digest regeneration procedure for Sylence (run manually, not in CI)
# ============================================================================
#
# Golden vectors in vectors.json were produced with the OFFICIAL ssdeep
# release, not with the Rust port. To regenerate (needs curl, tar, gcc,
# autotools, python3, jq):
#
#   ./regenerate.sh
#
# What it does:
#   1. downloads the official ssdeep 2.14.1 tarball from GitHub,
#   2. builds the ssdeep CLI and static libfuzzy locally (nothing GPL-licensed
#      enters this repository — only the generated JSON data),
#   3. regenerates the deterministic inputs with generate_inputs.py,
#   4. records digests (ssdeep CLI) and fuzzy_compare scores (tiny harness
#      linked against libfuzzy) into vectors.json.
#
# The Rust golden test (crates/sylence-digest/tests/golden.rs) never calls
# ssdeep; it regenerates the same inputs in Rust, cross-checks their SHA-256
# against vectors.json and asserts the port produces identical digests and
# scores.
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# 1. Official release tarball (GPLv2 — built outside the repository).
VERSION=2.14.1
curl -sSL -o "$WORK/ssdeep.tar.gz" \
  "https://github.com/ssdeep-project/ssdeep/releases/download/release-$VERSION/ssdeep-$VERSION.tar.gz"
tar -C "$WORK" -xzf "$WORK/ssdeep.tar.gz"
cd "$WORK/ssdeep-$VERSION"
./configure --disable-shared --enable-static >/dev/null
make -j"$(nproc)" >/dev/null
SSDEEP="$PWD/ssdeep"
LIB="$PWD/.libs/libfuzzy.a"

# 2. Compare harness (kept inline; not part of the shipped product).
cat > "$WORK/cmp.c" <<'EOF'
#include <stdio.h>
#include <string.h>
#include "fuzzy.h"
int main(void) {
    char a[FUZZY_MAX_RESULT], b[FUZZY_MAX_RESULT];
    while (fgets(a, sizeof a, stdin) && fgets(b, sizeof b, stdin)) {
        a[strcspn(a, "\n")] = 0; b[strcspn(b, "\n")] = 0;
        printf("%d\n", fuzzy_compare(a, b));
    }
    return 0;
}
EOF
gcc -O2 -I. -o "$WORK/fuzzy_cmp" "$WORK/cmp.c" "$LIB"

# 3. Deterministic inputs and official digests.
cd -
python3 generate_inputs.py "$WORK/inputs"
( cd "$WORK/inputs" && "$SSDEEP" *.bin > "$WORK/hashes.txt" )

# 4. Compare pairs (keep in sync with vectors.json).
python3 - "$WORK" <<'EOF'
import json, subprocess, sys, os
work = sys.argv[1]
hashes = {}
with open(os.path.join(work, "hashes.txt")) as f:
    next(f)
    for line in f:
        h, rest = line.split(",", 1)
        name = rest.strip().strip('"').split("/")[-1]
        hashes[name] = h
pairs = [
    ("family_base_64k.bin", "family_base_64k.bin"),
    ("family_base_64k.bin", "family_edit1_64k.bin"),
    ("family_base_64k.bin", "family_edit2_64k.bin"),
    ("family_base_64k.bin", "family_append_64k.bin"),
    ("family_base_64k.bin", "family_trunc_64k.bin"),
    ("family_base_64k.bin", "family_other_64k.bin"),
    ("family_edit1_64k.bin", "family_edit2_64k.bin"),
    ("family_append_64k.bin", "family_trunc_64k.bin"),
    ("rand_1k.bin", "rand_1k.bin"),
    ("rand_1k.bin", "rand_4k.bin"),
    ("rand_4k.bin", "rand_64k.bin"),
    ("rand_1m.bin", "rand_17m.bin"),
    ("text_10k.bin", "text_90k.bin"),
    ("run_aaa.bin", "run_mixed.bin"),
    ("empty.bin", "empty.bin"),
    ("empty.bin", "one_byte.bin"),
    ("seven_bytes.bin", "one_byte.bin"),
    ("rand_200.bin", "rand_1k.bin"),
    ("rand_256k.bin", "rand_256k.bin"),
]
stdin_data = "".join(f"{hashes[a]}\n{hashes[b]}\n" for a, b in pairs)
out = subprocess.run([os.path.join(work, "fuzzy_cmp")], input=stdin_data,
                     capture_output=True, text=True, check=True).stdout.split()
result = [{"a": a, "b": b, "digest_a": hashes[a], "digest_b": hashes[b],
           "score": int(s)} for (a, b), s in zip(pairs, out)]
import hashlib
inputs = []
for n in sorted(os.listdir(os.path.join(work, "inputs"))):
    data = open(os.path.join(work, "inputs", n), "rb").read()
    inputs.append({"name": n, "size": len(data),
                   "sha256": hashlib.sha256(data).hexdigest(),
                   "digest": hashes[n]})
manifest = {
    "generator": {"tool": "ssdeep", "version": "2.14.1",
                  "library": "libfuzzy (static)", "algorithm": "fuzzy_compare"},
    "note": ("Digests and compare scores produced by the official ssdeep "
             "2.14.1 release tarball; see README.md for the regeneration "
             "procedure."),
    "inputs": inputs,
    "compare_pairs": result,
}
with open("vectors.json", "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"vectors.json: {len(inputs)} inputs, {len(result)} compare pairs")
EOF
