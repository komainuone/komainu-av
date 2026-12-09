#!/usr/bin/env python3
"""Deterministic golden-digest input generator for Sylence.

Writes the exact byte set whose digests are recorded in vectors.json into
the directory given as the first argument (default: ./inputs). The inputs
are fully deterministic: xorshift64* streams with fixed seeds and an LCG
word generator. The Rust golden test regenerates the same bytes and
cross-checks them against the SHA-256 hashes in vectors.json.

Used only to produce golden vectors with the official ssdeep tool; see
README.md in this directory.
"""

import sys
import os


def lcg_bytes(seed: int, n: int) -> bytes:
    state = seed & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while len(out) < n:
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        out.append((state * 0x2545F4914F6CDD1D >> 33) & 0xFF)
    return bytes(out[:n])


def text_bytes(seed: int, n: int) -> bytes:
    words = [b"alpha", b"beta", b"gamma", b"delta", b"epsilon", b"zeta",
             b"eta", b"theta", b"iota", b"kappa", b"lambda", b"mu",
             b"nu", b"xi", b"omicron", b"pi", b"rho", b"sigma", b"tau"]
    state = seed
    out = bytearray()
    while len(out) < n:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        w = words[(state >> 16) % len(words)]
        out += w + b" "
    return bytes(out[:n])


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "inputs"
    os.makedirs(target, exist_ok=True)

    files = {
        "empty.bin": b"",
        "one_byte.bin": b"\x00",
        "seven_bytes.bin": bytes(range(7)),
        "run_aaa.bin": b"A" * 4096,
        "run_mixed.bin": (b"A" * 260 + b"B" * 4 + b"C" * 500 + b"D" * 3) * 8,
        "rand_200.bin": lcg_bytes(1, 200),
        "rand_1k.bin": lcg_bytes(2, 1024),
        "rand_4k.bin": lcg_bytes(3, 4096),
        "rand_64k.bin": lcg_bytes(4, 65536),
        "rand_256k.bin": lcg_bytes(5, 262144),
        "rand_1m.bin": lcg_bytes(6, 1048576),
        "rand_8m.bin": lcg_bytes(7, 8388608),
        "rand_17m.bin": lcg_bytes(8, 17825792),
        "text_10k.bin": text_bytes(42, 10240),
        "text_90k.bin": text_bytes(43, 92160),
    }
    base = lcg_bytes(11, 65536)
    files["family_base_64k.bin"] = base
    m1 = bytearray(base)
    m1[100] ^= 0xFF
    m1[2000] ^= 0xFF
    files["family_edit1_64k.bin"] = bytes(m1)
    m2 = bytearray(base)
    m2[30000:30010] = b"\x00" * 10
    files["family_edit2_64k.bin"] = bytes(m2)
    files["family_append_64k.bin"] = base + lcg_bytes(12, 512)
    files["family_trunc_64k.bin"] = base[:60000]
    files["family_other_64k.bin"] = lcg_bytes(13, 65536)

    for name, data in files.items():
        with open(os.path.join(target, name), "wb") as f:
            f.write(data)
    print(f"wrote {len(files)} inputs to {target}")


if __name__ == "__main__":
    main()
