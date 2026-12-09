# Komainu AV

Minimalist antivirus for Linux. **Pre-execution** protection through `fanotify`
(`FAN_OPEN_EXEC_PERM`); detection is strictly **ssdeep** fuzzy-digest based,
with retrieval over a reference store. No cloud lookup, no file content is ever
sent anywhere — the daemon passes only a file descriptor to the worker over
`SCM_RIGHTS`.

- Web: https://komainu.one
- License: [LICENSE](LICENSE) — **source-available**, not open source. Read,
  compile and run free of charge; redistribution and weight extraction are
  prohibited.

## Free vs Pro

| | **Free** | **Pro (subscription)** |
|---|---|---|
| Source code, compilation, running | yes | yes |
| Binaries in the release | yes | yes |
| Model + reference store bundled in the release | yes, snapshot as of release day | yes |
| **Model and reference store updates** | no | **yes, via the feed with an API key** |
| Execution blocking (enforce) | only with a signed, calibrated model | only with a signed, calibrated model |

The free edition is a fully functional detection tool with the data that was
current on release day. The long-term value — fresh references and models — is
paid. Get a Pro API key at https://komainu.one

## What it does, and what it does not

Honestly, without marketing:

- **The default mode is `audit`.** The software records events and verdicts but
  does **not block** execution. Blocking requires `mode = "enforce"` in the
  configuration **and** an Ed25519-signed, calibrated model with
  `enforce_allowed: true`. An unsigned development bundle is always audit-only
  and cannot block.
- **Detection is relational.** Malware is caught when it has a relative in the
  reference store (shared 7-grams). New, unrelated malware with no relative in
  the store yields the verdict `Unknown` and is allowed. This is not a
  catch-everything antivirus.
- **Model input is strictly ssdeep-only.** SHA-256 is used for caching and
  deduplication only, never as a model feature.
- **Failure is visible.** A degraded state always carries a reason code and is
  never reported as `PROTECTED`.
- It does not replace backups, system updates or other layers of defence.

## Requirements

- Linux **5.0+** (for `FAN_OPEN_EXEC_PERM`), systemd
- the daemon needs `CAP_SYS_ADMIN` (fanotify permission events)
- Rust 1.100+ to build from source
- x86_64; the release package targets `x86_64-unknown-linux-gnu`

## Install from a release (recommended)

The release tarball contains the binaries **and the bundled model and reference
store**, so it works offline with no API key. Download the `-bundled` asset and
its `.sha256` from the [latest release](../../releases/latest).

```sh
sha256sum -c komainu-av-*-bundled.tar.gz.sha256
tar -xzf komainu-av-*-bundled.tar.gz
cd komainu-av-*-bundled
sudo ./install.sh --enable
```

The asset name carries the version and the source commit it was built from
(`komainu-av-<version>-<commit>-x86_64-unknown-linux-gnu-bundled.tar.gz`).

`install.sh` installs the binaries into `/usr/local/bin`, the systemd units,
users and directories, the bundled model and store, builds the index and starts
the services. It **never overwrites** existing configuration (a new version is
written to `*.new`).

Verify:

```sh
sudo komainu-av status      # PROTECTED / audit / sensor active / worker healthy
sudo komainu-av doctor      # diagnostics, including unmarked mounts
komainu-av scan /path/to/file
```

CLI exit codes: `0` clean · `10` malicious match · `11` inconclusive ·
`20` operational error · `21` degraded.

## Build from source

```sh
cargo build --release --locked -p komainu-avd -p komainu-av-scanner -p komainu-av-cli
cargo test --workspace
```

CI runs `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`
and `cargo test --workspace`. Tests need neither root nor network access and
never execute unknown files.

Without a bundled Data package (a source build) you need a model and a reference
store. **The free snapshot ships in the release tarball** (`bundle/`), not in the
feed — the feed requires an API key. So run a source build against the data from
a release, or subscribe to Pro.

The reference store (244 MB) is too large for a git repository, which is why it
is part of the release artefact rather than the sources. The index (1.7 GB) is
built locally with `komainu-av index build`.

## Model and store updates (Pro)

```sh
sudo install -m 0600 /dev/null /etc/komainu-av/sync.env
# write KOMAINU_API_KEY=<your key from komainu.one>
set -a; . /etc/komainu-av/sync.env; set +a
sudo python3 /opt/komainu-av-sync/komainu-av-sync.py --config /etc/komainu-av/sync.json
sudo komainu-av index build
sudo systemctl restart komainu-av-scanner komainu-avd
```

Sync installs only **Ed25519-signed** bundles verified against
`/etc/komainu-av/keys/trust-store.json` (`allow_unsigned_model: false`).
The `komainu-av-sync.timer` unit does the same periodically.

## Architecture

```
fanotify FAN_OPEN_EXEC_PERM
  → komainu-avd (privileged daemon, holds the exec)
      → meta-hash cache (inode identity → SHA-256, LRU)
      → content cache (SHA + model + policy + index epoch)
      → on miss: komainu-av-scanner (unprivileged worker, SCM_RIGHTS FD)
          → ssdeep digest → retrieval over the reference store → ML layers
      → policy → FAN_ALLOW / FAN_DENY → audit
```

The model returns a `Decision`; only the policy chooses a `PolicyAction`. The
wire layer validates the allowed combinations. The file descriptor travels
**only** between daemon and worker; a JSON message never carries the path of the
executed file or its content.

## Known limitations

See [docs/limitations.md](docs/limitations.md).

## License

[LICENSE](LICENSE) — source-available EULA. The Software and the Data package
are provided "as is", without warranty. Redistribution, mirroring, SaaS and
extraction of model weights are prohibited. Data package updates are paid.

Copyright (c) 2026 INVEXTA Group, s.r.o. · support@invexta.cz