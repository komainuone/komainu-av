#!/usr/bin/env python3
"""Komainu AV Sync Agent (`komainu-av-sync`) — klientská synchronizace Reference Store
a ML model bundlu přes HTTPS z `service.komainu.one/komainu-av/...`.

Bezpečnostní návrh:
- `komainu-avd` ani `komainu-av-scanner` nepotřebují žádný přístup do sítě ani k PostgreSQL.
- `komainu-av-sync` používá pouze standardní knihovnu Pythonu 3 (žádné externí balíčky)
  a volá oficiální CLI `komainu-av store import`, `komainu-av store revoke` a
  `komainu-av model install`.
- Každý stažený soubor ověří podle SHA-256 z `current.json` před předáním do `komainu-av`.
- ML model se instaluje **jen tehdy, je-li podepsaný** (Ed25519 ověřuje `komainu-av model install`
  proti `trust_store`); nepodepsaný dev bundle povolí pouze explicitní přepínač
  `allow_unsigned_model: true` (a i pak běží Komainu AV striktně v `audit_only`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HTTP_TIMEOUT = 120
USER_AGENT = "komainu-av-sync/0.1 (+https://komainu.one)"


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def _api_key(cfg: dict) -> str:
    env_name = cfg.get("api_key_env", "KOMAINU_API_KEY")
    key = os.environ.get(env_name) or cfg.get("api_key") or ""
    if not key:
        raise RuntimeError(f"chybí API klíč (env {env_name} nebo pole api_key v konfiguraci)")
    return key


def http_get_json(base_url: str, path: str, api_key: str) -> dict:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "KomainuApiKey": api_key,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_download_verified(
    base_url: str,
    path: str,
    dest: Path,
    expected_sha256: str,
    api_key: str,
    max_bytes: int = 256 * 1024 * 1024,
) -> None:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "KomainuApiKey": api_key,
            "Accept-Encoding": "identity",
        },
    )
    h = hashlib.sha256()
    total = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp, dest.open("wb") as fh:
        while True:
            buf = resp.read(256 * 1024)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise RuntimeError(f"soubor {url} překročil limit {max_bytes} B")
            h.update(buf)
            fh.write(buf)
    got = h.hexdigest()
    if got != expected_sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 nesouhlasí pro {path}: {got} != {expected_sha256}")


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as gzf, dst.open("wb") as out:
        shutil.copyfileobj(gzf, out, length=256 * 1024)


def prepare_clean_revocations(rev_path: Path, clean_path: Path) -> int:
    """Extrahuje čistá `reference_id` (1 na řádek, bez inline komentářů) pro `komainu-av store revoke`."""
    ids: list[str] = []
    for line in rev_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            ids.append(s)
    if ids:
        clean_path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return len(ids)


def run_cli(cli_bin: str, args: list[str], dry_run: bool = False) -> None:
    cmd = [cli_bin] + args
    if dry_run:
        log(f"  [dry-run] {' '.join(cmd)}")
        return
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"příkaz selhal (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout[:400]}\nstderr: {proc.stderr[:400]}"
        )


def load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o640)
    os.replace(tmp, path)


def sync_store(cfg: dict, state: dict, api_key: str, dry_run: bool) -> bool:
    base_url = cfg["base_url"]
    cli_bin = cfg.get("komainu_av_bin") or cfg.get("sylence_bin") or "/usr/local/bin/komainu-av"
    store_path = cfg.get("store_path")
    store_args = ["--store", store_path] if store_path else []

    cur = http_get_json(base_url, "/komainu-av/store/current", api_key)
    snap = cur["snapshot"]
    snap_epoch = int(snap["epoch"])
    latest_seq = int(cur.get("latest_delta_seq", 0))
    min_seq = int(cur.get("min_delta_seq", 0))
    deltas_by_seq = {int(d["seq"]): d for d in cur.get("deltas", [])}

    local_snap = int(state.get("store_snapshot_epoch", 0))
    local_seq = int(state.get("store_delta_seq", 0))

    # Rozhodnout mezi prvotním/obnovným snapshotem a inkrementálními deltami
    need_snapshot = (
        local_snap == 0
        or (store_path and not Path(store_path).exists())
        or (latest_seq > local_seq and min_seq > 0 and local_seq + 1 < min_seq)
    )

    did_change = False
    if need_snapshot:
        log(
            f"[store] stahuji plný snapshot epoch={snap_epoch} "
            f"(malware={snap['malware_count']}, benign={snap['benign_count']}, rev={snap['revocations_count']})"
        )
        with tempfile.TemporaryDirectory(prefix="komainu_av_sync_snap_") as td:
            tdir = Path(td)
            files = snap["files"]
            ben_gz, ben_json = tdir / "benign.json.gz", tdir / "benign.json"
            mal_gz, mal_json = tdir / "malware.json.gz", tdir / "malware.json"
            rev_txt = tdir / "revocations.txt"

            http_download_verified(
                base_url, f"/komainu-av/store/snapshots/{snap_epoch}/benign.json.gz",
                ben_gz, files["benign.json.gz"]["sha256"], api_key,
            )
            http_download_verified(
                base_url, f"/komainu-av/store/snapshots/{snap_epoch}/malware.json.gz",
                mal_gz, files["malware.json.gz"]["sha256"], api_key,
            )
            http_download_verified(
                base_url, f"/komainu-av/store/snapshots/{snap_epoch}/revocations.txt",
                rev_txt, files["revocations.txt"]["sha256"], api_key,
            )
            decompress_gz(ben_gz, ben_json)
            decompress_gz(mal_gz, mal_json)
            ben_gz.unlink()
            mal_gz.unlink()

            run_cli(
                cli_bin,
                ["store", "import", "--manifest", str(ben_json), "--manifest", str(mal_json), *store_args],
                dry_run=dry_run,
            )
            clean_rev = tdir / "revocations.clean.txt"
            if prepare_clean_revocations(rev_txt, clean_rev) > 0:
                run_cli(
                    cli_bin,
                    ["store", "revoke", "--ids-file", str(clean_rev), "--reason", f"feed snapshot {snap_epoch}", *store_args],
                    dry_run=dry_run,
                )

        local_seq = int(snap.get("covers_delta_seq", 0))
        local_snap = snap_epoch
        if not dry_run:
            state["store_snapshot_epoch"] = snap_epoch
            state["store_delta_seq"] = local_seq
            state["store_synced_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        log(f"[store] snapshot epoch={snap_epoch} naimportován (pokrývá delta_seq={local_seq})")
        did_change = True

    if latest_seq <= local_seq:
        if not did_change:
            log(f"[store] aktuální (snapshot={local_snap}, delta_seq={local_seq})")
        return did_change

    applied = 0
    for seq in range(local_seq + 1, latest_seq + 1):
        dmeta = deltas_by_seq.get(seq)
        if dmeta is None:
            raise RuntimeError(f"chybí delta seq={seq} v current.json")
        log(f"[store] aplikuji deltu seq={seq} (refs={dmeta['references']}, rev={dmeta['revocations']})")
        with tempfile.TemporaryDirectory(prefix="komainu_av_sync_delta_") as td:
            tdir = Path(td)
            files = dmeta["files"]
            man_gz, man_json = tdir / "manifest.json.gz", tdir / "manifest.json"
            rev_txt = tdir / "revocations.txt"

            http_download_verified(
                base_url, f"/komainu-av/store/deltas/{seq}/manifest.json.gz",
                man_gz, files["manifest.json.gz"]["sha256"], api_key,
            )
            http_download_verified(
                base_url, f"/komainu-av/store/deltas/{seq}/revocations.txt",
                rev_txt, files["revocations.txt"]["sha256"], api_key,
            )
            if int(dmeta.get("references", 0)) > 0:
                decompress_gz(man_gz, man_json)
                run_cli(
                    cli_bin,
                    ["store", "import", "--manifest", str(man_json), *store_args],
                    dry_run=dry_run,
                )
            clean_rev = tdir / "revocations.clean.txt"
            if prepare_clean_revocations(rev_txt, clean_rev) > 0:
                run_cli(
                    cli_bin,
                    ["store", "revoke", "--ids-file", str(clean_rev), "--reason", f"feed delta {seq}", *store_args],
                    dry_run=dry_run,
                )
        if not dry_run:
            state["store_delta_seq"] = seq
            state["store_synced_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        applied += 1

    log(f"[store] aplikováno {applied} delt (nově delta_seq={latest_seq})")
    return did_change or applied > 0


def sync_model(cfg: dict, state: dict, api_key: str, dry_run: bool) -> bool:
    base_url = cfg["base_url"]
    cli_bin = cfg.get("komainu_av_bin") or cfg.get("sylence_bin") or "/usr/local/bin/komainu-av"
    models_dir = cfg.get("models_dir")
    trust_store = cfg.get("trust_store")
    allow_unsigned = bool(cfg.get("allow_unsigned_model", False))

    try:
        cur = http_get_json(base_url, "/komainu-av/models/current", api_key)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            log("[model] na serveru zatím není publikován žádný model (404)")
            return False
        raise

    version = cur["version"]
    sig_status = cur.get("signature_status", "unsigned_dev")
    local_ver = state.get("model_version")
    local_digest = state.get("model_digest")

    if version == local_ver and cur.get("model_digest") == local_digest:
        log(f"[model] aktuální (version={version}, sig={sig_status})")
        return False

    if sig_status != "signed" and not allow_unsigned:
        log(
            f"[model] přeskakuji nepodepsaný bundle version={version} (sig={sig_status}); "
            "pro audit-only povolte `allow_unsigned_model: true`"
        )
        return False

    log(f"[model] stahuji model version={version} (schema={cur.get('store_feature_schema')}, sig={sig_status})")
    with tempfile.TemporaryDirectory(prefix="komainu_av_sync_model_") as td:
        tdir = Path(td)
        for fmeta in cur["files"]:
            fname = fmeta["name"]
            dst = tdir / fname
            http_download_verified(
                base_url, f"/komainu-av/models/{version}/{fname}",
                dst, fmeta["sha256"], api_key,
            )
            os.chmod(dst, 0o444)

        args = ["model", "install", str(tdir)]
        if models_dir:
            args += ["--models-dir", models_dir]
        if trust_store:
            args += ["--trust-store", trust_store]
        if sig_status != "signed" and allow_unsigned:
            args.append("--allow-unsigned")
        run_cli(cli_bin, args, dry_run=dry_run)

    if not dry_run:
        state["model_version"] = version
        state["model_digest"] = cur.get("model_digest")
        state["model_synced_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if cfg.get("restart_scanner_on_model_update", False):
            svc = cfg.get("scanner_service", "komainu-av-scanner.service")
            log(f"[model] restartuji {svc} pro načtení nového bundlu…")
            proc = subprocess.run(["systemctl", "restart", svc], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                log(f"[WARN] restart {svc} selhal (rc={proc.returncode}): {proc.stderr.strip()}")
    log(f"[model] nainstalována verze {version}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Komainu AV HTTP sync agent (Reference Store + ML model)")
    ap.add_argument("--config", default="/etc/komainu-av/sync.json")
    ap.add_argument("--only", choices=("all", "store", "model"), default="all")
    ap.add_argument("--dry-run", action="store_true", help="Stáhne a ověří SHA-256, ale nevolá komainu-av CLI")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    api_key = _api_key(cfg)
    state_path = Path(cfg.get("state_file", "/var/lib/komainu-av/sync-state.json"))
    state = load_state(state_path)

    changed = False
    if args.only in ("all", "store"):
        changed |= sync_store(cfg, state, api_key, dry_run=args.dry_run)
        if changed and not args.dry_run:
            save_state(state_path, state)
    if args.only in ("all", "model"):
        m_changed = sync_model(cfg, state, api_key, dry_run=args.dry_run)
        if m_changed and not args.dry_run:
            save_state(state_path, state)


if __name__ == "__main__":
    main()
