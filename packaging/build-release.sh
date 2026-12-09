#!/bin/sh
# Komainu AV — sestavení balíčku pro serverový pilot.
#
#   packaging/build-release.sh [TARGET] [--bundle DIR]
#
# TARGET je Rust target (výchozí x86_64-unknown-linux-gnu; staticky pro libovolnou
# distribuci x86_64-unknown-linux-musl). Výstup: dist/komainu-av-<verze>-<target>.tar.gz
# se SHA256SUMS. Balíček obsahuje jen daemon, scanner, CLI, jednotky a komainu-av-sync;
# UI ani trénink ne.
#
# --bundle DIR přibalí Datový balík pro free distribuci: DIR musí obsahovat
# models/ (soubory bundlu) a references.db (referenční store). Bez --bundle
# zůstává balíček pilotní — model a store se stahují přes komainu-av-sync.
set -eu

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TARGET=""
BUNDLE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --bundle) BUNDLE=${2:?--bundle potřebuje adresář}; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        -*) echo "build-release.sh: neznámý argument $1" >&2; exit 2 ;;
        *) TARGET=$1 ;;
    esac
    shift
done
TARGET=${TARGET:-x86_64-unknown-linux-gnu}
if [ -n "$BUNDLE" ]; then
    [ -d "$BUNDLE/models" ] || { echo "build-release.sh: --bundle: chybí $BUNDLE/models" >&2; exit 1; }
    [ -f "$BUNDLE/references.db" ] || { echo "build-release.sh: --bundle: chybí $BUNDLE/references.db" >&2; exit 1; }
    [ -n "$(ls -A "$BUNDLE/models" 2>/dev/null)" ] || { echo "build-release.sh: --bundle: $BUNDLE/models je prázdný" >&2; exit 1; }
fi
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO/crates/komainu-avd/Cargo.toml" | head -1)
[ -n "$VERSION" ] || VERSION=$(cd "$REPO" && cargo metadata --no-deps --format-version 1 \
    | python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]=="komainu-avd"))')
REV=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
NAME="komainu-av-$VERSION-$REV-$TARGET"
# Bundlovaný free artefakt je jiný balíček než pilotní — nesmí ho přepsat.
[ -z "$BUNDLE" ] || NAME="$NAME-bundled"
OUT="$REPO/dist/$NAME"

cd "$REPO"
# rustc vypaluje do binárky panic lokace závislostí (~/.cargo/registry)
# a stdlib (~/.rustup/toolchains) i při strip = "symbols". Veřejný release
# nesmí nést cestu k domovu stavitele, takže se mapují na neutrální prefixy.
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}
RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$REPO=/build --remap-path-prefix=$CARGO_HOME=/cargo --remap-path-prefix=$RUSTUP_HOME=/rustup"
export RUSTFLAGS
cargo build --release --locked --target "$TARGET" -p komainu-avd -p komainu-av-scanner -p komainu-av-cli

rm -rf "$OUT"
mkdir -p "$OUT/bin" "$OUT/systemd" "$OUT/packaging" "$OUT/services/komainu-av-sync" "$OUT/docs"
for b in komainu-avd komainu-av-scanner komainu-av; do
    install -m 0755 "target/$TARGET/release/$b" "$OUT/bin/$b"
    # Gate: osobní cesta v binárce je osobní identifikátor ve veřejném releasu.
    if grep -aq -- "$HOME" "$OUT/bin/$b"; then
        echo "build-release.sh: $b nese cestu stavitele ($HOME) — selhal remap prefixů" >&2
        exit 1
    fi
done
cp systemd/komainu-avd.service systemd/komainu-av-scanner.service \
   systemd/komainu-av-index-build.service systemd/komainu-av-index-build.timer "$OUT/systemd/"
cp -r packaging/komainu-av.toml packaging/sync.json packaging/sysusers.d packaging/tmpfiles.d "$OUT/packaging/"
cp services/komainu-av-sync/komainu-av-sync.py services/komainu-av-sync/komainu-av-sync.service \
   services/komainu-av-sync/komainu-av-sync.timer "$OUT/services/komainu-av-sync/"
cp docs/limitations.md "$OUT/docs/"
# Interní dokumentace serverového pilotu ve veřejném exportu chybí.
[ ! -f docs/server-pilot.md ] || cp docs/server-pilot.md "$OUT/docs/"
if [ -n "$BUNDLE" ]; then
    mkdir -p "$OUT/bundle/models"
    cp -r "$BUNDLE/models/." "$OUT/bundle/models/"
    cp "$BUNDLE/references.db" "$OUT/bundle/references.db"
    # Veřejný free balíček nesmí instalovat nepodepsané bundly. Pilotní
    # sync.json má allow_unsigned_model: true kvůli vývojovému bundlu.
    python3 - "$OUT/packaging/sync.json" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as fh:
    cfg = json.load(fh)
cfg["allow_unsigned_model"] = False
with open(path, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
PY
    echo "build-release.sh: přibalen Datový balík (model + referenční store)"
fi
install -m 0755 packaging/install.sh packaging/uninstall.sh "$OUT/"
printf '%s\n' "komainu-av $VERSION ($REV), target $TARGET, sestaveno $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/VERSION"

(cd "$OUT" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
tar -C "$REPO/dist" -czf "$REPO/dist/$NAME.tar.gz" "$NAME"
(cd "$REPO/dist" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
echo "hotovo: dist/$NAME.tar.gz"
