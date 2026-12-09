#!/bin/sh
# Komainu AV — instalace z rozbaleného balíčku (README.md).
#
#   ./install.sh [--enable] [--destdir DIR]
#
# Bez --enable jen nainstaluje soubory, založí uživatele a adresáře a vypíše další kroky.
# --enable spustí scanner, daemon a timery; odmítne, dokud neexistuje referenční store
# (vytvoří ho první běh komainu-av-sync, nebo bundlovaný snapshot v balíčku).
# --destdir nainstaluje do adresáře (test balíčku, nic nespouští a nevyžaduje root).
# Existující konfiguraci ani data nikdy nepřepisuje.
#
# Obsahuje-li balíček bundle/ (model + references.db), nainstaluje se jako free
# snapshot — jen pokud cílové soubory chybí — a postaví se index. Aktualizace
# pak řeší komainu-av-sync s API klíčem.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DESTDIR=""
ENABLE=0
BUNDLED_STORE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --enable) ENABLE=1 ;;
        --destdir) DESTDIR=${2:?--destdir potřebuje adresář}; shift ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "install.sh: neznámý argument $1" >&2; exit 2 ;;
    esac
    shift
done

say() { printf '%s\n' "komainu-av-install: $*"; }
die() { printf '%s\n' "komainu-av-install: CHYBA: $*" >&2; exit 1; }

if [ -z "$DESTDIR" ]; then
    [ "$(id -u)" -eq 0 ] || die "spusť jako root (nebo --destdir pro test)"
    [ -d /run/systemd/system ] || die "systém neběží pod systemd (Alpine/OpenRC zatím nepodporujeme)"
    kver=$(uname -r | cut -d. -f1-2)
    if [ "${kver%%.*}" -lt 5 ]; then
        die "jádro $kver: FAN_OPEN_EXEC_PERM potřebuje Linux 5.0 nebo novější"
    fi
fi

for f in bin/komainu-avd bin/komainu-av-scanner bin/komainu-av systemd/komainu-avd.service \
         systemd/komainu-av-scanner.service packaging/komainu-av.toml; do
    [ -e "$HERE/$f" ] || die "v balíčku chybí $f"
done
if [ -f "$HERE/SHA256SUMS" ] && command -v sha256sum >/dev/null 2>&1; then
    (cd "$HERE" && sha256sum -c --quiet SHA256SUMS) || die "kontrolní součty balíčku nesedí"
fi

inst() { # mode src dst
    install -D -m "$1" "$2" "$DESTDIR$3"
}

say "binárky do /usr/local/bin"
inst 0755 "$HERE/bin/komainu-avd" /usr/local/bin/komainu-avd
inst 0755 "$HERE/bin/komainu-av-scanner" /usr/local/bin/komainu-av-scanner
inst 0755 "$HERE/bin/komainu-av" /usr/local/bin/komainu-av

say "systemd jednotky, uživatelé a adresáře"
for unit in komainu-avd.service komainu-av-scanner.service komainu-av-index-build.service komainu-av-index-build.timer; do
    inst 0644 "$HERE/systemd/$unit" "/etc/systemd/system/$unit"
done
inst 0644 "$HERE/packaging/sysusers.d/komainu-av.conf" /etc/sysusers.d/komainu-av.conf
inst 0644 "$HERE/packaging/tmpfiles.d/komainu-av.conf" /etc/tmpfiles.d/komainu-av.conf

say "komainu-av-sync do /opt/komainu-av-sync"
inst 0755 "$HERE/services/komainu-av-sync/komainu-av-sync.py" /opt/komainu-av-sync/komainu-av-sync.py
inst 0644 "$HERE/services/komainu-av-sync/komainu-av-sync.service" /etc/systemd/system/komainu-av-sync.service
inst 0644 "$HERE/services/komainu-av-sync/komainu-av-sync.timer" /etc/systemd/system/komainu-av-sync.timer

config_once() { # src dst
    if [ -e "$DESTDIR$2" ]; then
        inst 0644 "$1" "$2.new"
        say "$2 už existuje, ponechávám ho; nová verze je v $2.new"
    else
        inst 0644 "$1" "$2"
    fi
}
install_bundle() { # free snapshot z balíčku; existující data nikdy nepřepisuje
    [ -d "$HERE/bundle" ] || return 0
    say "bundlovaný model a referenční store (free snapshot)"
    install -d -m 0750 "$DESTDIR/var/lib/komainu-av/models"
    install -d -m 0750 "$DESTDIR/var/lib/komainu-av/references"
    for f in "$HERE"/bundle/models/*; do
        [ -f "$f" ] || continue
        dst="/var/lib/komainu-av/models/$(basename "$f")"
        if [ -e "$DESTDIR$dst" ]; then
            say "$dst už existuje, snapshot nepřepisuji"
        else
            inst 0444 "$f" "$dst"
        fi
    done
    if [ -e "$DESTDIR/var/lib/komainu-av/references/references.db" ]; then
        say "references.db už existuje, snapshot nepřepisuji"
    else
        inst 0640 "$HERE/bundle/references.db" /var/lib/komainu-av/references/references.db
        BUNDLED_STORE=1
    fi
    # Scanner čte store i modely přes skupinu komainu-av (tmpfiles.d).
    if [ -z "$DESTDIR" ] && getent group komainu-av >/dev/null 2>&1; then
        chgrp komainu-av "$DESTDIR/var/lib/komainu-av/references/references.db"
        chgrp komainu-av "$DESTDIR"/var/lib/komainu-av/models/*
    fi
}

config_once "$HERE/packaging/komainu-av.toml" /etc/komainu-av/komainu-av.toml
config_once "$HERE/packaging/sync.json" /etc/komainu-av/sync.json
install -d -m 0755 "$DESTDIR/etc/komainu-av/keys"

if grep -Eq '^[[:space:]]*mode[[:space:]]*=[[:space:]]*"enforce"' "$DESTDIR/etc/komainu-av/komainu-av.toml"; then
    say "POZOR: /etc/komainu-av/komainu-av.toml má mode = \"enforce\"; pilot má běžet v auditu"
fi

if [ -n "$DESTDIR" ]; then
    install_bundle
    say "instalace do $DESTDIR hotová (nic se nespouštělo)"
    exit 0
fi

systemd-sysusers /etc/sysusers.d/komainu-av.conf
systemd-tmpfiles --create /etc/tmpfiles.d/komainu-av.conf
systemctl daemon-reload
install_bundle

STORE=/var/lib/komainu-av/references/references.db
if [ "$BUNDLED_STORE" -eq 1 ] && [ ! -f /var/lib/komainu-av/references/references.idx ]; then
    say "stavím index z bundlovaného store (desítky sekund, ~1,7 GB RSS)"
    /usr/local/bin/komainu-av index build
fi
if [ "$ENABLE" -eq 1 ]; then
    [ -f "$STORE" ] || die "chybí $STORE: nejdřív jednou spusť komainu-av-sync (README.md)"
    systemctl enable --now komainu-av-scanner.service komainu-avd.service
    systemctl enable --now komainu-av-sync.timer komainu-av-index-build.timer
    say "spuštěno; ověř: komainu-av doctor && komainu-av status"
elif [ -d "$HERE/bundle" ]; then
    cat <<EOF
komainu-av-install: soubory nainstalované, nic neběží. Datový balík je nainstalován.
  spuštění:   $HERE/install.sh --enable
  aktualizace modelu a store (Pro, API klíč z komainu.one): viz README.md
EOF
else
    cat <<EOF
komainu-av-install: soubory nainstalované, nic neběží. Další kroky (README.md):
  1. API klíč:   install -m 0600 /dev/null /etc/komainu-av/sync.env
                 a zapiš do něj KOMAINU_API_KEY=...
  2. první sync: set -a; . /etc/komainu-av/sync.env; set +a
                 python3 /opt/komainu-av-sync/komainu-av-sync.py --config /etc/komainu-av/sync.json
  3. spuštění:   $HERE/install.sh --enable
EOF
fi
