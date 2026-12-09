#!/bin/sh
# Komainu AV — odinstalace serverového pilotu.
#
#   ./uninstall.sh [--purge]
#
# Zastaví a odstraní služby, binárky a jednotky. Data (/var/lib/komainu-av: store, události,
# karanténa) a konfigurace (/etc/komainu-av) zůstávají; --purge je smaže také.
set -eu

PURGE=0
[ "${1:-}" = "--purge" ] && PURGE=1
[ "$(id -u)" -eq 0 ] || { echo "uninstall.sh: spusť jako root" >&2; exit 1; }

units="komainu-avd.service komainu-av-scanner.service komainu-av-sync.timer komainu-av-sync.service komainu-av-index-build.timer komainu-av-index-build.service"
for u in $units; do
    systemctl disable --now "$u" 2>/dev/null || true
    rm -f "/etc/systemd/system/$u"
done
systemctl daemon-reload
rm -f /usr/local/bin/komainu-avd /usr/local/bin/komainu-av-scanner /usr/local/bin/komainu-av
rm -rf /opt/komainu-av-sync
rm -f /etc/tmpfiles.d/komainu-av.conf /etc/sysusers.d/komainu-av.conf

if [ "$PURGE" -eq 1 ]; then
    rm -rf /var/lib/komainu-av /etc/komainu-av
    echo "uninstall.sh: odstraněno včetně dat a konfigurace (uživatel komainu-av-scanner zůstává, userdel ručně)"
else
    echo "uninstall.sh: odstraněno; data v /var/lib/komainu-av a konfigurace v /etc/komainu-av zůstaly"
fi
