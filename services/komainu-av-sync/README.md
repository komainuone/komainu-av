# `komainu-av-sync` — klientská synchronizace Reference Store a ML modelu

Lehký klientský agent (čistá stdlib Pythonu 3, žádné externí knihovny), který na chráněném Linuxu stahuje aktualizace z `https://service.komainu.one/komainu-av/...` a předává je oficiálnímu `komainu-av` CLI.

`komainu-avd` ani `komainu-av-scanner` tak nikdy nepotřebují přístup na síť ani k PostgreSQL.

## Instalace na chráněném serveru

```bash
install -d -m 0755 /opt/komainu-av-sync /etc/komainu-av
install -m 0755 services/komainu-av-sync/komainu-av-sync.py /opt/komainu-av-sync/komainu-av-sync.py
install -m 0644 services/komainu-av-sync/sync.json.example /etc/komainu-av/sync.json
cat <<'EOF' > /etc/komainu-av/sync.env
KOMAINU_API_KEY=<váš-api-klíč>
EOF
chmod 0600 /etc/komainu-av/sync.env

install -m 0644 services/komainu-av-sync/komainu-av-sync.service /etc/systemd/system/
install -m 0644 services/komainu-av-sync/komainu-av-sync.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now komainu-av-sync.timer
```

## Ruční spuštění a test

```bash
# Dry-run (stáhne a ověří SHA-256 bez zápisu do store/modelu)
set -a && source /etc/komainu-av/sync.env && set +a
python3 /opt/komainu-av-sync/komainu-av-sync.py --config /etc/komainu-av/sync.json --dry-run

# Synchronizovat jen Reference Store
python3 /opt/komainu-av-sync/komainu-av-sync.py --config /etc/komainu-av/sync.json --only store

# Synchronizovat jen ML model
python3 /opt/komainu-av-sync/komainu-av-sync.py --config /etc/komainu-av/sync.json --only model
```

## Bezpečnostní chování

- Každý stažený `.json.gz`, `revocations.txt` a soubor ML bundlu se před použitím kontroluje proti SHA-256 v `current.json`.
- **ML model:** výchozí `allow_unsigned_model: false` instaluje **jen Ed25519 podepsané bundly** ověřené proti `/etc/komainu-av/keys/trust-store.json`. Pro nasazení vývojového `unsigned_dev` bundlu (vždy jen `audit_only`) je nutné explicitně nastavit `allow_unsigned_model: true`.
- Reference Store se ve workeru `komainu-av-scanner` projeví okamžitě při dalším skenu bez restartu; při výměně ML modelu `komainu-av-sync` volitelně restartuje `komainu-av-scanner.service` (start trvá `0,2–0,6 s` s `references.idx`).
- **Binární boční modely:** bundle může místo JSON vah nést `komainu_av_store.bin` / `komainu_av_veto.bin` (formáty KAVS/KAVV). Klient je vůči formátu agnostický — stáhne každý soubor uvedený v `current.json` a ověří jeho SHA-256; binární podobu načte až `komainu-av-ml` a skóre je bitově stejné jako z JSON. Pozor: převod JSON → binární zneplatní podpis bundlu, takže převedený bundle je `unsigned_dev` (audit-only) a klient ho bez `allow_unsigned_model: true` odmítne.
