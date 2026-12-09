# Limity Komainu AV (MVP)

Tento dokument vymezuje, co Komainu AV **je** a co **není**, aby nikdo
nepřeceňoval ochranu, kterou poskytuje (specifikace §1, §2, §13).

## Komainu AV JE

- **Pre-execution scanner pro Linux.** Kontroluje spustitelný soubor přes
  file descriptor v momentě `FAN_OPEN_EXEC_PERM`, tedy před tím, než jádro
  proces spustí.
- **Detektor známých variant.** Rozpoznává škodlivé varianty podle ssdeep
  podobnosti vůči podepsaným referencím a podle striktně ssdeep-only ML
  modelů.
- **Poctivý indikátor.** Nejistý výsledek je `UNKNOWN` nebo `ABSTAIN`,
  nikoli vynucené „bezpečný“/„malware“. Prázdný retrieval je legitimní
  výsledek.
- **Lokální systém.** Žádný povinný cloud, žádný implicitní upload souborů,
  žádná externí telemetrie; síťová volání nejsou součástí scan cesty.

## Komainu AV NENÍ

- **Ochrana proti fileless útokům.** Útok, který nikdy nespouští nový
  soubor (interpretry, injektáž do běžících procesů, skripty spouštěné
  existujícím interpretorem mimo sledované objekty), pre-execution gate
  nevidí.
- **Ochrana proti probíhající kompromitaci.** Pokud útočník již běží s
  oprávněními uživatele, může čekat na vypnutí ochrany, těžit pomocí
  již spuštěných procesů nebo se snažit ochranu obejít.
- **Ochrana proti kompromitaci jádra.** Útočník ovládající jádro
  (rootkit v kernelu, zranitelnosti s privilegiemi jádra) vidí a ovládá
  i sensor. Komainu AV nemá vlastní kernel modul ani BPF LSM enforcement.
- **EDR/SOC platforma.** Chybí behaviorální analýza, síťová detekce,
  incident response, vzdálená správa.
- **Slib detekce zero-day.** `DIRECT_SUSPICIOUS` a `UNKNOWN` jsou informace
  k rozhodnutí, ne důkaz. Žádná publikovaná čísla detekce bez datasetu,
  pracovního bodu, prevalence a intervalu jistoty (§13).
- **Antivirus s automatickým odstraněním rootkitu.** Karanténa je
  nejnižší-oprávněný přesun s manifestem; čištění kompromitovaného systému
  je mimo rozsah.

## Provozní limity

- **Výchozí režim je `audit`.** Produkční `enforce` blokuje na ML verdiktu
  pouze s kalibrovaným modelem (manifest s kalibrací, evaluací a schválenými
  prahy). Vývojové nepodepsané modely jsou audit-only (§5, §8).
- **Pokrytí senzoru = souborové systémy připojené při startu daemonu.** Daemon značí
  každý souborový systém zvlášť (`FAN_MARK_FILESYSTEM`), takže vidí spuštění i z `/tmp`,
  `/dev/shm` nebo oddělené `/home`, a to i z jiných mount namespace. Souborový systém
  připojený až za běhu (USB, automount, overlay později spuštěného kontejneru) se označí
  až po restartu. Co je značené, ukazuje `komainu-av doctor` (kontrola `sensor`).
- **Benigní shoda není certifikát bezpečnosti.** `BENIGN_SIMILAR` znamená
  podobnost k benigním referencím, ne záruku.
- **Neexistuje univerzální práh 0.5.** Všechny prahy jsou součástí
  podepsaného model/policy manifestu (§5).
- **Produkční updater zatím není.** Bezpečnostní návrh aktualizace modelů
  a referencí přijde před nasazením (§2); do té doby jsou změny ruční a
  auditované.

## Provozní poznámky k prostředí (stav 18. 11. 2026)

- Ověřený toolchain: `rustc 1.100.0` / `cargo 1.100.0`; CI image
  `rust:1.100.0`.
- `ssdeep` CLI ani `libfuzzy` nejsou na vývojovém stroji v PATH — pro Fázi 1
  to není bloker: digest i `fuzzy_compare` implementuje čistě rustový port
  v `komainu-av-digest`, ověřený golden testy proti oficiálnímu ssdeep 2.14.1
  (ADR-0002). Oficiální tarball se sestavuje jen lokálně při regeneraci
  golden vektorů.

## Kdy ochrana nemluví

Verdikt může být ovlivněn degradací (worker nedostupný, model invalidní,
reference nedostupné). Takový stav je vždy auditovaný, nese reason kód a
v CLI/UI se zobrazuje jako `ATTENTION` nebo `UNPROTECTED` — nikdy jako
`PROTECTED` (§1, §11).
