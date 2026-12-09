# Golden digests pro sylence-digest

`vectors.json` obsahuje digesty a `fuzzy_compare` skóre vyrobené **oficiálním
ssdeep 2.14.1** (release tarball + statická libfuzzy), ne naší rustovou
implementací. Rust golden test (`crates/sylence-digest/tests/golden.rs`)
ssdeep nevolá: stejné vstupy vygeneruje deterministicky v Rustu, ověří jejich
SHA-256 proti `vectors.json` a teprve pak porovná digesty a skóre portu.

## Soubory

- `vectors.json` — 21 vstupů (velikost, SHA-256, oficiální digest) a 19 párů
  pro `fuzzy_compare` (digesty + oficiální skóre 0–100),
- `generate_inputs.py` — deterministický generátor vstupů (xorshift64* a LCG
  s pevnými seedy); identická logika je v rustovém testu,
- `regenerate.sh` — plná regenerace vektorů oficiálním nástrojem.

## Regenerace

```bash
./regenerate.sh   # potřebuje curl, tar, gcc, autotools, python3
```

Skript stáhne oficiální tarball ssdeep 2.14.1, lokálně ho zkompiluje
(nic z GPLv2 kódu se nedostane do repozitáře — pouze vygenerovaná JSON data),
vygeneruje vstupy a zapíše nový `vectors.json`.

## Licence a provenience

- Do repozitáře se ukládají pouze **data** (digesty, skóre, tabulka vstupů);
  algoritmus portu je v `crates/sylence-digest` implementován v Rustu dle
  veřejně popsaného chování ssdeep — viz `docs/adr/0002-libfuzzy-ssdeep.md`.
- `sum_table.rs` (předpočítaná FNV substituční tabulka) je matematická
  tabulka přenesená z `sum_table.h` ssdeep 2.14.1; jde o mechanicky
  vygenerovaná data bez tvořivého výrazu.
