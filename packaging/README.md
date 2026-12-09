# `packaging/` — balíček a veřejný export

- `build-release.sh` — tarball serverového pilotu (binárky, jednotky, konfigurace).
- `install.sh` / `uninstall.sh` — instalace z rozbaleného balíčku.
- `export_public.py` — jednorázový export čisté veřejné části repa (bez git historie).

## Veřejný export (`export_public.py`)

Exportuje jen produktovou část: `crates/`, `systemd/`, `packaging/`,
`services/komainu-av-sync/`, `tests/golden_digests/`, `Cargo.toml`, `Cargo.lock`,
`README.md`, `.gitignore` a `docs/limitations.md`. Vynechává `training/`, `docs/`
(kromě limitations), `SSDEEP-ML/`, `services/sylence-feed/`, `services/sylence-harvester/`,
výzkumné harnessy (`crates/*/examples/`, testy `eval_*`, `bench_*`, `zz_*`) a testy
se soukromými fixtures (`bundle_parity`, `corpus_recall`, `layer_b/c_golden_parity`,
`phase7_bundle`, `phase7c_bundle`, `production_bundle_guard`). Publikační tooling
(`export_public.py`, `test_export_public.py`) se do exportu nekopíruje.

```bash
# kontrola bez vydání (sestaví strom v dočasném adresáři a spustí audit)
python3 packaging/export_public.py --dry-run

# export commitnutého stavu + binární bundle jako testovací fixture + ověření buildu
python3 packaging/export_public.py --ref HEAD --out /cesta/kav-public \
    --model-bundle /cesta/k/bundlu-bin --verify

# pracovní strom včetně nekommitnutých změn (např. před commitem)
python3 packaging/export_public.py --worktree --out /cesta/kav-public \
    --model-bundle /cesta/k/bundlu-bin --verify
```

Výstup je čerstvý git repo s **jedním commitem** a žádnou historií. Skript nikdy
nepushuje; publikování na GitHub je samostatné rozhodnutí vydavatele.

### Audit (fail-closed)

Export se vydá jen když audit projde. Kontroluje:

- interní identifikátory v **každém** souboru (i binárním): názvy interních
  hostitelů, interní GitLab, organizace a produkční IP rozsah, osobní cesty
  z domácího adresáře, názvy interních databází, bloky privátních klíčů
  a tokeny (`sk-…`, `ghp_…`, `github_pat_…`, `xox…`). Konkrétní vzory jsou
  v `FORBIDDEN` ve `export_public.py` — záměrně je neopisujeme do dokumentace,
  která sama do exportu jde;
- čitelné boční modely (`sylence_store_model.json`, `sylence_veto_model.json`) —
  ven smí jen binární podoba;
- odkazy do soukromého `training/` stromu ve fixture bundlu (provenance);
- symlinky, junk adresáře (`target/`, `__pycache__/`, `.git/`), cesty mimo povolený
  rozsah a soubory, které měly být vynechané.

Cílový adresář musí být prázdný nebo neexistovat, nesmí být symlink ani ležet
uvnitř zdrojového repa. Zapisuje se atomicky (staging vedle cíle → `os.replace`),
takže neúspěšný audit nezanechá poloviční export.

### Model bundle a testy

`--model-bundle DIR` přijme **jen binární bundle** (boční modely `.bin`); JSON
variantu odmítne s odkazem na konvertor:

```bash
cargo run --release -p komainu-av-ml --bin komainu_av_convert_bundle -- \
    training/export /cesta/k/bundlu-bin
```

Bundle se vloží do `tests/fixtures/model_bundle` a generovaná GitHub Actions CI
(`.github/workflows/ci.yml`) na něj nastaví `KOMAINU_AV_TEST_BUNDLE`, takže
`cargo test --workspace` běží i ve veřejném stromu bez `training/`. Bez
`--model-bundle` nelze `--verify` — testy šablonového bundlu by neměly co načíst.

Z manifestu fixture export odstraní **dokumentační provenance**: odkazy do
soukromého stromu (`evaluation`, `training`), názvy korpusů a splitů
(`training_corpus`, `idf_source`, `platt_calibration`), top-level `provenance`
a dovětek `(see …)` u `payload.format`. Nosná pole (identita, policy, prahy,
koeficienty, SHA-256) zůstávají, takže **identita bundlu se nemění** a loader
skóruje stejně — ověřeno na produkčních vahách: `sha256:2fd40cb5…` před i po,
`komainu-av model install` hlásí `installed: true`, `audit_only`. Podepsaný
bundle export odmítne (odstranění provenance by zneplatnilo podpis); audit
následně kontroluje, že ve fixture nezůstal žádný odkaz do `training/` stromu.

### Co zůstává na rozhodnutí vydavatele

- **Licence**: v repu není `LICENSE`; skript ji nevymýšlí. Doplň `--license FILE`.
- **Veřejné README**: výchozí je README z repa, které odkazuje i na neexportované
  `docs/`. Vlastní verzi dej přes `--readme FILE`.

Testy skriptu (offline, syntetický strom): `python3 packaging/test_export_public.py`.