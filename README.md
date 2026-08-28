# fb-core-pilot

**Anatomie du domaine flow-based — Core CCR.** Pilote d'ingestion et de profilage
des données publiées par JAO.

Question de recherche : *quels éléments de réseau contraignent effectivement le
marché day-ahead européen, à quelle fréquence, et pour quelle valeur ?*

Ce dépôt couvre l'étape 1 du projet : télécharger un mois, comprendre ce qu'on a,
et écrire le dictionnaire de données. Aucune analyse à ce stade.

---

## Démarrage

```bash
uv sync                      # crée .venv et installe tout
cp .env.example .env         # puis renseignez ENTSOE_API_KEY (JAO ne demande rien)

uv run fbpilot plan          # ce qui serait téléchargé, sans rien télécharger
uv run fbpilot fetch         # ingestion (reprend où elle s'était arrêtée)
uv run fbpilot status        # état du manifeste
uv run fbpilot profile       # génère reports/01_dictionnaire_donnees.md
uv run fbpilot analyze       # génère reports/02_analyses_pilote.md + figures
uv run fbpilot dashboard     # tableau de bord Streamlit, http://localhost:8501
uv run pytest                # tests de la couche de normalisation
```

Premier réflexe : lancer `plan` avant `fetch`. Il affiche le périmètre et le
nombre de tâches restantes sans consommer une seule requête.

Pour un essai minimal sur une journée :

```bash
uv run fbpilot fetch --days 2025-05-14 --datasets shadow_prices
uv run fbpilot peek shadow_prices --day 2025-05-14
```

---

## Périmètre du pilote

Défini dans `config.toml`, et nulle part ailleurs.

- **Mois principal : mai 2025.** Choisi délibérément *avant* le passage au pas de
  15 minutes (1ᵉʳ octobre 2025) et *avant* l'AHC Core (11 juin 2026). Schéma
  stable, granularité horaire, aucune rupture à gérer pour un premier tour.
- **Sondes : deux week-ends de changement d'heure.** Mars 2025 (journée à 23 h,
  granularité horaire) et octobre 2025 (journée à 25 h **et** granularité
  15 minutes). On rencontre les deux pièges dès le pilote, pendant qu'il est
  encore bon marché de réécrire le pipeline.

---

## Architecture

```
config.toml              tout le périmètre, aucune valeur en dur ailleurs
src/fbpilot/
  config.py              chargement typé de la configuration + .env
  cli.py                 plan / fetch / status / profile / peek / analyze
  ingest/
    _time.py             frontière de journée, partagée JAO + ENTSO-E
    jao_client.py        enveloppe jao-py, gestion des deux sources
    entsoe_client.py     enveloppe entsoe-py, une zone à la fois
    run.py               boucle jour × dataset, écriture Parquet
    manifest.py          journal JSONL, reprise sur incident
  normalize/
    schema.py            nommage, temps, identité des CNEC (JAO seul, pour l'instant)
  qa/
    profile.py           dictionnaire de données automatique
  analysis/
    concentration.py     A1 — Lorenz, Gini, HHI, palmarès, par GRT
    value.py              A3 (prix ombres) et A5 (RAM, AMR)
    figures.py             figures du rapport Markdown statique
    report.py               orchestration de `fbpilot analyze`
  dashboard/
    app.py                six onglets, cache calé sur le manifeste
    data.py                 chargement mis en cache, invalidation automatique
    geo.py                   coordonnées de zones, adjacence, figure Plotly
data/raw/                dépôt fidèle, jamais versionné
reports/                 livrables Markdown
```

**Règle structurante : `data/raw` est un dépôt fidèle.** On y écrit ce que l'API a
renvoyé, plus deux colonnes de traçabilité (`_source`, `_fetched_at`). Aucun
nettoyage. Toute la transformation vit dans `normalize/` et se rejoue sans
retélécharger. Cela permet de corriger une erreur de normalisation trois semaines
plus tard sans redemander 15 000 requêtes à un service public gratuit.

---

## Les datasets

| Dataset | Endpoint | Coût | Rôle dans le projet |
|---|---|---|---|
| `shadow_prices` | `shadowPrices` | 1 requête / jour | **Cœur du projet.** Contraintes actives et prix ombres |
| `final_domain` | `finalComputation` | 1 requête / **heure**, paginée | Domaine complet : PTDF, RAM, décomposition |
| `net_positions` | `netPos` | 1 / jour | Positions nettes réalisées |
| `maxbex` | `maxExchanges` | 1 / jour | Projections du domaine par frontière |
| `minmax_np` | `maxNetPositions` | 1 / jour | Bornes des positions nettes |
| `lta` | `lta` | 1 / jour | Droits long terme alloués |

Le déséquilibre de coût est frappant et il structure le plan de travail :
`shadow_prices` suffit à répondre à la question Q1 (concentration) pour un coût
dérisoire, alors que `final_domain` est un ordre de grandeur plus lourd. Faites
tourner `shadow_prices` sur toute la période d'abord ; ne descendez au domaine
complet que pour les analyses qui l'exigent vraiment.

---

## Les datasets ENTSO-E

Étape 2 du plan initial ("Suite"), désormais branchée. Nécessite
`ENTSOE_API_KEY` dans `.env` (jeton personnel gratuit, demandé sur
[transparency.entsoe.eu](https://transparency.entsoe.eu) → *My Account
Settings* → *Web Api Security Token*).

| Dataset | Endpoint entsoe-py | Granularité native | Rôle |
|---|---|---|---|
| `entsoe_prices__<zone>` | `query_day_ahead_prices` | horaire (mai 2025) | Prix zonaux, référence pour l'écart au prix ombre |
| `entsoe_load__<zone>` | `query_load` | 15 min | Charge réalisée — déterminant A4 |
| `entsoe_generation__<zone>` | `query_generation` | 15 min | Production par filière (éolien, solaire, ...) — déterminant A4 |
| `entsoe_crossborder__<zone>` | `query_physical_crossborder_allborders` | horaire | Exports physiques vers chaque frontière — onglet Carte du tableau de bord |

Zones interrogées et indicateurs activés : `config.toml`, section `[entsoe]`.
Par défaut, le sous-ensemble CWE de Core CCR (`DE_LU`, `FR`, `BE`, `NL`, `AT`) —
extensible à `PL`, `CZ`, `HU`, `RO`, `SI`, `SK`, `HR` pour couvrir tout Core CCR.

Contrairement à JAO, ENTSO-E accepte une requête sur une plage arbitraire ; on
interroge malgré tout **un jour à la fois**, par zone et par indicateur, pour
réutiliser telle quelle la boucle d'ingestion, le manifeste et la reprise sur
incident déjà écrits pour JAO — au prix de davantage de requêtes, largement
absorbé par la limite de débit généreuse du service.

Piège rencontré et corrigé : `query_day_ahead_prices` renvoie un intervalle
**fermé** `[début, fin]` — son dernier point vaut exactement l'horodatage de fin
et appartient donc au jour suivant — alors que `query_load` et
`query_generation` s'arrêtent avant. `EntsoeSource` tronque systématiquement à
`< fin` sur les trois endpoints, pour ne jamais dépendre de cette asymétrie.

```bash
uv run fbpilot fetch --days 2025-05-14 --datasets "entsoe_prices__de_lu,entsoe_load__de_lu"
uv run fbpilot peek entsoe_prices__de_lu --day 2025-05-14
```

---

## Pièges traités par ce code

Chacun a coûté du temps à quelqu'un avant nous. Ils sont gérés explicitement et
couverts par des tests.

### 1. Deux sources, deux schémas

`query_final_domain` peut répondre depuis l'API ou depuis le miroir
`mirror.flowbased.eu`. Dans le second cas, **jao-py renvoie le CSV d'export tel
quel, sans passer par son parser** : les noms de colonnes diffèrent. Un pipeline
naïf mélange les deux et produit des colonnes à moitié vides sans rien signaler.

→ `normalize/schema.py` harmonise les deux, et `_source` trace l'origine de chaque
ligne. Le test `test_les_deux_sources_convergent` échoue si un alias manque.

### 2. Le changement d'heure

Une journée de marché compte 23, 24 ou 25 heures. Ajouter `Timedelta(days=1)` à
un horodatage localisé ne donne pas minuit local ces jours-là.

→ `_day_bounds` passe par une conversion en chaîne. `expected_mtu_count` distingue
une vraie lacune d'un changement d'heure dans le contrôle de complétude.

### 3. Le temps, en général

JAO et les bourses raisonnent en heure d'Europe centrale, ENTSO-E en UTC, et
jao-py renvoie du `Europe/Amsterdam`.

→ Convention : `mtu_utc` est la **seule** clé de jointure temporelle.
`business_day` sert uniquement au regroupement par journée de marché. La
conversion se fait une fois, à la normalisation.

### 4. L'identité des CNEC

Il n'existe pas d'identifiant stable. Le même ouvrage apparaît sous des libellés
variables, en deux directions, décliné par aléa.

→ Deux identifiants complémentaires :
- `cnec_key` — clé textuelle sur (élément, aléa, direction), normalisée
  (accents, casse, ponctuation) ;
- `ptdf_signature` — identifiant **physique** : deux lignes partageant le même
  vecteur de sensibilités arrondi décrivent très probablement le même ouvrage,
  quel que soit son libellé.

Les divergences entre les deux ne sont pas un bug : **c'est un résultat**. Elles
mesurent l'ampleur du problème d'identité dans les données publiées, et méritent
une section du rapport final plutôt qu'une annexe honteuse.

`validate_cnec_key` applique le test décisif : une clé ne doit jamais apparaître
deux fois dans le même MTU. Si elle le fait, elle est trop grossière.

### 5. `presolved` ≠ actif

- **`presolved`** : la contrainte borne le domaine.
- **actif** : la contrainte est saturée à la solution retenue ce jour-là.

Ce sont deux notions distinctes. Les confondre invalide toute l'analyse de
concentration. L'endpoint `shadowPrices` donne la seconde.

### 6. `multiprocessing`

jao-py parallélise sa pagination avec `multiprocessing.Pool`. Tout appel doit être
protégé par `if __name__ == "__main__":`, faute de quoi le processus se duplique
en boucle sous Windows et macOS.

→ La CLI est protégée. Depuis un notebook, appelez la CLI en sous-processus plutôt
que `ingest()` directement.

### 7. Seule la première contingence est conservée

Le parser de jao-py aplatit les enregistrements en ne gardant que la **première**
contingence de chaque CNEC. Si un enregistrement en porte plusieurs, l'information
est perdue silencieusement.

→ À vérifier sur les données du pilote. Si la perte est significative, il faudra
passer par `JaoPublicationToolClient` (non-pandas) et écrire notre propre
aplatissement.

### 8. `Timedelta(days=1)` sur un horodatage déjà localisé

Piège découvert en écrivant les tests de la couche ENTSO-E, et qui affectait
silencieusement JAO depuis le début du pilote. La frontière de journée
(`_day_bounds` à l'origine, désormais `ingest/_time.py::day_bounds`, partagée
par les deux sources) calculait la borne de fin en ajoutant
`pd.Timedelta(days=1)` — une **durée absolue** — à un horodatage déjà localisé.

Le 26 octobre 2025 (jour de recul de l'heure, 25 h), ajouter 24 h physiques à
`00:00+02:00` retombe à `23:00+01:00` **le même jour calendaire** : la borne de
fin calculée était égale à la borne de début. `mtus_of_day` produisait alors une
plage **vide** au lieu de 25 heures, exactement le jour que les sondes du pilote
sont censées mettre à l'épreuve — et l'échec aurait été silencieux : une plage
vide se traduit par `EmptyResult`, un statut `"empty"` légitime en apparence dans
le manifeste, pas une erreur qui attire l'œil.

→ `day_bounds` calcule désormais le jour suivant sur l'objet `date` nu (sans
fuseau, donc sans ambiguïté DST), puis localise seulement le résultat. Couvert
par `tests/test_ingest.py::TestDayBounds` sur les six journées du pilote,
sondes comprises.

---

## Performances : parallélisme et Polars

Deux optimisations, toutes deux mesurées sur les données réelles du projet.

### Récupération parallèle

Le téléchargement est en **attente réseau**, pas en calcul : le parallélisme y
paie beaucoup. `ingest()` répartit les tâches `(jour × dataset)` sur un pool de
threads, réglé par `[fetch].max_workers` (6 par défaut, `1` pour revenir au
séquentiel).

**Mesuré** sur 12 tâches ENTSO-E réelles : **66,6 s → 11,9 s, soit ×5,6.**

Trois précautions, chacune répondant à un vrai problème de thread-safety :

| Point | Constat | Traitement |
|---|---|---|
| `requests.Session` | jao-py **et** entsoe-py en tiennent une, partagée. Une `Session` n'est pas garantie thread-safe : le pool urllib3 sous-jacent l'est, mais la Session mute cookies et en-têtes | **Un client par thread** (`threading.local`), jamais partagé |
| `Manifest.append` | Enchaîne `open` / `write` / `close` sans protection → deux threads peuvent entrelacer et corrompre une ligne. La mutation du dict, elle, est atomique sous le GIL | **Verrou** autour de l'écriture fichier |
| `final_domain` | jao-py parallélise sa pagination avec `multiprocessing.Pool` — imbriquer ça dans des threads multiplierait les pools (déjà vu bloquer sous profilage) | **Exclu du pool** : il garde son parallélisme interne |

### Normalisation en Polars

Le profilage avait montré que `normalize_domain` consommait ~99 % du temps de
traitement, avec deux points chauds identiques : `.agg("|".join, axis=1)`, une
boucle Python ligne à ligne.

`normalize/schema_pl.py` porte le pipeline en Polars. **Mesuré** sur une journée
de `final_domain` (301 093 lignes × 24 colonnes PTDF) :

| | pandas | Polars |
|---|---|---|
| Durée | 243,2 s | **4,9 s** (×49) |

Les clés produites sont **strictement identiques** — `cnec_key`, `element_key`,
`ptdf_signature`, `cnec_key_parts`, `business_day`, `mtu_utc` vérifiées colonne
par colonne. Deux choix rendent cela possible :

- **blake2s conservé** plutôt que le hachage natif de Polars : changer
  d'algorithme changerait toutes les clés déjà calculées. Le hachage porte sur
  les valeurs **uniques** puis est rediffusé (≈ 12 000 valeurs au lieu de
  301 093).
- **Normalisation Unicode** par `str.normalize("NFKD")` puis retrait des
  diacritiques par expression régulière — Polars n'a pas d'équivalent de
  `unicodedata.combining`. Équivalence vérifiée cas par cas, accents et valeurs
  nulles compris (`tests/test_schema_pl.py`).

Concaténation en `diagonal_relaxed` et non `vertical` : les fichiers d'un même
dataset **n'ont pas tous le même schéma** (réponse tronquée, journée venue du
miroir). Une concaténation stricte échouerait sur ces mélanges.

**Où passe la frontière.** Le pipeline — ingestion, normalisation,
`get_data/run.py` — est en Polars. `fbpilot.analysis`, le tableau de bord et le
notebook consomment encore du pandas : la conversion se fait explicitement par
`.to_pandas()` à cette frontière. `normalize/schema.py` (pandas) est conservé
comme référence d'équivalence pour les tests.

---

## Étape 2 — Les analyses

`uv run fbpilot analyze` produit `reports/02_analyses_pilote.md` et six figures.

### Définitions retenues, à citer telles quelles

**Contrainte active** : prix ombre strictement supérieur à `--eps` (0,01 €/MWh par
défaut) pour un MTU donné. Distinct de `presolved`, qui décrit la géométrie du
domaine et non le résultat de marché. Le dénominateur est **toujours** le nombre
de MTU, jamais le nombre de lignes.

**Valeur d'une contrainte** : somme des prix ombres sur la période, en € par MW.
C'est une grandeur **marginale** — le gain d'UN mégawatt supplémentaire à la
solution retenue. Elle ne s'extrapole pas à un renforcement de grande ampleur,
qui déplacerait la solution ailleurs sur le polytope. Cette limite doit figurer
dans le rapport final.

### CNEC ou ouvrage ? Une décision de méthode, pas un détail

Un ouvrage physique apparaît sous plusieurs CNEC, un par aléa considéré. Le choix
de maille change matériellement les résultats :

- **CNEC** (ouvrage × aléa × sens) → *combien de contraintes bornent le marché* ;
- **ouvrage** (`element_key`) → *combien d'éléments faudrait-il renforcer*.

Sur le mois synthétique de démonstration, 39 CNEC expliquent 50 % des MTU
contraints, mais seulement **11 ouvrages**. La seconde question est celle d'un
planificateur, et c'est probablement celle qui intéresse votre jury. Le rapport
produit les deux et les met en regard.

### Les analyses produites

| Section | Contenu |
|---|---|
| Cadrage | période, couverture, part des MTU congestionnés |
| Contrôle qualité | stabilité du nombre de lignes par MTU — une chute signale un téléchargement partiel |
| **A1** | concentration : courbe de Lorenz, Gini, HHI, seuils 50/80/95 %, palmarès, CNEC vs ouvrage, répartition par GRT |
| Stabilité | indice de Jaccard du top 30 d'un mois à l'autre |
| **A3** | distribution des prix ombres, chronique et profil horaire des congestions |
| **A5** | décomposition du RAM, part de l'AMR, corrélation AMR × activité |
| Identité | clé textuelle contre signature PTDF, exemples de libellés à fusionner |

### Validation hors réseau

```bash
uv run python scripts/demo_analysis_offline.py
```

Génère un mois synthétique (420 ouvrages, loi de puissance sur la propension à la
congestion, prix ombres log-normaux, libellés volontairement sales) et déroule
toute la chaîne. Sortie dans `reports/_demo_synthetique/`, séparée du vrai rapport
pour éviter toute confusion. **Les chiffres produits sont synthétiques et n'ont
aucune valeur descriptive du marché européen.**

Le générateur porte une colonne `_element_id_verite` absente des vraies données :
elle permet de vérifier que `element_key` retrouve bien les 420 ouvrages réels
malgré les variantes de graphie. C'est le test décisif de la clé d'identité.

---

## Tableau de bord

```bash
uv run fbpilot dashboard          # http://localhost:8501
```

Squelette Streamlit (`src/fbpilot/dashboard/`) : six onglets qui reprennent le
plan d'analyse ci-dessus (Aperçu, A1, A3, A5, A4 en attente, Carte). Aucune
logique d'analyse dupliquée — chaque onglet appelle directement les fonctions
de `fbpilot.analysis`, la même qui alimente `fbpilot analyze`.

**Onglet Carte.** Un nœud par zone ENTSO-E configurée (coloré par prix
day-ahead moyen), une arête par frontière physiquement adjacente (liste
figée dans `dashboard/geo.py`, coordonnées approximatives — un schéma
illustratif, pas une carte de référence). Deux métriques d'arête au choix :
écart de prix moyen, ou flux physique net moyen (`entsoe_crossborder__<zone>`,
`query_physical_crossborder_allborders`). Piège rencontré et corrigé :
`BE` rapporte son export vers `DE_LU` (interconnexion ALEGrO), mais `DE_LU` ne
rapporte pas le sens inverse sous ce même endpoint — une asymétrie réelle entre
GRT, pas un bug de collecte. `mean_crossborder_flow` renvoie `None` (jamais
`NaN`) quand une direction manque, précisément parce qu'un `NaN or 0.0` reste
`NaN` en Python (`NaN` est vrai en booléen) : une régression silencieuse
qu'un simple test bout-en-bout sur données réelles a suffi à révéler.

**Fraîcheur des données.** Le panneau latéral affiche l'état du manifeste et
permet de lancer une collecte ciblée (datasets + période) directement depuis la
page. Le cache (`dashboard/data.py`) est **calé sur le manifeste** : sa clé est
dérivée de la date de dernière modification de `_manifest.jsonl`, donc toute
collecte — lancée dans le tableau de bord ou via `fbpilot fetch` en ligne de
commande, y compris en arrière-plan pendant que le tableau de bord tourne — se
reflète automatiquement au rechargement suivant, sans redémarrage.

Volontairement limité pour une collecte **large** : le bouton du panneau
latéral appelle `ingest()` de façon synchrone, ce qui bloque la page le temps
du téléchargement. Pour le pilote complet, préférez `fbpilot fetch` en arrière-
plan ; le panneau sert à compléter un sous-ensemble ciblé (un jour, un
dataset), pas à porter les 700+ tâches du périmètre entier.

**Limite héritée de la normalisation** : `normalize/schema.py` (`fbpilot
analyze`, les onglets A1/A3/A5) ne sait lire que les datasets JAO. L'onglet
Carte contourne cette limite en lisant les fichiers ENTSO-E bruts directement
(`dashboard/data.py::load_entsoe_raw`) — ils sont déjà propres à l'écriture,
une normalisation commune n'est pas nécessaire pour un simple graphe. Mais
rien ne joint encore JAO et ENTSO-E ligne à ligne sur `mtu_utc` : l'onglet A4
reste un jalon en attente de l'étape 3 du plan (« Suite », ci-dessous).

---

## Livrable de l'étape 1

`reports/01_dictionnaire_donnees.md`, généré par `fbpilot profile` puis **relu et
annoté à la main**. La colonne `signification` est vide par construction : la
remplir est précisément le travail. Un dictionnaire de données recopié d'ailleurs
ne sert à rien ; un dictionnaire écrit en regardant ses propres données est ce qui
permet de repérer qu'une colonne est vide 40 % du temps, ou qu'une autre change
d'unité en cours de mois.

Le rapport signale automatiquement :
- les colonnes non rattachées à un concept connu (à ajouter dans `COLUMN_ALIASES`) ;
- les journées dont le nombre de MTU s'écarte de l'attendu, avec un verdict qui
  distingue changement d'heure et vraie lacune ;
- le diagnostic de la clé CNEC, dont le nombre de clés couvrant plusieurs
  signatures PTDF.

---

## Suite

Une fois le dictionnaire écrit et la clé CNEC validée :

1. étendre le périmètre à janvier 2024 – septembre 2025 (`config.toml`) ;
2. ~~brancher ENTSO-E~~ **fait** — voir « Les datasets ENTSO-E » ci-dessus.
   Reste à écrire la jointure : les deux sources partagent déjà `mtu_local` /
   `mtu_utc` en intention, mais aucune normalisation commune n'existe encore
   (`normalize/schema.py` reste JAO-only). C'est la prochaine étape logique,
   pas encore faite ici ;
3. basculer les requêtes sur DuckDB — les volumes dépassent vite ce que pandas
   encaisse confortablement sur un portable ;
4. **A4 — déterminants** : régression logistique ou gradient boosting sur les
   20 CNEC dominants, probabilité d'être actif en fonction de la production
   éolienne et solaire des zones à fort PTDF, de la charge, du calendrier.
   L'intérêt est l'interprétation des coefficients, pas la performance prédictive.

---

## Ouvrir dans VS Code

```bash
tar -xzf fb-core-pilot.tar.gz
cd fb-core-pilot
uv sync          # AVANT d'ouvrir VS Code : cree .venv que l'editeur doit trouver
code .
```

À l'ouverture, VS Code propose les extensions recommandées — acceptez. Puis
vérifiez l'interpréteur : `Ctrl+Shift+P` (`Cmd+Shift+P` sur Mac) →
**Python: Select Interpreter** → choisissez celui dont le chemin contient
`.venv`. C'est l'étape que tout le monde oublie, et sans elle les imports
`fbpilot` apparaissent en erreur alors que tout fonctionne en terminal.

Ce qui est préconfiguré dans `.vscode/` :

- **ruff** comme formateur et linter uniques, avec correction à la sauvegarde —
  strictement la même configuration que la CI, donc pas de surprise au push ;
- **pytest** dans l'explorateur de tests (l'icône bécher dans la barre latérale),
  sans réglage supplémentaire : `pyproject.toml` porte déjà `testpaths` et
  `pythonpath` ;
- **`data/` reste visible dans l'explorateur** — il faut pouvoir constater que
  les Parquet ont bien été écrits — mais est exclu de la *recherche* et surtout
  du *file watcher* : c'est ce dernier point, et lui seul, qui fait ramer VS Code
  quand l'ingestion écrit des centaines de fichiers ;
- **quatre configurations de débogage** (`F5`) : `plan`, `fetch` sur une journée,
  `analyze`, et la démo hors réseau.

Sur la configuration `fetch`, notez `"subProcess": true`. Sans elle, le débogueur
ne suivrait pas les processus enfants créés par le `multiprocessing.Pool` de
jao-py, et vos points d'arrêt dans la pagination ne se déclencheraient jamais.

Pour déboguer la normalisation ou les analyses, utilisez **Demo analyse hors
réseau** : elle ne touche pas à JAO et reproduit toute la chaîne en quelques
secondes.

### Extensions

`.vscode/extensions.json` recommande Python, Pylance, Ruff, Even Better TOML,
Jupyter et Data Preview (pour ouvrir un Parquet d'un clic). Il déclare aussi
Black, Flake8 et isort comme *non souhaitées* : elles entreraient en conflit avec
ruff et reformateraient le code différemment de la CI.

---

## Versionnage

### Ce qui est versionné, et ce qui ne l'est pas

| | Versionné | Pourquoi |
|---|---|---|
| `src/`, `tests/`, `scripts/` | oui | le code |
| `config.toml` | oui | le périmètre fait partie de la méthode |
| `uv.lock` | **oui** | reproductibilité exacte — sans lui, `uv sync` peut installer une version différente de `jao-py` et changer les résultats |
| `.python-version` | oui | `uv` s'en sert pour choisir l'interpréteur |
| `reports/01_dictionnaire_donnees.md` | **oui** | généré **puis annoté à la main** : une fois annoté il n'est plus regénérable, c'est une source |
| `reports/02_analyses_pilote.md`, figures | non | entièrement regénérables par `fbpilot analyze` |
| `data/` | non | plusieurs Go, et regénérable par `fbpilot fetch` |
| `.env` | non | jetons personnels |

Le piège est le dictionnaire de données. Un `.gitignore` naïf sur `reports/*.md`
l'exclurait, et tout le travail d'annotation serait perdu au premier `profile`
qui l'écrase. La règle générale : **ce qui a été touché à la main est une source,
même si un outil l'a produit d'abord.**

Note technique : le fichier utilise `data/*` et non `data/`, parce que git ne
peut pas ré-inclure un fichier dont le dossier parent est exclu — avec `data/`
seul, le `.gitkeep` disparaîtrait et l'arborescence ne survivrait pas à un clone.

### Créer le dépôt

```bash
git init -b main
git add -A
git status                    # vérifiez : ~33 fichiers, aucun .parquet, aucun .png
git commit -m "Pilote d'ingestion et d'analyse du domaine flow-based Core"

gh repo create fb-core-pilot --private --source=. --push
# ou : git remote add origin git@github.com:<vous>/fb-core-pilot.git && git push -u origin main
```

### L'intégrer dans un dépôt existant

Si vous avez déjà un dépôt de projet (mémoire, notebooks, etc.), placez ce code
dans un sous-dossier plutôt qu'à la racine :

```bash
cp -r fb-core-pilot /chemin/vers/votre-repo/pipeline
cd /chemin/vers/votre-repo
cat pipeline/.gitignore >> .gitignore   # fusionner, puis dédoublonner à la main
rm pipeline/.gitignore
```

Attention si votre dépôt racine a déjà un `pyproject.toml` : `uv` remonte
l'arborescence pour trouver le projet, et vous auriez deux définitions
concurrentes. Deux issues propres — soit vous gardez `pipeline/` comme projet
`uv` autonome (lancez les commandes depuis ce dossier), soit vous passez en
[workspace uv](https://docs.astral.sh/uv/concepts/projects/workspaces/) en
déclarant `pipeline` comme membre dans le `pyproject.toml` racine.

### Intégration continue

`.github/workflows/ci.yml` lance à chaque push : ruff, pytest, puis **les deux
scripts hors réseau**. C'est le point important — la CI valide toute la chaîne,
normalisation et analyses comprises, sans jamais dépendre de la disponibilité de
JAO. Une régression est détectée même un jour où le service public est en panne.

### Crochets pre-commit (optionnel)

```bash
uv run pre-commit install
```

Formate et lint automatiquement, et bloque tout fichier de plus de 500 ko — le
garde-fou contre le Parquet de données committé par accident.

---

## Sources

- JAO Publication Tool — <https://publicationtool.jao.eu>
- jao-py — <https://github.com/fboerman/jao-py>
- ENTSO-E Transparency Platform — <https://transparency.entsoe.eu>
- entsoe-py — <https://github.com/EnergieID/entsoe-py>
