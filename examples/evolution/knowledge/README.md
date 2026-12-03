# Base biologique locale

Premier corpus documentaire sélectionné avec assistance IA, sans revue humaine indépendante : **60 règles, 108 entités, 41 sources, 14 catégories**. Il relie division cellulaire, membranes lipidiques, protéines, vitamines, hormones, fluides, organes et mécanique des tissus. Il ne constitue pas une description exhaustive du vivant ni un moteur validé de reconstruction d’organismes à partir d’ADN.

Les lipides, protéines, hormones et vitamines sont des molécules ou classes de molécules. Elles ne font pas de mitose. La base distingue cellules, fragments cellulaires (plaquettes), molécules, structures, tissus, organes, fluides et processus.

## Consulter

Depuis la racine du dépôt, sans dépendance Python externe ni accès réseau :

```sh
python3 examples/evolution/tools/biology_db.py stats
python3 examples/evolution/tools/biology_db.py search mitose
python3 examples/evolution/tools/biology_db.py search --entity actin
python3 examples/evolution/tools/biology_db.py search --category vitamins
python3 examples/evolution/tools/biology_db.py search --taxon 9031 --json
python3 examples/evolution/tools/biology_db.py check
```

Les identifiants d’entités et de catégories sont en anglais ; les noms et descriptions sont en français. `search` combine les termes avec ET, ignore casse et accents, et traite les caractères SQL littéralement. `--entity` et `--category` sont des filtres exacts. `--scope` filtre le texte de portée. `--taxon` sélectionne uniquement les identifiants NCBI explicitement listés : 9606 humain, 9031 poulet, 7227 drosophile. Une liste taxonomique vide signifie « consulter la portée textuelle », jamais « universel ». Aucun de ces filtres ne prouve l’applicabilité à une expérience donnée.

Dans l’application : bouton **Base biologique**, ou :

```sh
./examples/evolution/run.sh --knowledge
```

Le bouton suspend la simulation pendant la consultation. `--knowledge` ouvre directement le navigateur documentaire, sans initialiser de simulation. Saisie : recherche littérale sur noms, identifiants et descriptions ; flèches haut/bas ou clic pour sélectionner ; molette pour lire le détail complet ; Ctrl+A pour effacer ; Ctrl+C pour copier les liens sources de la règle ; Échap pour fermer. La recherche graphique utilise une correspondance littérale UTF-8, sensible aux accents, avec casse ASCII ignorée ; l’outil Python propose la recherche sans accents. La base graphique lit le JSON canonique, la base SQL sert aux études et aux requêtes externes. L’emplacement du JSON est résolu depuis le dossier source enregistré à la compilation ; conserver ce dossier avec le binaire ou reconstruire après déplacement.

## Contenu et provenance

- [biology_rules.json](biology_rules.json) : source canonique versionnée, résumés originaux et références.
- [biology_rules.sqlite3](biology_rules.sqlite3) : base relationnelle matérialisée, interrogeable en lecture seule par l’outil.
- [../tools/biology_db.py](../tools/biology_db.py) : validation, construction atomique et requêtes.

Chaque règle décrit participants et rôles, compartiment, stade, conditions, portée taxonomique, niveau de preuve, limites, sources et éventuelles observations numériques. Les tables SQL `rules`, `entities`, `sources`, `rule_entities`, `rule_sources`, `rule_taxa`, `measurements`, `metadata`, `lifecycle_stages`, `lifecycle_transitions`, `transition_stages`, `transition_rules` conservent ces liens. Les colonnes `data` contiennent les fiches JSON complètes. Le SHA-256 du JSON canonique est enregistré dans `metadata` ; `check` détecte une désynchronisation JSON/SQLite et vérifie l’intégrité relationnelle. Il ne certifie pas la vérité biologique des données.

Les sources comprennent des chapitres NCBI Bookshelf, les fiches NIH ODS, NHLBI et NIDDK, et des publications expérimentales identifiées. Bookshelf héberge des ouvrages et synthèses : tous les documents cités ne sont pas des travaux expérimentaux originaux. Les références ont été recherchées le 26 novembre 2026 ; certains chapitres bloquent leur ouverture directe par CAPTCHA et ont été consultés via leur index de recherche. Le champ `verification` distingue cette consultation de la consultation de page. Les textes intégraux ne sont pas copiés dans la base. La date de consultation n’est pas la date d’une nouvelle validation scientifique.

Exemples de sources et de portée :

- [Cytocinèse — NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK26831/) : anneau actomyosine et distinction entre division nucléaire et cytoplasmique.
- [Folate — NIH ODS](https://ods.od.nih.gov/factsheets/Folate-HealthProfessional/) : cofacteurs monocarbonés et synthèse nucléotidique.
- [Spalding et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18454136/) : observation d’un renouvellement adipocytaire d’environ 10 % par an dans les populations adultes humaines étudiées. Ce n’est ni un taux universel de mitose d’un adipocyte mature ni une cinétique embryonnaire.
- [Shyer et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4045245/) : contribution de contraintes musculaires à la formation des plis intestinaux chez le poulet ; ne pas transposer automatiquement à l’humain.
- [Ridley et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4047408/) : associations de MUC5B dépendantes du calcium et du pH, dans le système étudié.

## Limites d’exécution

Toutes les règles portent `engine_status: reference_only`, `engine_binding: null`, `automatic_applicability: false`. La consultation n’active aucune nouvelle réaction et ne change aucun coefficient Mímir. Le moteur existant conserve ses approximations documentées. Les participants reliés forment un graphe documentaire ; ce graphe n’est pas un ensemble complet d’équations causales ou stœchiométriques.

Les paramètres cinétiques absents sont une liste vide, jamais zéro. L’incertitude non disponible d’une observation est `null`, pas une précision supposée. L’unique valeur quantitative actuellement curatée reste désactivée pour la simulation et porte ses unités, son contexte et sa source. Les hypothèses proposées par une IA doivent rester dans un corpus séparé ; le validateur refuse leur publication comme mécanismes documentés dans ce corpus.

`coverage_gaps` décrit les manques : organogenèse complète, génome–phénotype, cinétique et compartiments, implantation/placenta, physiologie intégrée, diversité taxonomique. Pour rendre une règle exécutable, il faudra spécifier ses variables et unités, vérifier conditions et conservation, calibrer les paramètres et comparer les sorties à des mesures indépendantes. Des tests logiciels réussis ne constituent pas cette validation biologique.

## Reconstruire et vérifier

```sh
python3 examples/evolution/tools/biology_db.py build --force
python3 examples/evolution/tools/biology_db.py check
python3 examples/evolution/tests/test_biology_db.py
```

Sans `--force`, un fichier existant n’est pas remplacé. Une erreur de validation ou d’écriture laisse la base précédente intacte. La construction est hors ligne, à partir du JSON local ; elle ne télécharge ni la totalité de NCBI ni des données cliniques. Pour un autre corpus : `--database sortie.sqlite3 build --catalog corpus.json`, puis `--database sortie.sqlite3 check --catalog corpus.json`.

## Cycle de vie et règles de transition

Le bouton **Cycle de vie** du navigateur filtre les 18 nouvelles fiches. Leurs détails présentent les transitions associées, les observations requises, les références et la création éventuelle d’un nouvel individu. Pour interroger le graphe hors interface :

```sh
python3 examples/evolution/tools/biology_db.py cycle
python3 examples/evolution/tools/biology_db.py cycle --stage reproducing
python3 examples/evolution/tools/biology_db.py cycle --json
python3 examples/evolution/tools/biology_db.py search --category lifecycle --json
```

Le graphe comprend **18 étapes et 32 transitions**, branches gamétiques, reproduction et issues terminales comprises. Il décrit un exemple humain placentaire, avec portée taxonomique explicite, sans calendrier humain appliqué aux secondes de simulation. Le format JSON canonique reste en version 1 ; le schéma SQLite passe à la version 2 pour les tables de transitions. Reconstruire une ancienne base avec `build --force`.

Le parcours principal est : lignée germinale → ovocyte primaire → ovocyte secondaire ; en parallèle, lignée spermatogénétique → spermatozoïde ; puis ovocyte secondaire + spermatozoïde → zygote → segmentation → morula → blastocyste → nidation → embryon/organogenèse → fœtus → naissance → nouveau-né → croissance → maturité reproductive. La mitose est un processus récurrent, pas une étape qui disparaît après le stade embryonnaire.

La reproduction crée un nouveau sujet et conserve l’identité des parents. Elle n’est pas un remplacement du parent par le zygote. Les sources multiples d’une transition sont toutes nécessaires ; la maturation des gamètes ne garantit pas une fécondation. Le vieillissement peut coexister avec la reproduction. Une mort précoce est possible, mais la perte d’une cellule ou d’un gamète ne signifie pas celle du parent. La mort est terminale dans le graphe ; pause et arrêt manuel restent distincts.

Ces fiches s’appuient notamment sur [la première semaine embryonnaire](https://www.ncbi.nlm.nih.gov/books/NBK554562/), [le placenta](https://www.ncbi.nlm.nih.gov/books/NBK551634/), [l’adaptation néonatale](https://www.ncbi.nlm.nih.gov/books/NBK539840/), [la régulation pubertaire](https://pmc.ncbi.nlm.nih.gov/articles/PMC5192018/) et [le cadre des mécanismes de vieillissement](https://doi.org/10.1016/j.cell.2022.11.001). Les articles de synthèse sont identifiés `review_article`, distincts des études expérimentales.

La portée « humain placentaire » ne doit pas être étendue à tous les vivipares. Le corpus ne décrit pas complètement chaque réaction, chaque organe ni toutes les variantes pathologiques d’une étape. Le graphe et ses règles restent **documentaires** (`reference_only`), sans évaluation automatique des observations. Le graphe documentaire ne devient pas lui-même un programme causal. Un moteur natif réduit distinct exécute désormais nidation, support placentaire, naissance, adaptation néonatale et déclin de réserve, avec des coefficients hypothétiques explicites. Les liens sont décrits dans [engine_bindings.json](engine_bindings.json) et [../lifecycle/README.md](../lifecycle/README.md). Les échanges résolus, les paramètres spécifiques à l’espèce et la calibration restent nécessaires. Aucun âge de mort n’est imposé pour forcer la fin d’un run.
