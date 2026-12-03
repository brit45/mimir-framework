# Tokenizer et encodeur de conditionnement

Comprendre le rôle du tokenizer et de l'encoder dans les workflows texte.

**Public concerné :** Débutant NLP à intermédiaire.

> **Prérequis**
>
> Savoir ce qu'est un vocabulaire de tokens.

## Rôle des composants

- `Tokenizer` : texte ↔ ids.
- `ConditioningEncoder` : embeddings (vecteurs) associés au tokenizer/vocab.

## Synchronisation modèle

Le contexte Lua peut transmettre son tokenizer et son `ConditioningEncoder`
au modèle lors de `Mimir.Model.create(...)`. La classe `Model` possède des
assets par défaut ; chaque architecture peut toutefois déclarer qu'elle
n'utilise pas cet encodeur. Sa dimension et son rôle dépendent du builder
natif : `d_model` ne constitue pas une règle universelle de synchronisation.

Un layer `Embedding` interne au graphe et le `ConditioningEncoder` du contexte
sont deux composants distincts. `causal_lm`, par exemple, apprend son embedding
de tokens dans son graphe. Charger un encodeur externe n'ajoute pas
automatiquement ce conditionnement à toutes les architectures.

## Tokenizer gelé vs composé

Des scripts utilisent :

- `tokenizer_frozen = true` : on n’agrandit pas le vocab en lisant le dataset.
- `tokenizer_frozen = false` : le vocab peut être “composé” depuis le dataset (`tokenizeEnsure`).

Recommandation :

- Entraîner des briques réutilisables (VAEText, etc.) avec un **base tokenizer stable** et `tokenizer_frozen=true`.

Ces champs sont interprétés par les workflows concernés ; ils ne gèlent pas
globalement tous les appels de l'API tokenizer. En reprise, utilisez le
tokenizer du checkpoint et conservez les IDs appris. Pour le BPE, la couverture
par sous-mots suffit : un mot nouveau ne nécessite pas toujours un nouvel ID.
Le [guide causal](12-Transformer-GPT.md#tokenizer) détaille sa composition
native et sa réutilisation sans seconde étude.

## Reprise de la préparation causale sur un index

Un fichier tokenizer existant et valide fait autorité pour ses IDs et ses
fusions. Si sa taille dépasse le `--vocab-size` demandé lors d'un nouveau
lancement, le modèle neuf utilise sa taille réelle ; le tokenizer n'est pas
recomposé. Une reprise de poids conserve les contrôles de compatibilité avec
la taille enregistrée dans le checkpoint.

Lorsque le tokenizer est déjà sauvegardé, un tampon de préparation absent ou
incompatible ne déclenche pas une nouvelle étude BPE ni un scan de vocabulaire.
Les vérifications d'intégrité du dataset restent actives dans son chargement
normal. Le tampon distingue cette réutilisation d'un scan intégral déjà vérifié.
Une extension explicite du vocabulaire lors d'une reprise forcée conserve son
parcours de couverture.

Le tampon est activé par défaut (`--tokenizer-cache`). Relancez la même commande,
avec le même index, le même tokenizer et le même `--checkpoint-dir` pour reprendre
après une interruption. Conservez les fichiers `tokenizer-preparation.buffer*` du
répertoire de checkpoint. Une modification du corpus ou des paramètres invalide
les données intermédiaires concernées.

| Phase | Point de reprise durable |
| --- | --- |
| Lecture des documents | Dernier bloc validé et offset dans le document |
| Réduction externe des comptages | Dernier groupe de 32 flux fusionné, dans chaque passe |
| Préparation des mots BPE | Dernier bloc de mots converti en symboles |
| Indexation des paires | Dernier bloc indexé |
| Fusion BPE | Dernier bloc de mots modifiés, y compris au milieu d'une fusion |
| Tokenizer terminé | Snapshot `ready`, réutilisable avant son export final |

Les mots, comptages de paires et associations paire/mots résident dans
`tokenizer-preparation.buffer.bpe.sqlite`. SQLite 3.24+ est une dépendance de
compilation ; ses transactions avec synchronisation complète enregistrent
ensemble les données, le tokenizer et le curseur. Après une coupure, la
transaction inachevée est annulée et reprise. Les transactions validées restent
acquises. Le cache de
pages SQLite est configuré à 8 Mio, sans mappage mémoire du fichier. Les blocs
BPE contiennent au plus 256 mots, avec une cible de 64 Kio de texte à préparer
ou 256 Kio de symboles décodés. Un mot indivisible peut dépasser cette cible.
Les symboles et paires temporaires utilisent des identifiants numériques et des
tableaux compacts ; les comptages temporaires sont réduits un mot à la fois.
L'espace disque nécessaire dépend du corpus et de son index de paires. Les
intermédiaires sont supprimés après le snapshot `ready`.

Le parcours de préparation utilise au plus 8 workers, même si les options de
threads demandent davantage. Le scan traite des blocs de 64 Kio, avec au plus
8 travaux en vol et une cible de 1 Mio de texte en attente. Un bloc contenant
un mot indivisible plus grand est traité seul. Les workers et leur copie du
tokenizer sont détruits avant le BPE ; ils ne sont pas créés si la reprise les
rend inutiles. Sur glibc, les pages inutilisées des arènes d'allocation sont
restituées après le scan et à la sortie du BPE. Ces budgets bornent les tampons
de préparation, pas la RAM totale du modèle ni du processus. Les fichiers de
reprise existants restent compatibles avec ces blocs plus petits.

`--tokenizer-cache-seconds` règle les sauvegardes du scan. Pour le BPE sur disque,
les petits blocs de calcul partagent une transaction durable, validée au plus
tard après 64 blocs (16 384 mots au maximum), ou environ une seconde de travail,
plus la durée du bloc en cours. Les changements de phase forcent une validation.
Les deltas des fréquences de paires sont regroupés dans un tampon borné à
4 096 paires avant leur écriture ; les compteurs communs ne sont plus réécrits
pour chaque mot. Les suppressions des associations de la paire fusionnée sont
faites par plage de curseurs. Cela réduit les écritures et synchronisations tout
en conservant une RAM bornée et la reprise au milieu d'une fusion. Le curseur
sauvegardé est celui de la dernière transaction validée. Les phases et leur
progression sont affichées. Avec `--no-tokenizer-cache`, le BPE
utilise le parcours en mémoire, sans reprise persistante.

La réduction repart de ses fichiers intermédiaires validés. Si une coupure
survient pendant la préparation initiale des mots, le préfixe des comptages
réduits est relu pour vérifier son intégrité, sans reconvertir les mots déjà
sauvegardés. Les anciens tampons du scan et des fusions BPE restent utilisables ;
les étapes intermédiaires qui n'y étaient pas enregistrées seront faites une
première fois par le nouveau parcours.

## Distinguer les caches texte

| Mécanisme | Ce qu'il conserve | Durée et rôle |
| --- | --- | --- |
| Préparation causale `tokenizer-preparation.buffer*` | Comptages, progression BPE et tokenizer en préparation | Persistant ; reprend l'apprentissage du tokenizer causal après interruption. |
| VAEText `token-cache` | IDs d'un tokenizer gelé, par blocs de fichier texte | Persistant ; évite de retokeniser les shards et permet le parcours de toutes leurs fenêtres. |
| Cache de prompts VAEText | IDs de prompts déjà encodés | En mémoire dans le processus, 32 entrées et 256 Kio maximum ; accélère les prompts répétés en inférence. |

Le cache VAEText n'apprend pas de vocabulaire ni de règles BPE. Il vérifie le
SHA-256 d'un fichier indexé avant sa première utilisation, prépare les blocs
nécessaires et conserve les tokens déjà validés après interruption. Le cache
de prompts est invalidé si le tokenizer ou le mode d'encodage change ; il ne conserve jamais les
logits du modèle. Les poids, les moments d'optimiseur et le curseur
entraîné restent dans les checkpoints, séparés de ces caches.

La tokenisation fait aussi partie du contrat du modèle : les appels Lua
`Mimir.Tokenizer.tokenize` et `tokenize_bpe` utilisent la voie BPE. Pour un
nouveau VAEText, `--text-tokenization auto` choisit `bpe` si le tokenizer chargé
active le BPE, sinon `words`. Le mode résolu est sauvegardé sous
`model_config.text_tokenization` et sert à l'entraînement, au cache de fenêtres,
à la validation et à `Mimir.Model.forward(prompt, false)`. Les caches words et
BPE restent distincts, y compris dans un répertoire partagé.

La reprise conserve le mode enregistré. Les anciens checkpoints sans ce champ
gardent `words` : chercher des mots entiers dans un vocabulaire BPE limité aux
sous-mots peut donc produire beaucoup de `<UNK>`. `input_unk_ratio` mesure leur
proportion dans l'entrée propre, avant le masquage d'entraînement. Si ce
décalage explique une entrée devenue illisible, lancer un nouveau modèle avec
`--text-tokenization bpe --resume false` dans un nouveau `--out-dir` ; le
changement de tokenisation d'un checkpoint existant est refusé.

Voir le [guide VAEText](11-VAEText.md#parcours-complet-et-cache-de-tokens)
pour les fenêtres, l'espace disque, l'invalidation et la reprise.

## Fonctions pratiques

Voir la référence API :

- `Mimir.Tokenizer.tokenize`, `tokenize_ensure`
- `pad_sequence`, `vocab_size`, `save/load`
- BPE: `learn_bpe`, `tokenize_bpe`

## Étapes suivantes

- [Page précédente : Scripting Lua](06-Lua-Scripting.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Checkpoints / reprise d’entraînement](08-Checkpoints.md)
