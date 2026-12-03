# Sérialisation : sauvegarde et chargement

Cette page présente les artefacts et le cycle de sauvegarde. La
[référence détaillée](16-Serialization.md) définit les options, les conversions
de types et les opérateurs pris en charge à l’import ou à l’export.

## Formats

| Format | Contenu et usage |
| --- | --- |
| SafeTensors | Poids typés et métadonnées natives ; les fichiers externes suivent les règles de reconstruction documentées. |
| RawFolder | Checkpoint natif en dossiers, utilisé aussi pour les reprises. |
| DebugJSON | Inspection des statistiques et de l’état du framework ; écriture seulement. |
| ONNX | Graphe d’inférence et poids pour les opérateurs pris en charge ; les états de reprise ne sont pas inclus. |

MPK transporte une architecture et sa configuration, sans poids.
`Serialization.export_mpk(...)` est son point d’entrée dédié ; il ne s’utilise
pas comme format de `save(...)`. Son support dépend du graphe et des opérateurs. Voir
[MPK : packages d’architecture](../02-User-Guide/15-MPK.md).

## API native commune

Les fonctions sont enregistrées sous `Mimir.Serialization` et exposées aux
bridges. Le tableau utilise la syntaxe Lua ; la [référence JS](21-JavaScript-API.md)
décrit les exceptions et l’appel objet `net.exportMPK(...)`.

| Fonction | Rôle | Exemple |
| --- | --- | --- |
| `Mimir.Serialization.save(path)` | sauvegarde checkpoint (poids + artefacts associés) | `Mimir.Serialization.save("checkpoint/run1.safetensors")` |
| `Mimir.Serialization.load(path)` | charge un checkpoint | `Mimir.Serialization.load("checkpoint/run1.safetensors")` |
| `Mimir.Serialization.detect_format(path)` | détecte le format | `Mimir.Serialization.detect_format("...")` |
| `Mimir.Serialization.export_mpk(path, options)` | exporte l’architecture source et le binaire optionnel | `Mimir.Serialization.export_mpk("model.mpk", {compile=true})` |
| `Mimir.Serialization.save_enhanced_debug(path)` | écrit un debug JSON enrichi avec `framework_state` | `Mimir.Serialization.save_enhanced_debug("debug.json")` |

Pour reprendre l'optimiseur, utilisez explicitement `save_optimizer=true` puis
`load_optimizer=true` dans les tables d'options ; leurs défauts sont `false`.
La topologie et le tokenizer doivent rester ceux du checkpoint. Les scripts
d'entraînement gèrent en plus les curseurs, schedules et états propres au modèle.

## Import de modèles externes

Le lecteur ONNX reconstruit les opérations et connexions prises en charge.
Le lecteur SafeTensors utilise les noms, formes et métadonnées disponibles ;
une configuration reste nécessaire lorsque les poids seuls ne décrivent pas
les opérations. Le rapport est accessible dans `Model.get_config().import_report`.
Les cas ambigus ou non pris en charge sont refusés explicitement.

L’export ONNX est limité aux graphes séquentiels FLOAT32 de rang 2,
`Linear`, `ReLU`, `Sigmoid` et `Tanh`, opset 13. Le périmètre du lecteur est plus
large ; voir les [contrats ONNX et SafeTensors externes](16-Serialization.md#import-automatique-de-modèles-externes).

## Bonnes pratiques

- Toujours sauvegarder la config d’architecture (type, dims, seq_len, vocab_size).
- Fixer `cfg.dtype` si vous voulez contrôler le dtype de stockage sur disque (ex: `"float16"`).
- Valider les checksums en chargement si dispo.
- Ne pas changer `seq_len` ou `vocab_size` après entraînement sans stratégie explicite (sinon shapes incompatibles).

## Exemple : init → save → load (workflow moderne)

```lua
local cfg, err = Mimir.Architectures.default_config("basic_mlp")
assert(cfg, err)
cfg.input_dim = 3
cfg.hidden_dim = 8
cfg.output_dim = 2
cfg.hidden_layers = 1
cfg.dtype = "float32"

-- Création (construire le réseau automatiquement)
assert(Mimir.Model.create("basic_mlp", cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 42))

-- Sauvegarde
assert(Mimir.Serialization.save("/tmp/checkpoint.safetensors"))

-- Chargement (plus tard, ou dans un autre run)
assert(Mimir.Model.create("basic_mlp", cfg))  -- recréer le réseau
assert(Mimir.Model.allocate_params())
local ok, err = Mimir.Serialization.load("/tmp/checkpoint.safetensors")
assert(ok, err)
```

Le chargement d’un modèle préconstruit suit l’allocation. Le chargement sur un
contexte vide peut reconstruire la topologie selon le format. Un MPK s’ouvre
avec `Model.create(path)`, puis ses poids se chargent séparément : le
[tutoriel JavaScript et MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md)
présente le parcours complet.

## Étapes suivantes

- [Page précédente : Layers](01-Layers.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : API : `Mimir.Model`](10-Model.md)
