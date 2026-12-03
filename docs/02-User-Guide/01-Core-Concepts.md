# Concepts essentiels

Comprendre le fonctionnement global du framework avec un vocabulaire simple.

**Public concerné :** Débutant non ingénieur jusqu'à intermédiaire.

> **Prérequis**
>
> Connaître les notions entrée/sortie et configuration.


Cette page présente les objets et le cycle de travail communs aux API du framework.

## 1) Un modèle est un graphe de tenseurs nommés

Un modèle est une suite (ou un petit graphe) d’opérations (“layers”) qui :

- lisent des tenseurs **par nom** (ex: `__input__`, `text_ids`)
- écrivent des tenseurs **par nom** (ex: `x`)

L’API native `Model.forward()` accepte ainsi des entrées nommées, que les couches
retrouvent par leurs connexions.

Une architecture du registre est définie en C/C++ dans une classe dérivée de `Model`.
Un prototype peut aussi être composé en JavaScript avec `nn.Module` ou `nn.Sequential`,
puis construite dans le moteur natif par `build()`. Lua et JSON configurent et
exécutent les modèles du registre. MPK transporte les descriptions
d’architecture ; son support reste expérimental. Voir le
[contrat des architectures](../07-Devs/08-Architecture-Contract.md).

### Conventions de noms (pragmatiques)

| Nom | Type | Signification |
| --- | --- | --- |
| `__input__` | float ou ids int | entrée “par défaut” |
| `text_ids` | ids int | entrée texte dédiée (NLP) |
| `x` | float | sortie principale |

Ces noms sont des conventions. Les graphes peuvent déclarer d’autres noms de
sortie ; les modules JS transmettent notamment leur sortie dans la configuration
native. Les dimensions et modalités restent propres à chaque architecture.

## 2) Registre d’architectures (le point d’entrée)

Pour utiliser une architecture enregistrée, demandez au registre de la créer :

- config par défaut : `Mimir.Architectures.default_config(name)`
- création : `Mimir.Model.create(name, cfg)`

Le registre centralise les configurations des modèles (`seq_len`, `mlp_hidden`,
etc.) et leur construction.

Pour composer une nouvelle topologie dans le script, utilisez l’API JS `nn`.
Le [tutoriel architecture JavaScript et MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md)
explique la construction, l’exécution native et l’export avec poids séparés.

## 3) Cycle de vie : construire → allouer → initialiser ou charger

Pour l’API native, les appels suivent cet ordre :

| Étape | Rôle | Erreur typique si oubli |
| --- | --- | --- |
| `create` | choisit type + config et construit la structure native | type inconnu, config vide |
| `allocate_params` | alloue les poids | init/load échoue (pas de params) |
| `init_weights` | init aléatoire | sorties NaN/0 “bizarres” |
| `Serialization.load` | restaure checkpoint | mismatch shapes si cfg incompatible |

`Mimir.Model.build()` est un appel de compatibilité : la topologie est déjà
construite par `create`. La méthode JS `net.build(...)` a un autre rôle : elle
trace `forward`, crée le graphe natif, alloue et initialise les poids par défaut.
Le [cycle de vie détaillé](02-Model-Lifecycle.md) explique l’API native ; le
[tutoriel JS](../08-Tuto/18-Tuto-Architecture-JavaScript.md) présente la composition objet.

## 4) Entrées de l’API native `Model.forward`

| Forme | Exemple | Quand l’utiliser |
| --- | --- | --- |
| liste | `{1,2,3}` ou `{0.1, 0.2}` | mono-input rapide |
| map | `{ __input__ = {...}, text_ids = {...} }` | multi-input, types mixtes |

Choisissez la forme attendue par le modèle. L’appel objet JS `net(input)`
utilise les valeurs flottantes correspondant à la forme fixée dans `net.build`.

## 5) Mémoire : MemoryGuard + Allocator

Les limites mémoire et la politique d’allocation se règlent avec :

- `Mimir.MemoryGuard.setLimit(gio)` : limite dure (sécurité)
- `Mimir.Allocator.configure(...)` : pression mémoire (compression/éviction)

Voir la [gestion de la mémoire](09-Memory.md).

## 6) Sérialisation : `Mimir.Serialization.*`

| Artefact | Appel | Contenu |
| --- | --- | --- |
| SafeTensors ou RawFolder | `Serialization.save/load` | Poids et métadonnées natives ; options de reprise selon le format. |
| ONNX | `Serialization.save/load` avec `"onnx"` | Graphe d’inférence et poids, dans le périmètre des opérateurs pris en charge. |
| MPK | `Serialization.export_mpk`, puis `Model.create(path)` | Description d’architecture, avec poids sauvegardés séparément. |
| DebugJSON | `Serialization.save` | Inspection du modèle, en écriture seulement. |

L’import ONNX lit le graphe déclaré ; l’import SafeTensors dépend des noms,
formes et métadonnées disponibles. Voir la
[référence de sérialisation](../03-API-Reference/16-Serialization.md) pour les limites.

## Étapes suivantes

- [Index de la documentation](../00-INDEX.md)
- [Doctypes C/C++ : prototypes et contrats](../09-Doctypes/00-INDEX.md)
- [Page suivante : Workflow modèle (lifecycle)](02-Model-Lifecycle.md)
