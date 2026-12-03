# Vue d’ensemble de l’API et des bridges

Trouver rapidement le contrat API réel et les paramètres utilisables.

**Public concerné :** Développeur et utilisateur intermédiaire/avancé.

> **Prérequis**
>
> Connaître les commandes de base de Mímir.

La table publique est enregistrée dans
`src/scriptings/Lua/luaScripting/LuaScripting.cpp`. Les implémentations sont
réparties dans les autres `LuaScripting*.cpp` du même répertoire.

Le contrat système commun (noms globaux et alias, partagé entre langages de
scripting) est défini dans [ScriptingContext.hpp](../../src/scriptings/ScriptingContext.hpp).
JavaScript, Rust et C# réutilisent les callbacks natifs enregistrés. La
composition objet `Mimir.nn` est propre au bridge JavaScript.

La specification officielle du contrat de scripting est ici: [docs/03-API-Reference/00-Scripting-Contract.md](00-Scripting-Contract.md).

Pour utiliser directement le moteur dans un programme C++, consultez
[la bibliothèque et son intégration CMake](../01-Getting-Started/07-Library.md).
Le package `Mimir` expose la cible `Mimir::Core` et les en-têtes natifs, dont
`Model.hpp` et les sous-modules de sérialisation.

## Modules principaux

- `Mimir.Model` : création par registre, configuration ou graphe validé, allocation, initialisation, forward/backward et entraînement
- `Mimir.Architectures` : liste et config par défaut des architectures (+ `info`, `dtypes`)
- `Mimir.Serialization` : checkpoints, ONNX, imports externes et export d’architecture MPK
- `Mimir.Tokenizer` : tokenize/detokenize, BPE
- `Mimir.Dataset` : chargement et itération (selon scripts)
- `Mimir.Database` : builder de chargement avec cache
- `Mimir.IO` : lecture d'images (RGB u8)
- `Mimir.Layers` : inspection du graphe courant par type
- `Mimir.Memory`, `Guard`, `MemoryGuard`, `Allocator` : gestion mémoire
- `Mimir.Htop`, `Mimir.Viz` : monitoring
- `Mimir.Distributed` : initialisation MPI, rang, taille et synchronisation
- `Mimir.Benchmark` : horloge monotone pour mesurer les durées
- Environnement : variables `MIMIR_*` runtime/bridge

Pages de référence associées :

| Sujet | Référence |
| --- | --- |
| Modèles et registre | [`Model`](10-Model.md), [`Architectures`](11-Architectures.md) |
| Données et texte | [`Dataset`](13-Dataset.md), [`Tokenizer`](12-Tokenizer.md), [`IO`](21-IO.md) |
| Mémoire et observation | [Mémoire](14-Memory.md), [Viz et Htop](15-Viz-Htop.md) |
| Artefacts | [Formats et cycle](02-Serialization.md), [options et imports](16-Serialization.md) |
| Inspection des couches | [`Layers`](18-Layers-Module.md) |
| Conventions | [Variables globales](19-Globals.md), [environnement](22-Environment-Variables.md) |
| Bridges | [JavaScript](21-JavaScript-API.md), [Rust](23-Rust-API.md), [C#](24-CSharp-API.md) |
| Composition JS | [Tutoriel `nn.Module`, gradients et MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md) |
| Moteur C++ | [Correspondance des callbacks](20-Lua-API-Cpp-Mapping.md), [Doctypes](../09-Doctypes/00-INDEX.md) |

## Convention d’arguments

La plupart des API retournent soit :

- `true/false` + message d’erreur
- ou une table Lua + erreur

Les exemples de scripts dans `scripts/` restent les meilleurs “tests vivants” de l’API.

Ces conventions de retour sont celles de Lua. Les bridges externes convertissent
les erreurs selon leur contrat : exceptions JS/C# ou `Err` en Rust. Un accès
aux retours natifs bruts reste disponible dans chaque bridge.

## Étapes suivantes

- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Scripting Contract](00-Scripting-Contract.md)
