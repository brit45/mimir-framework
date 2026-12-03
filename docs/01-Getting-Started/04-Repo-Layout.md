# Organisation du dépôt

Trouver vite où modifier selon le besoin (scripts, modèle, runtime, docs).

**Public concerné :** Débutant qui découvre le dépôt.

> **Prérequis**
>
> Aucun prérequis technique fort.


Repères utiles pour naviguer vite.

## Répertoires

- `src/` : moteur C++ (Model, couches, backends, sérialisation et bridges).
- `scripts/` : workflows, modules, templates et scripts Lua/JS/Rust/C# selon les exemples et bridges disponibles.
- `docs/` : guides, références API, internals, tutoriels et Doctypes.
- `docs/docs_archive/` : ancienne documentation conservée à titre historique.
- `checkpoint/` / `checkpoints/` : checkpoints produits localement.
- `build/` : build CMake (généré).
- `shaders/` : shaders (si backends GPU/compute activés).

## Fichiers clefs (source de vérité)

- API Lua : `src/scriptings/Lua/luaScripting/LuaScripting.cpp`
- Cycle de vie et exécution du graphe : `src/Model.cpp`
- Routage et calcul des opérations : `src/runtimes/RuntimeRouter.cpp`, `src/runtimes/*`
- Métadonnées et déclaration des layers : `src/Layers.hpp`, `src/LayerTypes.hpp`
- Architectures natives : `src/Models/`, classes C++ dérivées de `Model`
- Graphes scriptés validés : `src/Models/ScriptedGraphModel.cpp`
- Composition objet JS : `src/scriptings/JavaScript/jsScripting/NNBootstrap.hpp`
- Registre des architectures : `src/Models/Registry/ModelArchitectures.cpp`
- Sérialisation : `src/Serialization/*`
- CLI : `src/main.cpp`

La [section Doctypes](../09-Doctypes/00-INDEX.md) explique les prototypes et
relations entre ces classes. Le [catalogue](../09-Doctypes/catalogue/index.md)
est généré depuis les sources du moteur, de ses tests et de son outillage ;
les commandes de régénération sont données dans son index.

## Scripts importants

- Exemples : `scripts/examples/`
- Entraînement : `scripts/training/`
- Modules partagés : `scripts/modules/` (args, tokenizer base, resume checkpoint, etc.)

## Étapes suivantes

- [Page précédente : CLI (binaire `mimir`)](03-CLI.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Smoketest (5 minutes)](05-Smoketest.md)
