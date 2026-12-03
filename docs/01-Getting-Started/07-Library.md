# Utiliser Mímir comme bibliothèque C++

Mímir peut être intégré à un programme C++ sans lancer son CLI. La cible CMake
`mimir_core` contient le moteur natif ; la cible publique `Mimir::Core` transporte
les en-têtes, les définitions de compilation et les dépendances nécessaires.
Cette page décrit une installation réutilisable par un projet externe.

## Sur cette page

- [Compiler et installer](#compiler-et-installer)
- [Créer un programme consommateur](#créer-un-programme-consommateur)
- [Intégrer directement les sources](#intégrer-directement-les-sources)
- [Dépendances et compatibilité](#dépendances-et-compatibilité)
- [Étapes suivantes](#étapes-suivantes)

## Compiler et installer

Depuis la racine du dépôt, cette configuration produit une bibliothèque statique
CPU sans interface, runtime GPU, bridge optionnel, test ou exécutable CLI :

```bash
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release \
  -DMIMIR_BUILD_CLI=OFF -DBUILD_SHARED_LIBS=OFF \
  -DMIMIR_ENABLE_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DENABLE_SFML=OFF -DMIMIR_VIZ_BACKEND=NONE \
  -DENABLE_VULKAN=OFF -DENABLE_OPENCL=OFF \
  -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF \
  -DENABLE_SCRIPTING_JS=OFF -DENABLE_SCRIPTING_RUST=OFF \
  -DENABLE_SCRIPTING_CSHARP=OFF \
  -DENABLE_FFMPEG=OFF -DENABLE_LZ4=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/install-mimir"
cmake --build build-lib --target mimir_core --parallel 2
cmake --install build-lib
```

Lua, SQLite et les threads restent des dépendances du moteur. OpenMP reste
optionnel ; ajoutez `-DENABLE_OPENMP=OFF` pour compiler sans ce parallélisme.
Les options des autres fonctionnalités restent utilisables : les désactiver
ici limite les dépendances de cette première intégration.

Pour une bibliothèque partagée, utilisez `-DBUILD_SHARED_LIBS=ON` dans un autre
dossier de build. Sur Linux, les sorties sont respectivement `libmimir_core.a`
et `libmimir_core.so`. Une bibliothèque statique Mímir ne signifie pas que
les bibliothèques système ou le programme final sont entièrement statiques.
`BUILD_MIMIR_STATIC` concerne le binaire CLI Linux statique et ne sélectionne
pas le format de la bibliothèque.

L'installation contient les en-têtes sous `include/mimir/`, en conservant
l'arborescence des sous-modules, et un package CMake `MimirConfig.cmake` dans
le répertoire de bibliothèques de l'installation. `CMAKE_INSTALL_LIBDIR` peut
faire varier ce répertoire entre `lib`, `lib64` ou un chemin propre au système.

## Créer un programme consommateur

Dans un autre dossier, créez un `CMakeLists.txt` :

```cmake
cmake_minimum_required(VERSION 3.15)
project(mon_programme LANGUAGES CXX)

find_package(Mimir CONFIG REQUIRED)

add_executable(mon_programme main.cpp)
target_link_libraries(mon_programme PRIVATE Mimir::Core)
```

La cible transmet le niveau C++17 et les options publiques du moteur. Il n'est
pas nécessaire de recopier manuellement les chemins internes ou une liste de
`-l...`. Les inclusions `#include <Model.hpp>` et
`#include <Serialization/Serialization.hpp>` fonctionnent avec le package
installé et avec les sources ajoutées par `add_subdirectory`. Après installation,
les formes préfixées `<mimir/Model.hpp>` et
`<mimir/Serialization/Serialization.hpp>` sont également disponibles.

Le programme suivant construit une couche linéaire native de deux entrées vers
une sortie et exécute une inférence :

```cpp
#include <Model.hpp>
#include <iostream>
#include <vector>

int main() {
    Model model;
    model.setName("native_linear");
    model.modelConfig = {{"type", "native_linear"}, {"input_dim", 2}, {"output_dim", 1}};
    model.push("linear", "Linear", 3);
    auto& linear = model.getMutableLayers().back();
    linear.inputs = {"__input__"};
    linear.output = "x";
    linear.in_features = 2;
    linear.out_features = 1;
    linear.use_bias = true;

    model.allocateParams();
    model.initializeWeights("xavier", 7);
    const auto output = model.forwardPass(std::vector<float>{1.f, 2.f}, false);
    std::cout << output.at(0) << '\n';
}
```

Configurez le programme avec le préfixe où Mímir a été installé. Adaptez
`/chemin/vers/tensor-2/install-mimir` à votre installation :

```bash
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH=/chemin/vers/tensor-2/install-mimir
cmake --build build --parallel 2
./build/mon_programme
```

`Model` est la classe C++ du moteur. Les fonctions `Mimir.Model.*` de la
documentation scripting opèrent, elles, sur le modèle courant du contexte de
script. Un programme natif gère directement la durée de vie de ses instances
`Model`, de ses données et de ses optimiseurs. L'allocation des paramètres et
leur initialisation ou chargement précèdent le premier forward.

Les messages du logger du moteur sont silencieux tant que le programme n'attache
pas de flux. Après inclusion de `<FrameworkLog.hpp>` et `<iostream>`, appelez
`framework_log_set_stream(&std::clog, false)` pour les recevoir sans les détails
réservés aux fichiers, ou passez `true` pour inclure ces détails. Le flux doit
rester vivant tant qu'il est attaché ; `framework_log_set_stream(nullptr)` le
détache. Le programme hôte n'a aucun symbole de journalisation à implémenter.

## Intégrer directement les sources

Un projet peut aussi ajouter le dépôt comme sous-répertoire CMake, sans
installation intermédiaire. Définissez les options de Mímir avant
`add_subdirectory`, puis liez la même cible publique :

```cmake
set(MIMIR_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(MIMIR_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ENABLE_SFML OFF CACHE BOOL "" FORCE)
set(MIMIR_VIZ_BACKEND NONE CACHE STRING "" FORCE)
set(ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(ENABLE_OPENCL OFF CACHE BOOL "" FORCE)
set(ENABLE_CUDA OFF CACHE BOOL "" FORCE)
set(ENABLE_ROCM OFF CACHE BOOL "" FORCE)

add_subdirectory("/chemin/vers/tensor-2" mimir-build)
add_executable(mon_programme main.cpp)
target_link_libraries(mon_programme PRIVATE Mimir::Core)
```

Ce fragment s'insère dans le `CMakeLists.txt` du programme à la place de
`find_package`. Il utilise les sources à leur emplacement actuel ; le package
installé permet de distribuer les en-têtes et la bibliothèque séparément.

## Dépendances et compatibilité

Le package recherche les dépendances correspondant aux fonctionnalités
compilées. Pour le profil CPU ci-dessus, il faut disposer des fichiers de
développement Lua 5.3+, SQLite 3.24+, du support des threads et, s'il est activé,
d'OpenMP. Les profils avec GUI, GPU, FFmpeg ou MPI nécessitent leurs SDK et
bibliothèques respectifs sur la machine consommatrice.
Le package exige la même version majeure et mineure de Lua que celle utilisée
à la compilation ; les versions correctives restent acceptées.

La cible exportée propage les macros qui influencent les en-têtes du moteur.
Utilisez-la pour conserver la même configuration entre le programme et la
bibliothèque. Une bibliothèque partagée doit aussi être trouvable par le
chargeur du système au lancement du programme ; les règles de déploiement
restent celles de Linux, macOS ou Windows.

L'interface native expose des types C++ et STL. Recompilez le consommateur avec
une chaîne de compilation, une bibliothèque standard et des options ABI
compatibles avec le moteur ; le package CMake ne garantit pas une ABI C++
stable entre compilateurs ou versions du projet.

## Étapes suivantes

- [Installation et options de compilation](02-Installation.md)
- [Cycle de vie d'un modèle](../02-User-Guide/02-Model-Lifecycle.md)
- [Classe native `Model`](../04-Architecture-Internals/10-Model-Class.md)
- [Doctypes C/C++ : prototypes du moteur](../09-Doctypes/00-INDEX.md)
- [Sérialisation et formats de modèles](../03-API-Reference/16-Serialization.md)
