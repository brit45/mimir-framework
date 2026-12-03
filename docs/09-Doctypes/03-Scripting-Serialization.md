# Doctypes : scripting, contextes et sérialisation

Cette page suit un appel de script jusqu’au modèle C++, puis jusqu’à son
checkpoint. Les prototypes sont des extraits ciblés des déclarations ; les
classes et structures possèdent d’autres membres dans les headers liés.

## `ScriptingRuntime` : interface d’un langage

Source : [ScriptingRuntime.hpp](../../src/scriptings/ScriptingRuntime.hpp).

```cpp
class ScriptingRuntime {
public:
    virtual ~ScriptingRuntime() = default;
    virtual void setArgs(const std::string& script_path,
                         const std::vector<std::string>& script_args) = 0;
    virtual bool loadScript(const std::string& filepath) = 0;
    virtual bool executeScript(const std::string& code) = 0;
    virtual void registerAPI() = 0;
};
```

Les méthodes `= 0` imposent le contrat aux implémentations comme `LuaScripting`
et `JSScripting`. Le destructeur virtuel permet de détruire une implémentation
à travers un pointeur vers cette interface.

| Méthode | Entrée et résultat |
| --- | --- |
| `setArgs` | Reçoit le chemin du script et ses arguments, exposés ensuite par le bridge. Les références ne transfèrent aucune propriété. |
| `loadScript` | Charge et exécute un fichier ; le `bool` décrit la réussite de cette exécution. |
| `executeScript` | Exécute du code fourni comme chaîne ; ce n’est pas une étape de construction du modèle. |
| `registerAPI` | Installe les fonctions accessibles au script dans le runtime concerné. |

La configuration des entrées, la préparation des temporaires et la résolution
des modules restent propres à chaque implémentation. Voir
[JSScripting.hpp](../../src/scriptings/JavaScript/jsScripting/JSScripting.hpp)
pour le bridge JavaScript.

## `ScriptingContext` : objets courants du bridge

Source : [ScriptingContext.hpp](../../src/scriptings/ScriptingContext.hpp).
Le type `json` y désigne `nlohmann::json`.

```cpp
class ScriptingContext {
public:
    virtual ~ScriptingContext() = default;
    void resetRuntimeState();
    std::shared_ptr<Model> currentModel;
    std::shared_ptr<Tokenizer> currentTokenizer;
    std::shared_ptr<ConditioningEncoder> currentEncoder;
    std::shared_ptr<AsyncMonitor> asyncMonitor;
    std::vector<DatasetItem> currentDataset;
    std::shared_ptr<DatasetPrefetcher> datasetPrefetcher;
    std::string modelType;
    json modelConfig;
};
```

`currentModel` est le modèle actif du contexte. Un `shared_ptr` conserve une
participation à la propriété de l’objet : le remplacer ou le réinitialiser
ne détruit l’objet que lorsque sa dernière référence propriétaire disparaît.
Le contexte contient aussi les données et services utilisés par les callbacks.

`resetRuntimeState()` libère les références courantes et vide les données de
travail et configurations. Il réinitialise le pointeur de préchargement avant de
vider le dataset. Les logs et l’option de suppression de leur affichage ne sont
pas effacés par cette méthode. Ce contexte ne constitue pas un checkpoint sur disque.

`LuaContext::getInstance()` et `JSContext::getInstance()` donnent accès à leurs
contextes respectifs ; leurs déclarations se trouvent dans les headers des
bridges. Le modèle et les ressources peuvent survivre à une exécution de script,
selon la durée de vie de ce contexte.

## `LuaScripting` et callbacks compatibles avec l’API C de Lua

Source : [LuaScripting.hpp](../../src/scriptings/Lua/luaScripting/LuaScripting.hpp).

```cpp
class LuaScripting : public ScriptingRuntime {
public:
    LuaScripting();
    ~LuaScripting();
    bool loadScript(const std::string& filepath) override;
    bool executeScript(const std::string& code) override;
    lua_State* getState() { return L; }
    void registerAPI() override;
private:
    lua_State* L;
    static int lua_createModelFromGraph(lua_State* L);
    static int lua_exportArchitectureMpk(lua_State* L);
};
```

Le constructeur crée l’état Lua et enregistre l’API ; le destructeur le ferme.
`getState()` retourne un pointeur **emprunté** : l’appelant ne doit pas fermer
cet état ni conserver le pointeur après destruction de `LuaScripting`.
Les méthodes de callback montrées sont privées ; les scripts y accèdent par
les noms enregistrés dans `registerAPI()`.

La signature attendue par Lua est `int (*)(lua_State*)`, appelée `lua_CFunction`.
`L` donne accès à la pile Lua ; le `int` retourné est le **nombre de résultats
empilés**, pas un code de succès du moteur. Par exemple, un callback peut
empiler `false` puis un message et retourner `2`.

Les headers Lua sont inclus dans un bloc `extern "C"` pour leurs déclarations
C. Les classes de Mímir et leurs méthodes restent du C++ ; ces callbacks ne
définissent pas une ABI C générale permettant d’utiliser tout le moteur.

## `NativeBridge::execute` : transport des bridges externes

Source : [NativeBridge.hpp](../../src/scriptings/NativeBridge.hpp).
`NativeBridge` est un namespace, pas une classe.

```cpp
namespace NativeBridge {
using Prepare = std::function<std::vector<std::string>(const json&)>;
bool execute(LuaScripting& native, ScriptingContext& context,
             const std::string& script_path, const std::vector<std::string>& script_args,
             const json& conf, const std::string& conf_path, const std::string& conf_dir,
             const Prepare& prepare, const std::string& language);
}
```

`native` et `context` sont des références empruntées, valides durant tout
l’appel synchrone. `Prepare` reçoit les globales exposées et prépare la liste
des arguments du processus externe. `language` identifie le bridge dans les logs.
Le retour `true` exige une exécution terminée avec succès, transport compris.

L’[implémentation](../../src/scriptings/NativeBridge.cpp) échange temporairement
le contexte externe avec celui de référence Lua et le restaure par une garde
de portée. Un verrou commun sérialise ces exécutions. La présence de
`shared_ptr` dans le contexte ne rend donc pas les appels de scripting
concurrents indépendants. Le transport actuel utilise un canal POSIX dédié.

```text
Script JS : nn.Module.build(...) ou Serialization.export_mpk(...)
  → bridge JS et requête synchrone
  → NativeBridge : appel du callback enregistré dans l’état Lua privé
  → callback C++ : conversion des arguments et accès au ScriptingContext
  → Model / ScriptedGraphModel / sérialisation native
  → résultats Lua puis valeurs ou erreur du bridge externe
```

Les erreurs Lua et tuples `nil, message` ou `false, message` sont adaptés par
chaque bridge : exception JS/C#, ou résultat d’erreur Rust. Le détail des
valeurs acceptées et des retours bruts appartient aux
[références de scripting](../03-API-Reference/00-Scripting-Contract.md).

## Options et fonctions de sérialisation C++

Source : [Serialization.hpp](../../src/Serialization/Serialization.hpp).
Les types et fonctions suivants appartiennent au namespace
`Mimir::Serialization`. Voici une sélection des options avec leurs défauts :

```cpp
namespace Mimir::Serialization {
enum class CheckpointFormat { SafeTensors, RawFolder, DebugJson, Onnx };

struct SaveOptions {
    CheckpointFormat format = CheckpointFormat::SafeTensors;
    bool save_optimizer = false;
    bool save_tokenizer = true;
    bool save_encoder = true;
};

struct LoadOptions {
    CheckpointFormat format = CheckpointFormat::SafeTensors;
    bool load_optimizer = false;
    bool load_tokenizer = true;
    bool load_encoder = true;
    bool strict_mode = true;
    bool validate_checksums = true;
    std::string mapping_json;
    bool apply_model_name = true;
    bool apply_model_config = true;
    bool load_layer_metadata = true;
    bool metadata_only = false;
};

bool save_checkpoint(Model& model, const std::string& path,
                     const SaveOptions& options, std::string* error = nullptr);
bool load_checkpoint(Model& model, const std::string& path,
                     const LoadOptions& options, std::string* error = nullptr);
}
```

| Élément | Contrat |
| --- | --- |
| `Model& model` | Objet emprunté. Le chargement peut modifier configuration, topologie, poids et ressources selon le format et les options. |
| `path` | Fichier SafeTensors/ONNX/DebugJSON ou dossier RawFolder. Le format C++ est choisi par `options.format`. |
| `options` | Structure lue par référence constante ; aucun transfert de propriété. Les options C++ ne sont pas toutes exposées par les bindings. |
| `error` | Pointeur facultatif vers une chaîne appartenant à l’appelant. En cas d’échec, lire son message après le retour `false`. |
| Retour `bool` | Réussite de l’opération de sauvegarde ou de chargement, distincte du nombre de résultats d’un callback Lua. |

`detect_format(const std::string& path)` retourne un `CheckpointFormat`.
L’auto-détection doit être demandée par l’appelant C++ ; elle ne découle pas
du seul fait d’appeler `load_checkpoint`. Le binding de script sait l’effectuer
lorsque le format est omis. DebugJSON est en écriture seulement ; les limites
d’opérateurs ONNX sont décrites dans la [référence de sérialisation](../03-API-Reference/16-Serialization.md).

Le chargement est protégé par une
[transaction native](../../src/Serialization/CheckpointLoadTransaction.hpp).
Sa [fonction d’entrée](../../src/Serialization/Serialization.cpp) valide la
transaction après réussite et demande la restauration lors d’un échec.

### Cas particulier de l’export MPK

MPK ne figure pas dans `CheckpointFormat`. `Serialization.export_mpk` passe par
le callback privé `LuaScripting::lua_exportArchitectureMpk`, défini dans
[LuaScriptingArchitectureExport.cpp](../../src/scriptings/Lua/luaScripting/LuaScriptingArchitectureExport.cpp).
Il extrait les métadonnées natives et utilise les codecs partagés
`mpk.lua`, `mpk_tools.lua` et `mpk_layers.lua` sous `ROOTWORK`.
Le package source ou binaire contient l’architecture ; les poids se sauvegardent
avec `save_checkpoint` dans un checkpoint séparé.

## Poursuivre la lecture

- [Index Doctypes](00-INDEX.md)
- [Modèle, couches et tenseurs](01-Model-Layer-Tensor.md)
- [Runtimes et planification](02-Runtimes-Planning.md)
- [Composition JS et export MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md)
