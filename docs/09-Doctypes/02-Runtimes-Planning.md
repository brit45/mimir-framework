# Doctypes : runtimes, routage et planification

Cette page explique les types qui exécutent les couches de `Model`. Les
prototypes sont des extraits ciblés des déclarations C++ actuelles ; les membres
non présentés restent décrits dans les headers liés.

## `AbstractRuntime` : contrat d’exécution d’une couche

Source : [AbstractRuntime.hpp](../../src/runtimes/AbstractRuntime.hpp),
implémentation commune [AbstractRuntime.cpp](../../src/runtimes/AbstractRuntime.cpp).

```cpp
class AbstractRuntime {
public:
    virtual ~AbstractRuntime() = default;
    virtual const char* name() const = 0;
    virtual bool initialize(const RuntimeConfig& cfg) = 0;
    virtual void shutdown() = 0;
    virtual bool isInitialized() const = 0;

    virtual bool forwardLayer(
        const std::vector<const std::vector<float>*>& inputs,
        std::vector<std::vector<float>>& outputs,
        const Layer& layer,
        bool training
    ) = 0;

    virtual bool backwardLayer(
        const std::vector<const std::vector<float>*>& inputs,
        const std::vector<const std::vector<float>*>& grad_outputs,
        std::vector<std::vector<float>>& grad_inputs,
        Layer& layer,
        bool training
    );

    virtual RuntimeCapabilityLevel queryForwardCapability(LayerType type) const;
    virtual RuntimeCapabilityLevel queryBackwardCapability(LayerType type) const;
};
```

`= 0` rend une méthode virtuelle pure : une implémentation concrète doit la
fournir. `CpuRuntime final : public AbstractRuntime`, déclaré dans
[CpuRuntime.hpp](../../src/runtimes/cpu/CpuRuntime.hpp), est l’implémentation CPU.
Ses méthodes portent `override`, ce qui fait vérifier leur signature par le
compilateur. `final` empêche de dériver une autre classe de `CpuRuntime`.

| Paramètre ou retour | Sens et durée de vie |
| --- | --- |
| `inputs` | Liste de pointeurs empruntés vers les vecteurs d’entrée. Le runtime les lit pendant l’appel ; le propriétaire doit les garder vivants. |
| `outputs` | Vecteurs de sortie écrits chez l’appelant. Plusieurs sorties permettent notamment `Split` et `Chunk`. |
| `const Layer& layer` | Métadonnées de la couche, consultées sans modification pendant le forward. |
| `training` | Mode demandé au calcul, utilisé notamment pour les opérations stochastiques. |
| `grad_outputs` | Gradients reçus depuis les consommateurs, dans l’ordre des sorties. |
| `grad_inputs` | Gradients produits, dans l’ordre des entrées. |
| `Layer& layer` du backward | Référence modifiable pour écrire les gradients de paramètres, notamment `grad_weights` et `grad_bias`. |
| `bool` d’exécution | `true` signifie que ce backend a effectué l’opération ; `false` signifie qu’il ne l’a pas exécutée avec succès. |

Les votes de support ne calculent pas la couche. Les niveaux déclarés sont
`Unsupported`, `HostFallback`, `Native` et `NativeOptimized`. Un niveau
`HostFallback` indique un chemin passant par l’hôte ; il ne démontre pas un
kernel GPU. Les variantes `queryForwardOperationCapability` et
`queryBackwardOperationCapability` affinent le vote pour les métadonnées et
entrées effectives d’une opération.

Les méthodes `forwardLayerWithContext` et `backwardLayerWithContext` complètent
ce contrat avec `RuntimeForwardContext` et `RuntimeBackwardContext` : masque
stochastique, autocast, connexions résiduelles et sorties sauvegardées. Les
pointeurs vers ces buffers sont empruntés. Le forward d’entraînement doit
conserver les données nécessaires jusqu’au backward qui les utilise.

## `RuntimeRouter` : choisir et appeler un backend

Source : [RuntimeRouter.hpp](../../src/runtimes/RuntimeRouter.hpp),
implémentation [RuntimeRouter.cpp](../../src/runtimes/RuntimeRouter.cpp).

```cpp
class RuntimeRouter {
public:
    static RuntimeRouter& instance();

    AbstractRuntime* selectForwardRuntimeForLayer(
        const Layer& layer, bool allow_host_fallback = false) const;

    void planForwardLayerRoutes(const std::vector<Layer>& layers) const;

    bool dispatchForwardLayer(
        const std::vector<const std::vector<float>*>& inputs,
        std::vector<std::vector<float>>& outputs,
        const Layer& layer,
        bool training,
        AbstractRuntime** selected_runtime = nullptr,
        const RuntimeForwardContext& context = {}
    ) const;

    bool dispatchBackwardLayer(
        const std::vector<const std::vector<float>*>& inputs,
        const std::vector<const std::vector<float>*>& grad_outputs,
        std::vector<std::vector<float>>& grad_inputs,
        Layer& layer,
        bool training,
        AbstractRuntime** selected_runtime = nullptr,
        const RuntimeBackwardContext& context = {}
    ) const;
};
```

`instance()` retourne une référence au routeur partagé. Le routeur conserve
des pointeurs vers les runtimes configurés par `setRuntimes` ; ces pointeurs
n’expriment aucun transfert de propriété. Les runtimes doivent rester vivants
pendant leur utilisation.

`selected_runtime` est un paramètre de sortie optionnel. Passer l’adresse d’un
`AbstractRuntime*` permet de connaître le backend qui a effectivement réussi
le calcul. Le pointeur retourné reste emprunté ; l’appelant ne le détruit pas.
`nullptr` comme argument signifie que l’appelant ne demande pas cette information.

La configuration de base suit ROCm, CUDA, Vulkan, OpenCL, TPU optionnel puis
CPU. Le support effectif, le mode de planification et la calibration peuvent
modifier la route retenue. Un backend doit être initialisé et annoncer une
capacité native pour les routes ordinaires. Le routeur essaie d’autres candidats
lorsqu’un calcul échoue ou produit des valeurs non finies ; une route épuisée
retourne `false` au modèle.

Le routeur prépare des sorties locales et ne publie le résultat retenu qu’après
validation. Il ne faut toutefois pas interpréter chaque retour `false` d’un
runtime appelé directement comme une transaction annulant toutes ses mutations.
`const` sur les méthodes du routeur décrit l’interface ; ses caches de routage
internes peuvent être mis à jour.

## `Mimir::Planning::ExecutionPlan` : décrire l’exécution prévue

Source : [Planner.hpp](../../src/Planning/Planner.hpp).

```cpp
namespace Mimir::Planning {
struct PlannedOp {
    int layer_index = -1;
    FusionKind fusion = FusionKind::NONE;
};

struct ExecutionPlan {
    std::vector<PlannedOp> ops;
    std::vector<uint8_t> skip_layer;
    std::vector<uint8_t> fuse_relu_for_conv2d;
    // Extrait : les autres champs décrivent fusions, tenseurs et buffers.
};

inline ExecutionPlan build_execution_plan_global(
    const std::vector<Layer>& graph,
    const bool training,
    const PlannerMode mode = PlannerMode::Static,
    const bool fusion_enabled = true,
    const bool buffer_reuse = true
);
}
```

Le constructeur de plan reçoit le graphe par référence en lecture et retourne
un objet propriétaire de ses métadonnées. `ops` décrit les opérations prévues ;
`skip_layer` marque les consommateurs intégrés à une fusion. L’indice d’une
couche reste un indice du graphe source, même si son exécution séparée est sautée.

`training` participe au choix des fusions et à la conservation des données du
backward. `fusion_enabled` et `buffer_reuse` autorisent les transformations
correspondantes ; ils ne prouvent pas qu’elles sont applicables à chaque couche.
Les modes sont `Legacy`, `Static` et `Cost`. Les métadonnées supplémentaires
incluent les générations de tenseurs nommés, leurs périodes d’utilisation et
leurs emplacements mémoire. Deux écritures successives de `x` peuvent ainsi
désigner deux valeurs différentes dans le plan.

Un plan contient des décisions et des descriptions de buffers ; il ne possède
pas à lui seul tous les paramètres et activations numériques du modèle.
`Model` conserve le plan et ses états d’exécution. Modifier la topologie impose
d’invalider les caches associés, puis de reconstruire les décisions nécessaires.

## `ExecutionPolicy::CpuScope` : réglage CPU à durée de vie bornée

Source : [ExecutionPolicy.hpp](../../src/Planning/ExecutionPolicy.hpp),
implémentation [ExecutionPolicy.cpp](../../src/Planning/ExecutionPolicy.cpp).

Dans le namespace `Mimir::Planning::ExecutionPolicy` :

```cpp
class CpuScope {
public:
    explicit CpuScope(int workers = 1, CpuAlgorithm algorithm = CpuAlgorithm::Reference);
    ~CpuScope();
    CpuScope(const CpuScope &) = delete;
    CpuScope &operator=(const CpuScope &) = delete;
};
```

Cette classe applique un choix de nombre de workers et d’algorithme CPU pour
la portée courante, puis restaure le choix précédent à sa destruction. L’état
est local au thread. C’est le principe RAII : la durée de vie de l’objet délimite
le réglage, y compris lors d’une sortie par exception. `= delete` interdit les
copies, qui rendraient la restauration ambiguë. Le routeur utilise ce mécanisme
pour appliquer les choix issus de la calibration.

## Suivre un forward et un backward

`Model` résout les noms de tenseurs et prépare le plan. Il appelle ensuite le
routeur, qui sélectionne un runtime et invoque son contrat de couche. Le forward
d’entraînement conserve les informations nécessaires aux dérivées. Le backward
parcourt les couches concernées, propage les gradients d’entrée et remplit les
gradients de paramètres ; l’optimiseur effectue ensuite la mise à jour des poids.

Les helpers du namespace `Autograd`, dans [Autograd.hpp](../../src/Autograd.hpp),
complètent cette chaîne, notamment pour produire des gradients de pertes. Leur
présence ne remplace pas l’implémentation du backward des couches dans les runtimes.

## Pages associées

- [Index Doctypes](00-INDEX.md)
- [Modèle, couches et tenseurs](01-Model-Layer-Tensor.md)
- [Scripting et sérialisation](03-Scripting-Serialization.md)
- [Planification du moteur](../04-Architecture-Internals/22-Planning.md)
- [Développer un runtime](../07-Devs/04-Runtime-Development.md)
