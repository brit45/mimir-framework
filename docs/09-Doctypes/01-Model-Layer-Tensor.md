# Doctypes : Model, Layer, tensor et registre

Cette page explique les objets qui décrivent et possèdent un modèle. Les
prototypes sont des extraits des headers actuels. Le [catalogue complet](catalogue/index.md)
donne accès aux autres types, membres et structures imbriquées.

## `Model` : graphe, paramètres et cycle de calcul

Sources : [Model.hpp](../../src/Model.hpp) et [Model.cpp](../../src/Model.cpp).

```cpp
class Model {
public:
    Model();
    virtual ~Model();
    size_t totalParamCount() const;
    void allocateParams();
    void initializeWeights(const std::string& method = "xavier", unsigned int seed = 0);

    std::vector<float> forwardPass(const std::vector<float>& input, bool training = true);
    const std::vector<float>& forwardPassView(const std::vector<float>& input, bool training = true);
    Gradients backwardPass(const std::vector<float>& loss_gradient);
    void zeroGradients();
    void optimizerStep(Optimizer& opt, float learning_rate, const Gradients* gradients = nullptr);

    void push(const std::string& name, const std::string& type, size_t params_count);
    Layer* getLayerByName(const std::string& name);
    const std::vector<Layer>& getLayers() const;
    std::vector<Layer>& getMutableLayers();
    void invalidateGraphCaches() noexcept;
};
```

| Appel ou résultat | Contrat |
| --- | --- |
| `totalParamCount()` | Nombre de paramètres déclarés par les couches, distinct de la présence effective d’une allocation. |
| `allocateParams()` | Crée les blocs de poids et rattache les pointeurs des couches ; doit précéder initialisation et chargement dans un modèle déjà construit. |
| `initializeWeights(method, seed)` | Initialise les paramètres alloués selon la méthode demandée et le seed. |
| `forwardPass(input, training)` | Reçoit un vecteur plat et rend un vecteur possédé par l’appelant. |
| `forwardPassView(input, training)` | Rend une vue sur le résultat interne, valide jusqu’au prochain forward ; la copier si elle doit être conservée. |
| `backwardPass(loss_gradient)` | Consomme le gradient par rapport à la sortie du forward d’entraînement valide. Le chemin moderne écrit les gradients dans les couches. |
| `zeroGradients()` | Remet les gradients à zéro et efface les snapshots de forward ; l’appeler avant le forward d’entraînement. |
| `optimizerStep(opt, learning_rate, gradients)` | Modifie les paramètres et l’état de l’optimiseur passé par référence. Le pointeur final peut être nul dans le chemin usuel. |
| `push(name, type, params_count)` | Ajoute une couche à la topologie ; cette opération seule ne définit pas toutes ses dimensions et connexions. |
| `getLayerByName(name)` | Pointeur emprunté vers une couche, ou `nullptr` si elle n’existe pas. |
| `getLayers()` / `getMutableLayers()` | Référence empruntée vers la topologie, en lecture ou écriture. |

Les couches et les blocs de poids appartiennent au modèle. Modifier le vecteur
de couches peut invalider les pointeurs obtenus auparavant. Une reconstruction
doit rétablir les dimensions et connexions, invalider les caches du graphe et
refaire les allocations nécessaires. Le constructeur validé
`ScriptedGraphModel` assure ces contrôles pour les graphes scriptés.

`Model` expose aussi des surcharges entières et des entrées nommées. Les
prototypes `forwardPassNamed` et `forwardPassNamedView` distinguent les tables
de flottants et d’identifiants. Le routage détaillé appartient au
[contrat des entrées](../03-API-Reference/10-Model.md).

Le type de retour historique `Gradients`, déclaré dans
[Autograd.hpp](../../src/Autograd.hpp), contient un dictionnaire de gradients
par indice. Ne supposez pas que le retour de `backwardPass` est une copie de
tous les gradients modernes : les runtimes les déposent notamment dans
`Layer::grad_weights`, utilisés par l’optimiseur.

## `Layer` : description d’une opération

Sources : [Layers.hpp](../../src/Layers.hpp) et
[LayerTypes.hpp](../../src/LayerTypes.hpp).

```cpp
struct Layer {
    std::string name;
    std::string type;
    LayerType type_enum = LayerType::UNKNOWN;
    size_t params_count;
    Mimir::DType dtype = Mimir::DType::F32;
    Mimir::DType accumulation_dtype = Mimir::DType::F32;
    tensor* weight_block = nullptr;
    std::string shared_weights_from;
    std::vector<float> weights;
    std::vector<float> grad_weights;
    std::vector<std::string> inputs;
    std::string output;

    Layer() = default;
    Layer(const std::string& n, const std::string& t, size_t pc);
    float* getWeights();
    const float* getWeights() const;
    size_t getWeightsSize() const;
};
```

`name` identifie la couche ; `type` et `type_enum` identifient l’opération.
Le constructeur à trois arguments normalise le nom du type et fixe le nombre
de paramètres. Les champs `inputs` et `output` relient les tenseurs par leur nom.
Les champs supplémentaires, tels que `in_features`, `out_features`,
`kernel_size` ou `shape`, décrivent la géométrie attendue par chaque kernel.

`weight_block` est un pointeur emprunté vers un bloc possédé par le modèle.
`getWeights()` utilise ce bloc s’il existe, sinon le vecteur de compatibilité
`weights`. `getWeightsSize()` rend le nombre de scalaires accessibles selon ce
stockage. `grad_weights` conserve les gradients des paramètres ; une opération
sans paramètres peut néanmoins propager un gradient vers ses entrées.

Une `Layer` est un descripteur utilisé par les runtimes. Elle ne contient pas
une méthode virtuelle `forward()` spécifique à chaque opération. Les kernels
sont sélectionnés à partir de son type et de ses métadonnées.

## `tensor` : possession du stockage de poids

Sources : [tensors.hpp](../../src/tensors.hpp) et [tensors.cpp](../../src/tensors.cpp).
Le nom du type commence effectivement par une minuscule.

```cpp
struct tensor {
    tensor() = default;
    explicit tensor(size_t size);
    explicit tensor(const std::vector<float>& values);
    explicit tensor(size_t size, bool dynamic);
    tensor(const tensor& other) = delete;
    tensor& operator=(const tensor& other) = delete;
    tensor(tensor&& other) noexcept;
    tensor& operator=(tensor&& other) noexcept;
    ~tensor();

    float* getData();
    const float* getData() const;
    size_t getSize() const;
    bool isStreamed() const;
    void forEachChunk(const std::function<void(float*, size_t, size_t)>& visitor);
    void releaseStreamedPages() const noexcept;
};
```

`size` compte des éléments `float`. Le constructeur avec `dynamic=true` passe
par l’allocateur dynamique ; l’accès peut matérialiser le stockage. Le type
possède sa ressource et la libère au destructeur. La copie est interdite pour
éviter de dupliquer la propriété du même handle ; le déplacement transfère
la ressource et neutralise l’ancien propriétaire.

Les pointeurs de `getData()` sont empruntés. Un stockage streamé se parcourt
avec `forEachChunk` ; le callback reçoit le pointeur du segment, son offset et
sa taille, tous deux exprimés en éléments `float` et non en octets. L’offset
est relatif au début du tenseur. Ne conservez pas une adresse de pages après
leur libération.
Le catalogue détaille aussi l’allocateur et ses types de handles.

## `Mimir::TypedTensor` et `Mimir::DType` : forme et type numérique

Sources : [TypedTensor.hpp](../../src/TypedTensor.hpp) et [DType.hpp](../../src/DType.hpp).

```cpp
namespace Mimir {
class TypedTensor {
public:
    TypedTensor() = default;
    TypedTensor(std::vector<int> shape, DType dtype);
    DType dtype() const;
    const std::vector<int>& shape() const;
    size_t numel() const;
    size_t size_bytes() const;
    bool differentiable() const;
    void* data();
    const void* data() const;
    double get(size_t index) const;
    void set(size_t index, double value);
    std::vector<float> toFloat32() const;
};
}
```

`shape` décrit les dimensions et `dtype` choisit le type de stockage. Le
constructeur reçoit la forme par valeur et la conserve. `TensorStorage` est
un `std::variant` de vecteurs numériques, comprenant entiers, booléens et
flottants. `data()` est volontairement non typé : interpréter son adresse
en tenant compte de `dtype()`, sans présumer un `float*`.

`numel()` compte les éléments ; `size_bytes()` compte les octets. `get` et
`set` contrôlent l’indice et effectuent les conversions prévues par le type.
`toFloat32()` rend une copie convertie. Les méthodes template `values<T>()`
donnent une référence au vecteur du type demandé ; celui-ci doit correspondre
à l’alternative active du stockage.

`DType` est une énumération, avec notamment `F16`, `BF16`, `F32`, `F64` et les
types entiers. `differentiable()` indique un type flottant ; cela ne promet
pas que chaque opération de chaque backend possède un backward correspondant.
Les entrées haut niveau `Model::forwardPass` présentées plus haut restent
des vecteurs `float`, même si des chemins typés existent dans le moteur.

## `BasicMLPModel` : exemple d’architecture dérivée

Source : [BasicMLPModel.hpp](../../src/Models/MLP/BasicMLPModel.hpp).

```cpp
class BasicMLPModel : public Model {
public:
    BasicMLPModel();
    void buildFromConfig(const Config& cfg);
    const Config& getConfig() const;
    StepStats trainStep(const std::vector<float>& input,
                        const std::vector<float>& target,
                        Optimizer& opt, float learning_rate);
    std::optional<TrainStepResult> trainStep(const TrainStepRequest& request) override;
    static void buildInto(Model& model, const Config& cfg);
};
```

`Config` et `StepStats` sont des structures imbriquées documentées dans le
catalogue. La première fixe les dimensions et le dropout ; la seconde rend
la perte et des mesures des gradients. `buildFromConfig` conserve la config et
construit la topologie. La variante statique `buildInto` remplit un `Model`
fourni par l’appelant, sans créer un autre propriétaire.

Le `trainStep` spécialisé reçoit entrées, cible et optimiseur empruntés ; il
enchaîne remise à zéro, forward, perte, backward et mise à jour des poids.
La surcharge avec `TrainStepRequest` adapte ce contrat au pilote générique.
Un résultat `std::nullopt` signifie que cette requête n’a pas été traitée par
le hook spécialisé. La classe de base dispose du même hook optionnel.

## `ScriptedGraphModel` : construction validée depuis un descripteur

Source : [ScriptedGraphModel.hpp](../../src/Models/ScriptedGraphModel.hpp).

```cpp
class ScriptedGraphModel : public Model {
public:
    explicit ScriptedGraphModel(const nlohmann::json& descriptor);
};
```

Le constructeur reçoit un descripteur JSON emprunté pendant l’appel. Il valide
les types de couches, formes, paramètres et connexions, puis conserve la
configuration utile dans le modèle. Le descripteur n’a pas à rester vivant
après la construction. Allocation et initialisation des poids restent des
étapes distinctes.

Le bridge JS transmet ici le graphe tracé par `nn.Module.build()` via le
callback natif `Model.create_from_graph`. La même fabrique permet de reconstruire
les graphes MPK pris en charge. Voir le [tutoriel JS](../08-Tuto/18-Tuto-Architecture-JavaScript.md).

## `ModelArchitectures::Registry` et `Entry` : fabriquer un modèle

Source : [ModelArchitectures.hpp](../../src/Models/Registry/ModelArchitectures.hpp).

```cpp
namespace ModelArchitectures {
using CreateFn = std::function<std::shared_ptr<Model>(const json&)>;

class Registry {
public:
    static Registry& instance();
    void registerArchitecture(Entry entry);
    const Entry* find(const std::string& name) const;
    std::vector<std::string> list() const;
    json defaultConfig(const std::string& name) const;
    std::shared_ptr<Model> create(const std::string& name, const json& config) const;
};
}
```

`Entry` rassemble `name`, `description`, `default_config` et la fabrique
`CreateFn`, avec l’origine et le chemin source éventuel. Le registre conserve
les entrées ; `find` rend un pointeur emprunté ou nul. `list` et `defaultConfig`
rendent des valeurs possédées par l’appelant. `create` fusionne la configuration
et appelle la fabrique, qui rend un modèle détenu par `shared_ptr`.

La fonction libre `ModelArchitectures::create(name, config)` délègue au
singleton. `createFromConfig` accepte une configuration complète, avec des
pointeurs de sortie optionnels pour la config effective et le nom choisi.
Le type inconnu et les configurations invalides produisent des erreurs C++,
converties par les bridges en leurs retours ou exceptions documentés.

## Lire la suite

- [Index et notation des prototypes](00-INDEX.md)
- [Runtimes, routage et planification](02-Runtimes-Planning.md)
- [Scripting et sérialisation](03-Scripting-Serialization.md)
- [Catalogue de toutes les classes](catalogue/index.md)
