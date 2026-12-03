# Entraînement

Lancer un entraînement fiable avec checkpoints et mémoire maîtrisée.

**Public concerné :** Intermédiaire (mais guidé pas à pas).

> **Prérequis**
>
> Comprendre la différence entre entraînement from scratch et reprise.

## Sur cette page

- [Diagramme d'explication](#diagramme-dexplication)
- [Les deux styles d'entraînement](#les-deux-styles-dentraînement)
- [Workflow recommandé étape par étape](#workflow-recommandé-étape-par-étape)
- [VAEText : fenêtres, cache et budget de pas](#vaetext--fenêtres-cache-et-budget-de-pas)
- [Calibration par feedback de validation](#calibration-par-feedback-de-validation)
- [Références](#références)
- [Étapes suivantes](#étapes-suivantes)

## Diagramme d'explication

![Pipeline d'entraînement](../graphs/11_training_pipeline.svg)


Ce guide couvre le workflow complet pour entraîner un modèle Mímir : de la configuration mémoire jusqu'au checkpoint final. Il présente les deux styles disponibles — **haut-niveau** (recommandé pour la plupart des cas) et **boucle manuelle** (pour les entraînements personnalisés).

> **Conseil :** si vous démarrez un nouvel entraînement, commencez par copier le script le plus proche de votre cas dans `scripts/training/` et adaptez les paramètres. C'est la façon la plus fiable de ne pas manquer une étape subtile.

---

## Les deux styles d'entraînement

### Style haut-niveau : `Mimir.Model.train(epochs, lr)`

Le plus simple. Mímir gère lui-même la boucle, le dataset, la validation et les checkpoints. Ce chemin est notamment utilisé par les workflows VAE. Les scripts causal,
T5, Lumen et détecteur possèdent leurs propres entrées de boucle ; consultez
le script de la tâche plutôt que de les remplacer par `Model.train`.

```lua
Mimir.Dataset.load("dataset_2/")
assert(Mimir.Model.train(100, 1e-4))
```

L'implémentation exacte de la boucle dépend de l'architecture. Par exemple, VAEConv calcule reconstruction + KL. La fonction `lua_trainModel` construit un `TrainStepRequest` générique dans `src/scriptings/Lua/luaScripting/LuaScriptingModelAndRegistry.cpp`. Les overrides VAE délèguent leurs calculs spécialisés à `VAETraining`, dans `src/Models/VAETraining.cpp`.

### Style boucle manuelle

Pour les cas où vous devez contrôler précisément chaque étape :

```lua
for epoch = 1, epochs do
    for _, batch in ipairs(dataset) do
        Mimir.Model.zero_grads()
        local output = Mimir.Model.forward(batch.input, true)
        local grad = compute_grad(output, batch.target)  -- votre fonction
        Mimir.Model.backward(grad)
        Mimir.Model.optimizer_step(learning_rate, "adamw")
    end
end
```

> **Note :** la boucle manuelle nécessite que vous calculiez vous-même les gradients de la loss. Pour les architectures complexes (diffusion, VAE), la boucle haut-niveau est beaucoup plus simple car elle intègre les spécificités numériques de chaque modèle.

`optimizer_step` exige le learning rate en premier argument. Le second argument
optionnel vaut `"adamw"` par défaut. Les valeurs acceptées sont `"sgd"`,
`"adam"`, `"adamw"`, `"lion"`, `"adafactor"`, `"radam"`, `"nadam"`,
`"rmsprop"` et `"lamb"`.

Le nom Lua exact est `zero_grads()`. Le nom C++ correspondant est `Model::zeroGradients()`.

---

## Workflow recommandé étape par étape

### 1 — Configurer la mémoire

Cette étape est fortement recommandée avant toute autre. Elle évite les crashs OOM silencieux et active la compression mémoire pour les grands datasets.

```lua
-- Limiter l'utilisation RAM à 10 Go (adapté à votre machine)
pcall(Mimir.MemoryGuard.setLimit, 10)

-- Configurer l'allocateur dynamique
pcall(Mimir.Allocator.configure, {
    max_ram_gb         = 10.0,
    enable_compression = true,
})

-- Activer les optimisations matérielles CPU
pcall(Mimir.Model.set_hardware, true)
```

> **Note :** les appels sont enveloppés dans `pcall()` car ces fonctionnalités sont optionnelles (elles peuvent ne pas être compilées dans certains builds). `pcall` garantit que le script continue même si elles ne sont pas disponibles.

---

### 2 — Charger le tokenizer (si nécessaire)

Certaines architectures texte, comme Transformer, nécessitent un tokenizer. Si vous partez de zéro, créez-en un simple :

```lua
-- Tokenizer minimal pour les tests
Mimir.Tokenizer.create(8192)  -- vocab_size
```

Pour un entraînement sérieux, chargez le tokenizer de base préentraîné :

```lua
-- Recommandé pour les modèles texte
local tok = dofile(ROOTWORK .. "/scripts/modules/base_tokenizer.lua")
assert(tok.load_base({path = "checkpoint/base_tokenizer/tokenizer.json", require = true}))
```

> **Avertissement :** si vous chargez un checkpoint existant à l'étape 5, le tokenizer sera restauré automatiquement depuis le checkpoint (si `save_tokenizer = true` était activé lors de la sauvegarde). Dans ce cas, ne chargez pas un tokenizer séparé pour éviter les conflits de vocab.

---

### 3 — Charger le dataset

```lua
Mimir.Dataset.load("dataset_2/")
```

Le loader indexe récursivement le dossier et associe les modalités par chemin
relatif sans extension. Le cache d'indexation du dataset est optionnel ;
`Dataset.load(dir)` seul ne l'active pas. Il est distinct du cache de tokens
utilisé par le parcours VAEText `all`, décrit ci-dessous.

Pour les modèles texte-seul (legacy) :

```lua
Mimir.Dataset.prepare_sequences(cfg.seq_len)
```

Voir [docs/02-User-Guide/03-Data.md](03-Data.md) pour les détails et limitations.

---

### 4 — Créer, construire et allouer le modèle

```lua
local cfg = {
    image_w      = 64,
    image_h      = 64,
    image_c      = 3,
    latent_h     = 8,
    latent_w     = 8,
    latent_c     = 4,
    base_channels = 16,
}

assert(Mimir.Model.create("vae_conv", cfg))
-- Model.build() n'est plus nécessaire (v3.0+: network construit automatiquement)

assert(Mimir.Model.allocate_params())
```

---

### 5 — Initialiser ou reprendre

**Nouveau modèle :**

```lua
assert(Mimir.Model.init_weights("he", 0))
```

**Reprise d'un entraînement :**

```lua
local ok, err = Mimir.Serialization.load("checkpoint/vae_conv_run1/final", "raw_folder", {
    load_optimizer = true,
    load_tokenizer = true,
    strict_mode = true,
})
assert(ok, err)
print("Checkpoint chargé")
```

---

### 6 — Lancer l'entraînement

```lua
assert(Mimir.Model.train(100, 1e-4))
```

---

### 7 — Sauvegarder

```lua
local ok, err = Mimir.Serialization.save("checkpoint/vae_conv_run1/final", "raw_folder", {
    save_optimizer = true,
    save_tokenizer = true,
})
assert(ok, err)
```

---

## VAEText : fenêtres, cache et budget de pas

Le script `scripts/training/train_vae_texte.lua` active `--text-window-mode all`
pour les nouveaux runs. Il entraîne toutes les fenêtres successives de chaque
fichier, avec padding à la dernière fenêtre. Il ne mélange ni les fichiers ni
les splits. Le nombre de fichiers ne représente donc plus le nombre de mises
à jour d'une époque.

```bash
./run_mimir.sh --lua scripts/training/train_vae_texte.lua -- \
  --dataset-index /chemin/dataset.index.json --dataset-profile pretraining \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json \
  --out-dir checkpoint/vae_text_windows --text-window-mode all \
  --seq-len 128 --d-model 128 --layers 2 --heads 4 \
  --mlp-hidden 256 --latent-tokens 8 --proj-dim 64 \
  --epochs 10 --steps-per-epoch 2000 --autosave-every-steps 1000
```

`--steps-per-epoch 2000` définit ici une époque de 2 000 fenêtres entraînées.
Le curseur continue à la fenêtre suivante à l'époque suivante, sans repartir
au début du shard. Avec `--steps-per-epoch 0` (défaut), une époque parcourt le
corpus complet ; son nombre de pas est découvert progressivement. Dans ce cas,
le script utilise par défaut `--decay-strategy none`, sans warmup automatique ;
un warmup explicite reste possible.

Le cache de tokens est construit progressivement dans `<out-dir>/token-cache`.
Le premier accès vérifie le SHA-256 d'un fichier indexé puis tokenise les blocs
nécessaires. Les lectures suivantes réutilisent les IDs sans charger le texte
entier en mémoire. `--text-token-cache-dir` change sa destination. Ce cache est
un artefact de préparation : il ne remplace pas les poids, les moments de
l'optimiseur ou le curseur sauvegardés dans le checkpoint.

`--autosave-every-steps N` écrit des checkpoints `step_N` ; zéro le désactive
par défaut. Sur un grand corpus, une cadence en pas permet de reprendre avant
la fin d'une passe complète. Les anciens checkpoints sans mode de fenêtres
conservent le mode historique `sample` ; un nouveau run est nécessaire pour
passer à `all`.

Lors d’une reprise, `--out-dir` désigne le run source ; `--output-model` peut
choisir un autre dossier pour les nouveaux checkpoints et journaux. Le chargement
restaure le curseur, l’optimiseur et les contrôles d’identité du dataset tout en
conservant cette nouvelle destination. Le checkpoint source reste inchangé.

Conserver `--hw true` pour les optimisations CPU. Dans ce script, `--cpu-only`
désactive aussi les chemins SIMD ; pour un run CPU accéléré, désactiver les
backends GPU via les variables `MIMIR_DISABLE_*` appropriées au build.

Le [guide VAEText](11-VAEText.md) détaille les profils, l'intégrité du cache,
les objectifs de contenu et les options de validation. Le
[guide des checkpoints](08-Checkpoints.md#reprise-vaetext-au-milieu-dun-shard)
décrit la reprise du prochain token.

## Calibration par feedback de validation

La boucle Lua haut niveau peut ajuster le learning rate effectif à partir de
la validation. Ces paramètres appartiennent à son `modelConfig` ; ils ne sont
pas une politique universelle de tous les scripts. Ce contrôle ne remplace pas
une évaluation indépendante.

### Le principe

Un multiplicateur `val_lr_scale` (initialement `1.0`) est appliqué en permanence au learning rate :

```
lr_effectif = lr_base × val_lr_scale
```

Après chaque validation, Mímir compare la métrique courante (lower is better) au meilleur résultat historique :

- **Amélioration suffisante** (`métrique < meilleur × (1 - val_improve_thresh)`) → **récompense** : `val_lr_scale × val_reward_factor`
- **Dégradation supérieure au seuil** par rapport au meilleur résultat →
  **pénalité** : `val_lr_scale × val_penalty_factor`
- **Plateau** dans la tolérance → facteur inchangé. Le premier point initialise
  la référence ; une métrique négative ou non finie est ignorée.

Le multiplicateur est ensuite clampé dans `[val_lr_scale_min, val_lr_scale_max]` pour éviter les valeurs extrêmes.

**Illustration :**

```
Epoch  1 : val_loss = 0.45  → premier point         → val_lr_scale = 1.000
Epoch  2 : val_loss = 0.42  → amélioration de 6.7 %  → val_lr_scale = 1.050
Epoch  3 : val_loss = 0.43  → dégradation de 2.4 %   → val_lr_scale = 0.735
Epoch  4 : val_loss = 0.41  → amélioration de 2.4 %  → val_lr_scale = 0.772
```

### Paramètres

| Paramètre | Défaut | Description |
| --- | --- | --- |
| `val_feedback_enabled` | `true` | Active le contrôle dans la boucle haut niveau ; `false` le désactive |
| `val_reward_factor` | `1.05` | Facteur de récompense (+5 % LR) |
| `val_penalty_factor` | `0.70` | Facteur de pénalité (−30 % LR) |
| `val_lr_scale_min` | `0.10` | Plancher du multiplicateur (LR ne descend jamais en dessous de 10 %) |
| `val_lr_scale_max` | `1.50` | Plafond du multiplicateur |
| `val_improve_thresh` | `0.001` | L'amélioration doit dépasser 0.1 % pour déclencher la récompense |
| `val_feedback_min_steps` | `0` | Nombre de steps avant activation (0 = immédiat) |

Pour VAEConv, le contrôleur dédié `src/training/VaeValidationFeedback.hpp`
compare la reconstruction et reçoit aussi la KL. Avec `val_kl_feedback_enabled`
et un bêta positif, il peut faire évoluer `kl_beta` selon la zone de KL visée
et les décisions de validation. Un réglage LIVE actif empêche cet ajustement
KL automatique. Le CSV ne constitue pas une garantie que chaque paramètre
interne de ce contrôleur y est sérialisé.

### Exemple de configuration

```lua
local cfg = {
    -- Validation
    validate_every_epochs = 5,

    -- Feedback de calibration
    val_feedback_enabled   = true,
    val_reward_factor      = 1.08,   -- +8 % LR si la validation s'améliore
    val_penalty_factor     = 0.75,   -- -25 % LR si elle se dégrade
    val_lr_scale_min       = 0.05,   -- ne jamais descendre en dessous de 5 % du LR de base
    val_lr_scale_max       = 2.00,
    val_improve_thresh     = 0.005,  -- récompense uniquement si amélioration > 0.5 %
    val_feedback_min_steps = 100,    -- laisser le modèle chauffer 100 steps avant d'activer
}
```

> **Conseil :** commencez avec les valeurs par défaut (`val_reward_factor = 1.05`, `val_penalty_factor = 0.70`). Elles sont conservatives. Si le training oscille, augmentez `val_feedback_min_steps` ou réduisez `val_reward_factor`.

> **Avertissement :** un `val_penalty_factor` trop faible (ex: `0.3`) peut faire chuter le LR effectif très rapidement sur quelques epochs de validation consécutives mauvaises, ce qui peut bloquer l'entraînement. Préférez des valeurs entre `0.60` et `0.85`.

---

## Références

- API complète : [docs/03-API-Reference/10-Model.md](../03-API-Reference/10-Model.md)
- Format des datasets : [docs/02-User-Guide/03-Data.md](03-Data.md)
- Checkpoints : [docs/02-User-Guide/08-Checkpoints.md](08-Checkpoints.md)
- Scripts d'exemple : `scripts/training/`, `scripts/examples/`
- VAEText, fenêtres et cache de tokens : [guide VAEText](11-VAEText.md)
- VAEConv, latent et prior appris : [docs/02-User-Guide/14-VAEConv.md](14-VAEConv.md)

## Étapes suivantes

- [Page précédente : Données / datasets](03-Data.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Inférence](05-Inference.md)

## Sélection commune des datasets

Tous les scripts de `scripts/training/` acceptent un index natif et un profil :

```bash
OMP_NUM_THREADS=10 ./run_mimir.sh --lua scripts/training/train_vae_conv.lua -- \
  --dataset-index /chemin/dataset/dataset.index.json \
  --dataset-profile annotations
```

`--dataset-index` accepte le fichier ou son dossier. Sans `--dataset-profile`, le profil `default_profile` est choisi. `--dataset-split train` est facultatif ; les partitions `validation` et `test` ne sont jamais sélectionnables comme source d’entraînement par ces options. Les mécanismes de validation propres aux modèles restent inchangés.

Les anciens arguments restent acceptés. Un ancien dossier contenant un index utilise celui-ci ; un dossier sans index conserve son chargement historique. Les index incompatibles, profils inconnus et options sans valeur sont signalés. Les chemins d’index et les anciens arguments de source sont des alternatives ; VAEText conserve sa priorité historique entre alias.

| Script | Ancienne sélection conservée | Formats d’index |
|---|---|---|
| `train_vae_conv.lua` | `--dataset-root` | `annotated_images_v1` |
| `pretrain_vgg16_feat.lua` | `--dataset-root` | `annotated_images_v1` |
| `train_vgg16_tags_multilabel.lua` (VGG16/VGG19) | `--dataset-root` | `annotated_images_v1` |
| `train_face_recognition_mimir.lua` | `--dataset-root` | `annotated_images_v1`, avec identités exploitables |
| `train_medical_detector.lua` | `--dataset-root` | `annotated_images_v1`, avec annotations de détection |
| `train_lumen_diffusion.lua` | `--dataset` ; `--dataset-root` est aussi accepté | `annotated_images_v1`, avec textes/annotations de conditionnement |
| `train_gan_style.lua` | `--source-root` et `--style-root` | Deux sélections indépendantes `annotated_images_v1` |
| `train_vae_texte.lua` | `--corpus`, `--context-dir`, `--dataset-root` | `plain_utf8`, `causal_dialogue_v1` |
| `train_causal_lm.lua` | `--corpus`, `--text-path` ; `--dataset-root` et `--context-dir` sont aussi acceptés | `plain_utf8`, `causal_dialogue_v1` |
| `train_t5.lua` | `--corpus`, `--text-path` ; `--dataset-root` et `--context-dir` sont aussi acceptés | `plain_utf8` |
| `prepare_tokenizer_dataset.lua` | `--dataset-root`, avec ses alias historiques | `plain_utf8`, `annotated_images_v1` |

Pour le GAN, `--dataset-index` et `--dataset-profile` désignent le domaine source. Les options explicites sont `--source-index`, `--source-profile`, `--style-index` et `--style-profile`. `--style-split train` sélectionne sa partition de style. L’inférence historique `--input` / `--input-root` reste disponible.

Pour les scripts utilisant une configuration JSON, la sélection peut être placée dans `dataset.index`, `dataset.profile` et `dataset.split`. Les anciens champs `dataset.root` et `dataset.text_path` restent disponibles. Les options CLI surchargent la configuration ; les overrides structurés `--dataset.index=...` / `--dataset.profile=...` conservent leur priorité.

Le lanceur `pretrain_vgg16_feat.sh` accepte les options CLI communes et les variables `DATASET_INDEX`, `DATASET_PROFILE`, `DATASET_SPLIT`. En leur absence, il conserve `DATASET_ROOT`. Une source CLI remplace celle de l’environnement.

Le préparateur de tokenizer évite l’ancien cache de scan de dossier quand un index est sélectionné. Un profil `plain_utf8` utilise par défaut une seule modalité ; les anciens datasets image+texte conservent leur défaut de deux modalités. La préparation spécialisée du causal continue d’utiliser son propre parcours des profils et son cache natif : sa politique de vocabulaire et ses règles de changement de profil ne sont pas modifiées. La reprise stricte VAEText et les checkpoints historiques restent pris en charge.

T5 conserve son objectif et son chemin historique pour un fichier texte unique. Avec un index, il compose uniquement les textes du `train` sélectionné, après validation native des références. Les profils de médias génériques `annotated_media_v1` ne deviennent pas automatiquement des données d’entraînement : choisir un profil compatible avec le modèle.

Validation : `python3 scripts/tests/test_training_dataset_selection.py` couvre chaque point d’entrée, les anciens dossiers, les domaines GAN, le lanceur shell et des entraînements natifs miniatures. Les tests de reprise VAEText/causal/GAN et T5→Lumen complètent cette couverture.
