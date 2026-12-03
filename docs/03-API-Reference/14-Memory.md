# Mémoire

Trouver rapidement le contrat API réel et les paramètres utilisables.

**Public concerné :** Développeur et utilisateur intermédiaire/avancé.

> **Prérequis**
>
> Connaître les commandes de base de Mímir.


Source : `src/scriptings/Lua/luaScripting/LuaScriptingRuntimeAndViz.cpp`.

Les mesures ci-dessous concernent les allocations suivies par chaque gestionnaire.
Elles ne remplacent pas la mesure de toute la mémoire résidente du processus ni
la mémoire d'un device GPU.

## `Mimir.Memory`

- `config(table) -> bool` : options lues `max_ram_gb`, `enable_compression`,
  `enable_async_loading`, `enable_prediction`, `enable_statistics`,
  `preload_queue_size`, `worker_threads`.
- `get_stats() -> table` : `current_mb`, `peak_mb`, `usage_percent`, `streamed_tensors`, `streamed_logical_mb`. Ces deux derniers champs décrivent les poids CPU paginés et leur taille logique sur disque ; ils ne mesurent pas la RAM résidente.
- `print_stats() -> true`, `clear() -> true`.
- `get_usage() -> current_mb, peak_mb, usage_percent` : trois retours distincts.
- `set_limit(gb) -> true | (false, err)` : valeur strictement positive en Gio.

`config` et `set_limit` configurent `AdvancedRAMManager`, avec débordement disque
dans `.mimir-spill`. `set_limit` réapplique aussi ses réglages internes de
compression et de workers ; il ne modifie pas seulement un compteur de limite.
Les alias camelCase `getStats`, `printStats`, `getUsage` et `setLimit` existent.

## `Mimir.Guard` (strict)

- `set_limit(value) -> true | (false, err)` : valeur positive interprétée en Gio
  si `value <= 1000`, sinon en octets.
- `get_stats() -> table` : `current_mb`, `peak_mb`, `limit_mb`, `usage_percent`.
- `print_stats() -> true`, `reset() -> true`.

Les variantes `setLimit`, `getStats` et `printStats` sont des alias. Activer la
limite configure également le chemin d'éviction de `DynamicTensorAllocator`.

## `Mimir.MemoryGuard` (alias moderne)

Ce namespace utilise le même `MemoryGuard` que `Mimir.Guard` :

- `setLimit(value)` suit la même convention Gio/octets ;
- `getCurrentUsage()`, `getPeakUsage()`, `getLimit()` retournent des **octets** ;
- `getStats()` retourne les champs en Mio décrits ci-dessus ;
- `printStats()` et `reset()` sont les mêmes opérations que dans `Guard`.

## `Mimir.Allocator`

- `configure({max_ram_gb=10, enable_compression=true}) -> bool`.
- `get_stats() -> table` : `tensor_count`, `loaded_count`, `streamed_tensors`, `streamed_logical_mb`.
- `print_stats() -> true` ; alias `getStats`, `printStats`.

Le binding Lua ne lit pas `swap_strategy` : l'ajouter à la table n'impose aucune
politique d'éviction.

Configurez les limites au début du run, avant les allocations importantes. Les
arguments nommés `gb` et `mb` utilisent ici des multiples de 1024 (Gio et Mio).

## Étapes suivantes

- [Page précédente : API : `Mimir.Dataset`](13-Dataset.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : API : monitoring / visualisation](15-Viz-Htop.md)


## Poids CPU paginés

Sur Linux, les poids dynamiques trop volumineux pour la réservation RAM disponible passent automatiquement sur un stockage temporaire paginé. L’adresse utilisée par les noyaux reste stable. L’initialisation parcourt des fenêtres avec prélecture, et les pages peuvent être relâchées après les passes forward/backward et les mises à jour de poids.

- `MIMIR_TENSOR_STREAMING=0` désactive ce mécanisme ; il est activé par défaut.
- `MIMIR_TENSOR_STREAM_THRESHOLD_BYTES` impose un seuil par bloc ; sans cette variable, le garde mémoire fournit le seuil et le budget disponible.
- `MIMIR_TENSOR_STREAM_WINDOW_BYTES` règle la fenêtre d’initialisation/prélecture : 8 Mio par défaut, arrondie à une page système au minimum.
- `MIMIR_TENSOR_STREAM_DIR` choisit le dossier des fichiers temporaires, `.mimir-spill` par défaut. Un disque local rapide est préférable.

Les fichiers sont réservés sur disque avant leur mapping, détachés du dossier puis libérés avec leur mapping. Un échec de création ou de réservation disque remonte une erreur ; les blocages et gels de MemoryGuard restent respectés. Aucun changement de dtype ou compression avec perte n’intervient.

Le budget d’allocation heap n’est pas une mesure de RSS : le noyau pilote les pages résidentes et son cache disque. Le mécanisme ne garantit pas une latence maximale. Il ne découpe pas les allocations VRAM, les activations `std::vector`, les gradients ou les moments de l’optimiseur. Ces allocations peuvent encore dépasser les ressources disponibles. Les variantes non Linux gardent le chemin existant.


## Plafond par allocation OpenCL/Vulkan

Le chemin portable lit `CL_DEVICE_MAX_MEM_ALLOC_SIZE` sur OpenCL et la limite `maxStorageBufferRange` sur Vulkan. Si l’arène dépasse cette borne, les opérations indépendantes prises en charge sont transférées et exécutées par fenêtres : unaires, binaires, leurs gradients, copie, gradient nul et activations fusionnées avec/sans sorties intermédiaires.

`MIMIR_GPU_MAX_ALLOCATION_BYTES` permet d’abaisser cette borne (entier positif, en octets), par exemple pour vérifier le découpage. Il ne permet pas de relever une limite matérielle. Le réglage doit être fait avant le lancement. La taille des paramètres et, sur Vulkan, la taille mémoire alignée de l’allocation sont également contrôlées.

Les fenêtres conservent le noyau et le calcul de chaque élément. Aucun découpage indépendant n’est appliqué aux réductions, aux opérations aléatoires indexées, aux convolutions ou aux produits matriciels ; leurs routes et budgets existants restent en vigueur. Le staging CPU reste soumis à ses propres limites. Ce mécanisme traite une limite par allocation, pas un budget global de VRAM, et ne constitue pas une garantie de latence.
