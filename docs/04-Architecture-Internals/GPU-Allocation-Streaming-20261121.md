# Limite par allocation : découpage OpenCL/Vulkan

Le stockage paginé des poids CPU ne contourne pas une limite de buffer GPU. Le chemin portable dispose désormais d’un plafond par device et découpe les commandes compatibles avant l’allocation de leur arène.

## Bornes utilisées

- OpenCL : `CL_DEVICE_MAX_MEM_ALLOC_SIZE`.
- Vulkan : `maxStorageBufferRange`, avec contrôle de la taille alignée demandée à l’allocateur.
- `MIMIR_GPU_MAX_ALLOCATION_BYTES` : plafond logiciel facultatif, toujours borné par la limite du device. Aucune limite n’est augmentée pour masquer un refus.

## Commandes couvertes

Les commandes unaires/binaires, leurs backward, les copies, les gradients nuls et les chaînes d’activations fusionnées sont exécutées en fenêtres dont entrées, sorties et métadonnées tiennent dans une allocation. Les sorties intermédiaires conservées et les snapshots du backward sont reconditionnés avec les strides locaux de chaque fenêtre.

Chaque élément conserve le même noyau et son ordre de calcul. Les commandes d’un lot sont exécutées dans leur ordre initial. Les transferts restent terminés avant réutilisation des buffers et publication des résultats par les runtimes. Les chevauchements partiels de plages et les opérations non prises en charge sont refusés par ce chemin.

Les réductions, convolutions, produits matriciels et opérations aléatoires indexées restent sur leurs routes existantes. Les budgets de staging côté CPU et les autres limites de travail ne sont pas relevés. Le découpage ne garantit ni une étape sous la seconde ni la tenue d’un budget global de VRAM.

## Validation effectuée

Sur **AMD Radeon Graphics / Renoir**, GPU confirmé dans les logs (`gpu=1` OpenCL, RADV Renoir Vulkan), séparément pour **Vulkan** et **OpenCL** :

- Plafond forcé à **512 octets par allocation**.
- Comparaison octet par octet avec les mêmes opérations sans ce plafond logiciel : fusion forward avec sorties finales ou retenues, fusion backward, unaire, binaire, leurs gradients, copie et gradient nul. Les arènes entières, pas seulement leurs sorties, sont comparées.
- Lots multi-commandes, croissance/rétrécissement des buffers, paramètres supplémentaires ignorés par le noyau existant, refus des plages invalides et reprise après erreur : succès sur les deux backends.
- `RuntimeTest.GpuFusionPacking` : succès, avec device simulé borné à 128 octets vérifiant le nombre de fenêtres et les plages invalides.
- Test indépendant du calcul des fenêtres sous ASan/UBSan : succès. Il ne vérifie pas les accès mémoire exécutés sur GPU.
- Routeur Mímir avec plafond forcé à 4096 octets et `MIMIR_RUNTIME_AUTOTUNE=1` : 121 paires d’activations passent pour chaque backend. Dans ces essais, l’autocalibration sélectionne CPU pour la route finale ; les candidats GPU sont bien exécutés et contrôlés. La comparaison GPU/CPU de ce test utilise sa tolérance existante, distincte de l’identité binaire intra-backend des essais à 512 octets.
- Un premier lancement de ce test avec autocalibration désactivée échouait sur sa précondition de route mesurée ; le lancement avec le réglage requis passe.
- Build natif et `git diff --check` : succès.

Commandes des tests matériels :

```sh
RUSTICL_ENABLE=radeonsi VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
MIMIR_DISABLE_ROCM=1 OMP_NUM_THREADS=1 \
./build/Tests/RuntimeTest.PortableDeviceReuse VULKAN --streaming

RUSTICL_ENABLE=radeonsi MIMIR_DISABLE_ROCM=1 OMP_NUM_THREADS=1 \
./build/Tests/RuntimeTest.PortableDeviceReuse OPENCL --streaming
```

Les modes `--streaming` comparent un plafond logiciel élevé puis 512 octets. Les limites physiques restent toujours respectées. Ces tests exercent réellement le GPU et ne passent pas par un fallback CPU.

Logs locaux : `/tmp/mimir-vulkan-streaming.log`, `/tmp/mimir-opencl-streaming.log`, `/tmp/mimir-vulkan-stream-reuse.log`, `/tmp/mimir-opencl-stream-reuse.log`.

Aucun crash ni message d’erreur initial précis n’a été fourni ou reproduit dans cette campagne. Il s’agit d’une preuve du mécanisme sur les opérations testées, pas d’une preuve que toutes les allocations d’un modèle sont désormais découpables. CUDA, ROCm et TPU ne bénéficient pas de ce nouveau chemin et n’ont pas été validés ici ; ROCm n’a pas été exécuté.
