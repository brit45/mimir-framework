# VAEConv : objectif inférieur à une seconde — 21 novembre 2026

Le calcul natif complet passe sous une seconde sur les dix étapes mesurées : **713 ms en médiane, 826 ms au maximum**, avec `OMP_NUM_THREADS=10`, CPU et autocalibration désactivée. La capture exhaustive des aperçus Viz et la configuration avec autocalibration dépassent encore cette cible. Ces résultats ne constituent pas une mesure du lanceur interactif complet.

## Configuration et périmètre

Le benchmark reprend `model_config` de `checkpoint/vae_conv-test/starttrain.debug.json` : VAEConv en mode 3D de profondeur 1, RGB 512 × 512, base_channels=4, latent 32 × 32 × 64, chemins de contexte et détail actifs, Lion, FP32, latent stochastique, pertes SSIM et spectrale conservées. Le graphe comporte 68 couches, dont 27 Conv3d, et 217 128 paramètres.

Chaque processus initialise un modèle neuf avec Xavier/seed 42 et entraîne sur un signal RGB déterministe. Les mesures comprennent forward, pertes, backward et optimiseur. Le mode `--viz-taps` inclut la fabrication et la récupération de 69 aperçus par étape. Il exclut le chargement du dataset, le rendu de la fenêtre, les échanges avec AsyncMonitor et les sauvegardes. Aucun checkpoint utilisateur n’est modifié.

Le lanceur est utilisé dans toutes les mesures. Les runtimes GPU sont désactivés pour isoler le CPU. ROCm n’a pas été exécuté. Le résultat CPU ne prouve aucune latence GPU.

## Résultats

| Cas | Étapes | Médiane | Maximum |
| --- | ---: | ---: | ---: |
| CPU, autocalibration désactivée, sans capture Viz | 10 | 712,6 ms | 826,3 ms |
| Même calcul avec capture exhaustive Viz | 10 | 1364,9 ms | 1739,4 ms |
| CPU, autocalibration activée, sans capture Viz | 3 | 1241,9 ms | 1637,8 ms |
| Capture Viz avant parallélisation des conversions | 10 | 1585,7 ms | 1984,9 ms |

La première série de référence a été perturbée par un entraînement utilisateur concurrent ; une seconde série de référence a chevauché une compilation. Elles servent à la comparaison binaire, pas à annoncer un facteur d’accélération isolé. Le processus utilisateur a ensuite disparu sans intervention de cet audit.

Une tentative avec dix workers pour les conversions Viz a donné 1402,3 ms en médiane : la variante conservée utilise au plus quatre workers. Aucun paramètre d’architecture, de résolution, de perte ou de précision n’a été réduit pour atteindre la cible CPU.

## Modifications

- DCT/IDCT : blocs de huit coefficients indépendants, table des cosinus transposée et chemin AVX2 en double précision ; l’ordre de chaque réduction et les arrondis FP32 intermédiaires restent identiques. Aucune FFT ou contraction FMA ne remplace ces sommes.
- ConvND : table bornée de métadonnées de géométrie par appel, partagée entre canaux ; suppression de divisions entières répétées. La table respecte le budget du cache CPU et la mémoire disponible du garde mémoire.
- Backward ConvND : blocs de gradients de poids indépendants partageant un parcours, avec conservation de l’ordre batch/ligne/colonne des FMA de chaque poids. Les positions de padding invalides restent ignorées.
- SIMD : ajout d’un produit scalaire ordonné avec accumulation initiale, strides et FMA matérielle lorsque disponible ; référence scalaire conservée.
- Parallélisme ConvND de secours borné dans la portée VAE existante, sans modifier la politique des modèles causaux.
- Pertes : si une seule route est éligible, exécution transactionnelle directe au lieu de calculer puis recommencer uniquement pour chronométrer cette route.
- Viz : conversions de pixels indépendants parallèles pour les grandes images ; les réductions de normalisation restent ordonnées et toutes les vignettes sont conservées.
- Diagnostic facultatif `profile_step_timing` dans VAETraining : forward, pertes, backward, optimiseur et total natif. Désactivé par défaut.

Les sources du modèle causal, de son script et de ses noyaux d’attention sont inchangées par cette campagne, vérifiées par SHA-256.

## Vérification numérique

Les dumps binaires contiennent les pertes de chaque étape, puis tous les poids et gradients de poids finaux. La comparaison octet par octet passe entre référence et optimisation sur trois étapes, également avec autocalibration. Sur dix étapes, les dumps avec et sans capture Viz sont identiques. La perte spectrale RGB 512 × 512 et tous ses gradients sont identiques sur trois appels ; la version optimisée mesure ici 165 à 205 ms.

Le test `RuntimeTest.SpectralOrder` compare une implémentation scalaire indépendante des transformées aux chemins scalaire et AVX2, sur sept géométries, dont des dimensions impaires et un cas parallèle. Les tests SIMD vérifient les accumulations initiales, strides et queues. Les contrôles ciblés passent : ExecutionPolicy, SimdDispatch, ConvND, ReconstructionLoss, SpectralOrder, VAEConvContract, CausalSequence et CausalAttentionGradients.

Ces preuves concernent les entrées et chemins exercés ; elles ne certifient pas toutes les machines ou tous les modèles. Le test de capture ne mesure pas le rendu desktop ni la présence de bbox dans un dataset réel.

## Reproduire

```sh
cmake --build build --target RuntimeBench.VAEStepLatency -j4
MIMIR_EXECUTABLE="$PWD/build/Tests/RuntimeBench.VAEStepLatency" \
OMP_NUM_THREADS=10 MIMIR_DISABLE_ROCM=1 MIMIR_DISABLE_CUDA=1 \
MIMIR_DISABLE_OPENCL=1 MIMIR_DISABLE_VULKAN=1 MIMIR_RUNTIME_AUTOTUNE=0 \
./run_mimir.sh model checkpoint/vae_conv-test/starttrain.debug.json /tmp/vae-step.bin 10
```

Ajouter `--viz-taps` après `10` pour capturer les aperçus. Le fichier de sortie est uniquement un dump de comparaison, pas un checkpoint. Le benchmark lit aussi un objet de configuration modèle directement. La variable correcte est `OMP_NUM_THREADS`, pas `OMP`.

Le lanceur conserve son autocalibration par défaut. Il faut distinguer cette campagne contrôlée du lancement habituel avant de conclure que chaque étape interactive tient sous une seconde.

Les [mesures JSON](Runtime-VAE-Subsecond-20261121.json) conservent les métriques de chaque étape, la configuration et les empreintes des comparaisons binaires.
