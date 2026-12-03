# VAEConv : sûreté mémoire à la transition entraînement / inférence

## État du diagnostic

Le crash signalé après l’étape 1000, lors du passage à `training=0`, n’a pas été reproduit. Les essais courts CPU et Vulkan/OpenCL qui passent ne constituent pas une preuve de correction de ce crash. Aucun lien causal entre les défauts ci-dessous et ce plantage n’est établi.

## Défauts corrigés dans le code

- **Durée de vie d’une entrée empruntée.** `forwardPassView` effaçait TensorStore avant de copier son argument, alors que les API de vues permettent de lui passer un tenseur de ce même stockage. Une copie temporaire est maintenant prise uniquement lorsque l’argument appartient au stockage qui va être effacé. Le chemin des entrées externes reste sans copie supplémentaire.
- **État du backward.** Un forward d’inférence remplaçait TensorStore sans invalider les snapshots d’entraînement antérieurs. L’inférence libère maintenant ces snapshots. Un garde invalide également l’état en cas de retour anticipé ou d’exception ; un forward d’entraînement réussi conserve son contrat habituel.
- **Racine de capture Viz empruntée.** Le pointeur local au thread pouvait survivre à la destruction du modèle si ses captures n’avaient pas été consommées. Le destructeur le détache lorsqu’il pointe vers le modèle détruit. L’échec d’un forward détache également sa racine de capture. Ce changement concerne le thread propriétaire ; il ne rend pas l’exécution concurrente d’un même modèle sûre.
- **Tailles d’allocation.** TensorDescriptor rejette les dimensions négatives et les dépassements du nombre d’éléments ou d’octets. Les tenseurs vides restent acceptés. Le plafond RAM local est calculé et contrôlé sans addition susceptible de déborder.
- **Réservations mémoire.** Les allocations de tenseurs float et raw annulent leur réservation si l’allocation ou la construction du handle échoue. Le handle float restitue sa réservation même si son vecteur mutable a été vidé avant destruction ou réaffectation.

Ces modifications ne changent aucune formule de VAEConv et n’ajoutent pas de synchronisation GPU globale. Aucun défaut asynchrone spécifique à Vulkan/OpenCL n’est affirmé ou corrigé sans preuve.

## Validation

Le nouveau test `ModelTest.VAEConvModeLifetime` couvre une entrée empruntée comparée octet par octet à une entrée possédée, l’invalidation de l’état après inférence ou exception, la destruction de modèles possédant des captures non consommées, et 1002 étapes d’entraînement sur un petit VAEConv 3D CPU. Il effectue une inférence aux étapes 1000 et 1001 puis poursuit l’entraînement. Un cas 32 × 32 vérifie également les convolutions par blocs et l’identité binaire des sorties d’inférence avec/sans recyclage des buffers du planificateur. Ce scénario réduit valide un cycle de vie ; il ne reproduit pas le modèle, le dataset ou le plantage de production.

`RuntimeTest.AllocatorScratch` vérifie les tailles invalides, les plafonds, les tenseurs vides et la restitution des réservations après mutation et déplacement des handles.

La comparaison numérique sur trois étapes CPU du VAEConv 512 × 512 utilise le benchmark natif déjà présent. Les dumps avant/après contiennent les pertes, poids et gradients finaux : 1 737 036 octets identiques, SHA-256 `59d200e8ef9d55b35a7318aa086094eadfb8113feee06584a0672022367dc6d1`. Elle ne constitue pas une garantie pour tous les chemins ou backends.

Résultats :

- Build normal : **7/7 tests passent** — VAEConvContract, VAEConvModes, VAEConvModeLifetime, AllocatorScratch, Fusion, GenericLatentSpace et LiveWeightNetwork.
- Build CPU séparé, visualisation desktop et runtimes GPU désactivés, avec `-fsanitize=address,undefined -fno-omit-frame-pointer` : **2/2 tests passent** — VAEConvModeLifetime et AllocatorScratch. Aucun diagnostic ASan/UBSan/LeakSanitizer sur ces exécutions.
- LeakSanitizer a d’abord échoué avec son message explicite d’incompatibilité avec ptrace dans le bac à sable. Les mêmes tests ont ensuite passé hors du bac à sable avec `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` et `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`.
- `git diff --check` passe.

```sh
OMP_NUM_THREADS=1 MIMIR_DISABLE_ROCM=1 ctest --test-dir build \
  -R '^(ModelTest.(VAEConvModeLifetime|VAEConvContract|VAEConvModes|LiveWeightNetwork)|RuntimeTest.(AllocatorScratch|Fusion)|VizTest.GenericLatentSpace)$' \
  --output-on-failure
```

Les logs de cette campagne locale sont dans `/tmp/mimir-vae-safety-ctest.log` et `/tmp/mimir-vae-safety-asan-host.log`. Le build instrumenté est `/tmp/mimir-vae-safety-asan`.

## Limites

La correction du crash initial reste à confirmer sur le parcours réel prolongé, avec collecte d’un diagnostic si le plantage revient. Les résultats CPU, y compris sous sanitizers, ne prouvent pas la sûreté des kernels GPU ni celle du rendu desktop. Les essais courts Vulkan/OpenCL mentionnés dans le signalement restent seulement des faits de non-reproduction.
