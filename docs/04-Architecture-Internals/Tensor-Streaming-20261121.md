# Poids de modèle paginés sur disque — 21 novembre 2026

## Périmètre

Ce mécanisme Linux ajoute un stockage paginé aux poids alloués via `DynamicTensorAllocator`, donc aux blocs utilisés par `Model::allocateParams`. Il évite une allocation heap intégrale pour un nouveau bloc dépassant le budget disponible du garde mémoire ou un seuil explicite. Les APIs de pointeurs des noyaux existants restent compatibles. Une plage d’adresses virtuelles de la taille du bloc reste nécessaire : ce mécanisme ne contourne pas une limite d’espace d’adressage.

Ce n’est pas un découpage général de toutes les allocations d’un modèle. Les activations, gradients et moments d’optimiseur en `std::vector` restent sur leur chemin actuel. La limite d’une allocation GPU reste également distincte : le pointeur CPU paginé ne rend pas une allocation VRAM plus petite. Les backends autres que Linux conservent le chemin existant.

## Stockage et cycle de vie

`StreamedTensorStorage` réserve un fichier temporaire sur disque avec `posix_fallocate`, crée un mapping partagé, puis laisse le noyau charger ses pages à la demande. Le fichier est détaché du dossier dès sa création ; son descripteur est fermé après mapping. Le mapping conserve le stockage jusqu’à sa destruction. Un arrêt du processus ne laisse donc pas de fichier temporaire nommé à nettoyer.

L’initialisation aléatoire parcourt des fenêtres de 8 Mio par défaut, avec prélecture de la suivante. La distribution aléatoire n’est pas recréée entre fenêtres : l’ordre des tirages et des arrondis est conservé. Les passes forward/backward et les mises à jour de poids peuvent relâcher les pages après utilisation. L’adresse virtuelle reste stable pendant toute la vie du bloc, y compris pour l’identité utilisée par les moments d’optimiseur.

La sélection automatique a lieu avant la matérialisation d’un nouveau bloc. Elle évite alors l’éviction d’un autre bloc heap encore emprunté. Un bloc paginé n’est pas recompressé en créant une copie intégrale. Le rechargement historique d’un bloc déjà compressé n’est pas remplacé par des données neuves.

Les blocages et gels d’allocation sont respectés. Un échec de réservation disque ou de mapping remonte une erreur sans publier de pointeur partiel. La réservation du fichier réduit le risque habituel de manque d’espace au premier accès ; elle ne protège pas contre toutes les erreurs matérielles ou du système de fichiers.

## Configuration

Le mécanisme est activé par défaut et ne demande aucune modification des scripts d’entraînement.

| Variable | Rôle |
| --- | --- |
| `MIMIR_TENSOR_STREAMING=0` | Désactive la sélection du stockage paginé. |
| `MIMIR_TENSOR_STREAM_THRESHOLD_BYTES` | Seuil explicite par bloc, entier positif. Sans variable : limite/budget disponible de MemoryGuard. |
| `MIMIR_TENSOR_STREAM_WINDOW_BYTES` | Fenêtre d’initialisation/prélecture, 8 Mio par défaut, au moins une page système. |
| `MIMIR_TENSOR_STREAM_DIR` | Dossier de stockage, `.mimir-spill` par défaut. Préférer un disque local rapide disposant d’espace libre. |

`Mimir.Memory.get_stats()` et `Mimir.Allocator.get_stats()` exposent `streamed_tensors` et `streamed_logical_mb`. Les statistiques natives distinguent `streamed_bytes` de `loaded_bytes`/`reserved_bytes` heap.

La taille logique du mapping et les compteurs de réservation ne sont pas des mesures de RSS. Le noyau pilote la résidence des pages et son cache disque ; les conseils de prélecture/libération ne constituent pas une borne stricte de RAM physique. Ce mécanisme ne garantit ni une étape sous la seconde ni l’absence d’attente disque.

## Validation

Les neuf tests ciblés passent sur CPU : stockage paginé, sélection automatique, allocateur scratch, contrat et cycle de vie VAEConv, séquences causales, captures 3D et réseau de poids. Le smoke test Lua confirme les nouveaux champs statistiques. Les deux tests dédiés passent sur CPU. Le test indépendant du stockage passe aussi sous AddressSanitizer, UndefinedBehaviorSanitizer et LeakSanitizer, sans diagnostic.

Sur le VAEConv RGB 512 × 512 de `checkpoint/vae_conv-test/starttrain.debug.json`, un seuil forcé de 1 octet et une fenêtre de 4096 octets sélectionnent **27 blocs de poids paginés**. Après trois étapes dans un processus neuf, les pertes, poids et gradients de poids sont identiques octet par octet à la référence : 1 737 036 octets, SHA-256 `59d200e8ef9d55b35a7318aa086094eadfb8113feee06584a0672022367dc6d1`.

Ce seuil forcé sert à exercer le mécanisme ; il n’est pas une recommandation de performance. Les campagnes ont chevauché une compilation ou d’autres tests : aucun gain de latence n’est déduit de ces temps. Aucun test matériel GPU du stockage paginé n’a été effectué. Le test de cycle de vie VAEConv franchit aussi 1002 étapes CPU avec pagination forcée et transitions entraînement/inférence. Les tests de couches causales passent également avec pagination forcée (2/2 tests de modèles).

`RuntimeTest.StreamedStorage` vérifie les petites tailles, les queues de fenêtre, la conservation binaire après relâchement, les exceptions des visiteurs et le nettoyage. `RuntimeTest.TensorStreaming` vérifie la sélection automatique pour un bloc plus grand que la limite, la pression agrégée de deux blocs, la stabilité des pointeurs empruntés, les statistiques, les blocages du garde mémoire et les échecs du stockage.

Le benchmark natif `RuntimeBench.VAEStepLatency` expose le nombre de blocs de poids paginés. La comparaison avant/après utilise des processus neufs et les mêmes configuration et seed, sans modifier les poids, pertes ou précisions du modèle.

Logs locaux finaux : `/tmp/mimir-streaming-ctest-final.log`, `/tmp/mimir-streaming-models-final.log`, `/tmp/mimir-streamed-storage-asan.log`, `/tmp/mimir-streaming-lua.log`. Les [données du benchmark](Tensor-Streaming-20261121.json) conservent les métriques et conditions de comparaison.
