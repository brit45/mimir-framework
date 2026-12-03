# Validation des architectures anatomiques

Contrôle local du 27 novembre 2026, runtime natif Mímir CPU,
`OMP_NUM_THREADS=2`. Entrée : `sequences/human_program_demo.fasta` et
`genetics/human_reference_testicular.json`. Simulation de 220 secondes,
mode `adaptive`, comparaison `--anatomy-architectures all` / `off`.

| Mesure finale | all | off |
| --- | ---: | ---: |
| Cellules vivantes | 246 | 246 |
| Divisions / décès | 247 / 2 | 247 / 2 |
| Vitalité du simulateur | 1 | 1 |
| Coût géométrique | 0,168650 | 0,170446 |
| Fraction nerveuse non couverte | 0,446304 | 0,462263 |
| Coût matériel nerveux | 0,038952 | 0,037721 |
| Cibles cellulaires corrigées | 640173 | 0 |

Le GRU a évalué 86 observations futures ; sa MAE mobile est 0,00020904,
contre 0,00022631 pour la persistance. Son influence finale reste faible
(0,3454 %). Les trois probabilités de la porte valent environ
33,997 %, 31,953 % et 34,051 %. La meilleure couverture nerveuse s'accompagne
d'un coût matériel nerveux supérieur. Il s'agit d'une trajectoire déterministe
par configuration, sans validation statistique ni clinique. La mesure compare
l'ensemble de l'extension, y compris son objectif de couverture nerveuse ; elle
n'isole pas la contribution individuelle de chaque architecture.

Contrôles exécutés :

- Test C++ natif : gradients jusque dans les deux passes GraphSAGE, effet des
  voisins, équivariance par permutation, bornes de déformation, GRU entraîné
  seulement après observation future, porte apprise, aller-retour des neuf
  checkpoints.
- 6 tests d'intégration des architectures : poids effectivement modifiés dans
  une simulation humaine, corrections effectivement appliquées, plans faisables,
  ablation complète, chargement figé, refus d'un contrat altéré et compatibilité
  avec un ancien checkpoint sans extension.
- 8 tests d'anatomie humaine, 7 tests de politique et 5 tests du cycle de vie.
- `--self-test` complet : `EVOLUTION_OK`, `LIFECYCLE_OK`, sortie 0.
- Fenêtre X11 et capture du panneau Architectures IA avec les maillages humains.

Commandes des tests : voir [README](README.md#architectures-ia-pour-la-morphogenèse)
et les scripts sous `tests/`. Les temps d'exécution simultanés n'ont pas été
utilisés pour conclure à un gain de performance.
