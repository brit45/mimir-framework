# Décisions cellulaires avec Mímir

Le contrôleur compare des sites libres et des orientations de division, puis apprend à partir du devenir des cellules du simulateur. Il utilise deux `BasicMLPModel` natifs : aucun service distant, aucun PyTorch. Les poids, métriques et choix peuvent être exportés et réutilisés dans une autre expérience.

Il s’agit d’apprentissage supervisé sur une simulation simplifiée, avec un objectif conventionnel. Ce contrôleur n’apporte pas une annotation biologique des génomes et ne transforme pas le programme en prédicteur validé d’organismes réels.

## Exécuter et réutiliser

```sh
# Apprentissage en ligne et inspection graphique
./examples/evolution/run.sh --panel decisions --decision-mode adaptive --reasoner-out /tmp/politique-mimir

# Apprendre sur un run sans fenêtre et enregistrer les deux réseaux
./examples/evolution/run.sh --simulate 300 --life-report /tmp/experience.json --reasoner-out /tmp/politique-mimir

# Réutiliser les poids en gardant l'apprentissage désactivé
./examples/evolution/run.sh --reasoner-in /tmp/politique-mimir --decision-mode frozen --panel decisions

# Repartir de ces poids et continuer l'apprentissage sur une nouvelle trajectoire
./examples/evolution/run.sh --reasoner-in /tmp/politique-mimir --decision-mode adaptive --panel decisions

# Référence pour comparer le choix sans classement neuronal
./examples/evolution/run.sh --decision-mode rules --panel decisions
```

Les modes :

| Mode | Classement neuronal | Mises à jour des poids | Observation des résultats |
|---|---|---|---|
| `adaptive` | Correction bornée, si un gain récent est observé | Oui | Oui |
| `frozen` | Même contrôle de prudence et d'influence | Non | Oui |
| `rules` | Règles et prior conventionnel | Non | Oui |

`frozen` signifie poids gelés : les observations, les indicateurs et le poids d’influence continuent d’évoluer. `rules` désactive les inférences des deux réseaux de décision lors du classement ; les autres réseaux Mímir du simulateur restent actifs.

## Entrées et architecture

Le réseau de transition reçoit **27 valeurs** : traits issus du génome, énergie/oxygène/dommages/contrainte du parent, occupation, distance au site cible, voisinage, besoin de l’organe, rôle vital, alignement, proximité d’une autre vacance, actine et microtubules. S’y ajoutent les moyennes locales d’énergie, oxygène et dommages, la correspondance tissulaire locale, l’approvisionnement du cycle de vie, la réserve fonctionnelle, l’état prénatal et le remplissage du tissu cible. La dernière valeur représente l’horizon, 0,125 pour 0,5 seconde simulée ou 1 pour 4 secondes.

`input_features` dans le rapport définit l’ordre exact et les noms de toutes les valeurs. Les moyennes locales utilisent un voisinage de 40 unités spatiales du modèle ; elles ne représentent pas une concentration biologique mesurée. Les apports et réserves viennent réellement de `LifeCourse`, donc une insuffisance placentaire ou le vieillissement peut modifier le choix.

- Transition : **27 → 24 → 6**, activation GELU cachée. Trois corrections pour l’horizon court et trois pour l’horizon long : coût, énergie, contrainte.
- Critique : **31 → 12 → 1**, avec les 27 entrées, les trois prédictions et l’erreur passée. Sa cible est la perte binaire d’une branche de descendance, distincte de l’erreur du prévisionniste.

Les sorties de transition sont des **résidus** ajoutés au prior conventionnel. La tête de sortie démarre à zéro : la prédiction initiale égale le prior, sans préentraînement sur des pseudo-observations. L’apprentissage modifie les corrections à partir des résultats effectivement constatés dans la trajectoire simulée. Les têtes courte et longue ont des paramètres de sortie distincts ; le socle caché reste partagé.

## Choisir et apprendre

1. Les gardes physiologiques et de lignage éliminent les divisions interdites. Les gardes du cycle de vie restent également appliquées par `World`.
2. Le contrôleur examine au maximum huit sites voisins et trois orientations par site. Il calcule le meilleur coût préalable sur cet ensemble, avant le classement neuronal. Ce choix ne dépend plus arbitrairement du premier candidat examiné.
3. Une proposition ne peut pas dépasser le meilleur coût préalable de plus de 0,04. Un petit bonus explicite favorise un organe vital incomplet parmi les candidats admissibles.
4. Le NN peut corriger le classement lorsque ses erreurs récentes sont inférieures à celles du prior sur les observations disponibles. Son poids tient compte du nombre de bilans et de la nouveauté du contexte ; il est plafonné à **0,30**. En l’absence de preuve, le choix revient aux règles.
5. Après la division, les deux branches sont suivies, y compris si une fille est remplacée par ses propres descendantes. Les observations arrivent à 0,5 et 4 secondes simulées.
6. L’observation est évaluée **avant** d’entraîner les réseaux sur son résultat. Une mémoire bornée de 256 expériences permet ensuite une relecture cyclique et une relecture prioritaire. Ces relectures ne gonflent pas les compteurs de validation.

L’objectif est `clamp(0.5 × contrainte + 0.35 × (1 − énergie) + 0.5 × perte_de_branche, 0, 1)`. Énergie et contrainte sont normalisées ; la contrainte mêle état mécanique et écart au site cible selon la branche suivie. Cet objectif ne constitue pas une mesure physique universelle de qualité d’un tissu.

Une prédiction non finie provoque un repli sur les règles. Les mises à jour qui produisent une perte, un gradient ou des poids non finis sont rejetées et leurs poids restaurés. La file de retours en attente est bornée à 512 observations et la trace visible à 128 décisions.

## Mesures utiles dans l’interface

Le panneau **Décisions** affiche :

- mode, décisions, observations et mises à jour ;
- erreur moyenne absolue récente du NN et du prior, séparée aux deux horizons ;
- poids d’influence effectif, choix neuronaux et replis ;
- organe cible, coût prévu/observé et motif de chaque choix récent ;
- score de Brier des pertes de branches, mémoire et relectures.

Le champ historique `confidence` du JSON désigne ce **poids d’influence**, pas une probabilité de justesse biologique. Le score de Brier concerne le risque de perte d’une branche suivie dans le modèle ; il ne prédit pas la mortalité réelle d’un sujet.

L’erreur de validation est préquentielle : prédiction figée lors du choix, résultat ultérieur, puis apprentissage. Les observations restent dépendantes de la politique et de la trajectoire. Ces mesures ne démontrent ni généralisation à toutes les situations ni amélioration causale pour les choix non exécutés.

Si une défaillance vitale arrête le sujet avant une échéance, les observations en attente sont closes en **état absorbant du modèle** : coût 1, énergie 0, contrainte 1 et branche non viable. Le temps d’observation reste le temps réel simulé de l’arrêt ; les champs `terminal`/`long_terminal` signalent cette convention. Une pause, une limite d’export ou un arrêt utilisateur ne sont pas traités comme des morts : les échéances non observées restent en attente.

## Fichiers et chargement

`--reasoner-out` écrit :

- `transition/` et `reflection/` : checkpoints Mímir RawFolder natifs ;
- `reasoning.json` : schéma **5**, architecture, ordre des entrées, définition des cibles, identifiants du prior et de l’objectif, empreinte des poids, métriques et épisodes ;
- en session graphique, les observations des sujets et leur filiation restent dans `subjects.json`.

Les épisodes contiennent les entrées du choix, son score, la cible, ses prédictions, les retours observés et leurs dates. Une mesure non encore disponible vaut `null`, pas zéro. Les poids sont ceux de la fin de l’export : les prédictions historiques sont conservées dans les épisodes, sans snapshot des poids à chaque étape.

`--reasoner-in` effectue un **transfert des poids vers un nouveau sujet**, pas une reprise complète du monde. La topologie, les noms et dimensions des couches, les entrées, les cibles et l’empreinte doivent correspondre. Les descendants, observations en attente, relectures, optimiseurs et indicateurs de confiance de l’ancienne trajectoire ne sont pas repris. Le modèle doit refaire ses preuves sur la nouvelle trajectoire.

Les anciens checkpoints à 19 entrées ou à cible absolue ne sont pas compatibles et doivent être réentraînés. Aucun remplacement silencieux de leur sémantique n’est effectué.

## Comparer et vérifier

```sh
python3 examples/evolution/tools/benchmark_decisions.py --output /tmp/comparaison-decisions.json
./build-evolution/bin/mimir_evolution --self-test
python3 examples/evolution/tests/test_decision_policy.py
python3 examples/evolution/tests/decision_ui_smoke.py
```

Le benchmark compare règles, adaptation et poids gelés sur trois scénarios synthétiques : générique, chat et vieillissement accéléré. Il conserve séquence, graine dérivée du génome, absence de mutation et pas de temps, et rapporte aussi les résultats du monde. Il effectue un run par cas : les écarts ne sont pas des estimations statistiques générales. Les coûts sont conditionnés aux décisions de chaque trajectoire ; la fraction de survie des branches aux horizons observés n’est pas celle du sujet sur toute sa vie. Le temps mural inclut le démarrage et l’initialisation ; éviter d’autres tâches lourdes si l’on souhaite l’interpréter.

## Résultat de la comparaison de référence

Exécution native sur les trois scénarios ci-dessus, 300 secondes demandées, pas de 0,05, deux threads CPU, sans mutation et sans checkpoint initial. Un run par mode et scénario :

| Scénario | Coût observé moyen, règles | Coût observé moyen, adaptatif | MAE NN / prior à 0,5 s | MAE NN / prior à 4 s |
|---|---:|---:|---:|---:|
| Générique | 0,0883 | 0,0850 | 0,0461 / 0,0624 | 0,0608 / 0,0700 |
| Chat synthétique | 0,0694 | 0,0699 | 0,0857 / 0,0607 | 0,0442 / 0,0607 |
| Vieillissement accéléré | 0,0925 | 0,0888 | 0,0493 / 0,0656 | 0,0664 / 0,0722 |

Un coût plus bas est préférable selon cet objectif conventionnel. Le résultat n’est pas uniformément meilleur : le chat présente notamment une erreur courte et un coût légèrement supérieurs. Le contrôleur peut donc revenir aux règles, et ces résultats ne justifient pas une affirmation de gain universel. Les prévisions NN/prior sont comparées sur les mêmes observations de la trajectoire adaptative ; les coûts entre politiques portent sur leurs trajectoires respectives.

Les deux scénarios sans vieillissement restent vivants à la fin du run dans les trois modes ; le scénario de vieillissement atteint l’arrêt vital dans les trois modes. Les branches des décisions avaient survécu aux horizons observés : leur fraction de survie de 1 ne signifie donc pas une survie du sujet sur sa vie entière. Un faible Brier avec peu ou pas de pertes ne démontre pas une capacité à détecter les échecs rares.

L’adaptation coûte davantage de CPU sur ces runs. Sans `--checkpoint`, le mode gelé part de corrections nulles et rejoint ici la référence par règles. Pour comparer les poids d’une politique effectivement apprise, utiliser aussi `--checkpoint /tmp/politique-mimir` dans le benchmark.

## Générateur anatomique conditionné par la séquence

`AnatomyReflection` complète le choix de division du raisonneur v5. Un modèle
Mímir `BasicMLPModel` (42 entrées pour dix profils, 32 unités cachées, huit sorties)
propose un programme de volumes musculaires, portée/ramification vasculaire,
arborisation neuronale, épaisseur cutanée, densité pilaire, plis muqueux et
lobulation glandulaire. Ses entrées incluent les descripteurs de séquence, la
composition GC de seize régions, les traits exprimés et l'état des cellules.
L'ADN et son équivalent ARN normalisé ont les mêmes entrées.

Toutes les huit secondes de simulation, le moteur construit des candidats
concrets : une recherche part du programme précédent, l'autre de la proposition
NN. Les deux sont affinées ; le coût est mesuré sur les réseaux construits
(couverture des terminaisons, longueur/volume de câblage, contraintes de matière
et régularisation par la séquence). Le meilleur candidat observé sert de cible
à l'apprentissage natif du proposant. Le coût retenu ne dépasse pas le coût du
programme précédent réévalué dans le même état. Le bilan conserve l'historique,
les paramètres et les nombres de propositions/évaluations/mises à jour.

C'est un apprentissage de recherche géométrique **dans le simulateur**, pas une
supervision par des phénotypes individuels validés. Les surfaces humaines sont
issues de BodyParts3D ; le programme conditionne leur adaptation et les compléments
calculés. L'utilisation d'un atlas documenté et une baisse du coût géométrique ne
prouvent pas une prédiction anatomique correcte à partir d'un génome. Il manque
notamment des paires génome/phénotype, un atlas de développement et une évaluation
sur des individus indépendants pour établir cette dernière propriété.

Les modes `adaptive`, `frozen` et `rules` s'appliquent aussi à ce module. Les poids
sont exportés sous `anatomy/proposer` avec un contrat `anatomy/anatomy.json` distinct ;
la reprise transfère les poids, et non l'ancien sujet ou son historique. Les anciens
checkpoints v5 sans module anatomique restent lisibles et initialisent ce module
à neuf. Un nouveau checkpoint annonçant ce module doit posséder ses fichiers.

## Architectures anatomiques complémentaires

`anatomy_generator.architectures` décrit GraphSAGE (deux passes de messages),
un GRU causal à quatre pas et trois experts anatomiques avec porte Softmax.
Leur implémentation, leurs cibles et les commandes d'ablation sont documentées
[dans le README](README.md#architectures-ia-pour-la-morphogenèse).

La calibration de GraphSAGE compare, organe par organe, la prédiction du prochain
déplacement et des dimensions au maintien de la géométrie précédente. Le GRU
compare sa prévision physiologique au dernier état connu. Les deux comparaisons
précèdent l'apprentissage sur cette observation. La moyenne mobile des erreurs
et l'influence figurent dans le JSON et le panneau Architectures IA ; aucune
calibration d'une trajectoire précédente n'est importée avec les poids.

La sélection anatomique conserve le coût géométrique principal comme borne de
faisabilité. Son critère supplémentaire est déclaré séparément par
`selection_objective` : couverture et coût matériel nerveux, plus risque
physiologique du GRU pondéré par sa calibration. Les coûts des propositions
spécialistes entraînent la porte ; les paramètres du gagnant entraînent leurs
sorties respectives. Une prévision physiologique contrefactuelle n'a pas été
validée par la seule mesure des trajectoires effectivement suivies.

Les checkpoints v5 conservent leur contrat initial ; l'extension anatomique
contient ses propres contrats ordonnés et neuf checkpoints natifs. L'absence de
l'extension dans un ancien checkpoint entraîne une initialisation vierge. Sa
présence impose des métadonnées, poids et topologies valides. `off` suspend les
nouveaux réseaux tout en conservant le proposeur historique ; `rules` supprime
le classement neuronal et l'apprentissage. `frozen` conserve tous les poids.
