# Cycle de vie exécutable

Le moteur natif `LifeCourse`, relié à `World`, exécute un cycle réduit de gestation et de vie postnatale pour les profils synthétiques générique, souris, chat et dauphin. Les autres profils conservent leur cycle propre : pas de placenta imposé à une méduse, à un poisson ou à une bactérie.

Les règles bibliographiques restent des références. [Le manifeste des liaisons](../knowledge/engine_bindings.json) identifie les mécanismes natifs et leurs hypothèses. Aucune valeur numérique de ce moteur n’est présentée comme un paramètre biologique mesuré. Les unités sont des secondes de simulation et des stocks normalisés.

## Lancer et observer

```sh
./examples/evolution/run.sh --panel lifecycle
./examples/evolution/run.sh --life-config examples/evolution/lifecycle/default.json --panel lifecycle
./examples/evolution/run.sh --life-config examples/evolution/lifecycle/accelerated_aging.json --panel lifecycle
```

Le bouton **Cycle simulé** ouvre les indicateurs : implantation, placenta, approvisionnement, parturition, adaptation néonatale, âge postnatal, fertilité, réserve et charge de vieillissement. Les vues 3D macroscopiques illustrent l’interface maternelle et le cordon pendant la gestation ; ils ne sont pas une reconstruction anatomique résolue. Le milieu protecteur s’efface lors de l’adaptation néonatale.

Pour une expérience sans fenêtre :

```sh
./examples/evolution/run.sh --life-config examples/evolution/lifecycle/default.json --simulate 300 --life-report /tmp/cycle-normal.json
./examples/evolution/run.sh --life-config examples/evolution/lifecycle/nonreceptive.json --simulate 300 --life-report /tmp/cycle-nidation-bloquee.json
./examples/evolution/run.sh --life-config examples/evolution/lifecycle/accelerated_aging.json --simulate 300 --life-report /tmp/cycle-vieillissement.json
```

`--simulate` nécessite `--life-report`. Le pas est de 0,05 seconde simulée ; la durée demandée est arrondie au pas le plus proche. Le rapport conserve paramètres, événements horodatés, âge postnatal, réserve, apports, état vital et durée effectivement exécutée. Une défaillance vitale termine le run avant la durée demandée. Ce rapport est une observation, pas un checkpoint de reprise complet.

## Mécanismes et effets

| Mécanisme | Condition du modèle | Effet exécuté |
|---|---|---|
| Segmentation | Potentiel codant, énergie, cytosquelette, place et activation | Divisions du moteur existant ; le mode strict exige un zygote fécondé |
| Nidation | Représentation préimplantatoire, réceptivité et perfusion | Progression d’implantation ; divisions bloquées à 32 cellules si implantation impossible |
| Placenta | Implantation acquise et perfusion efficace | Progression du support et modulation des nutriments et de l’oxygène cellulaires |
| Stade fœtal | Remplissage du plan tissulaire, placenta et état fonctionnel | Entrée dans une période de maturation simplifiée |
| Naissance | Maturation du modèle, support et contractilité | Progression de parturition puis séparation de l’approvisionnement maternel |
| Adaptation néonatale | Capacité respiratoire issue des tissus | Progression de l’adaptation ; déficit d’oxygène si elle échoue |
| Croissance | Naissance et tissu fonctionnel | Croissance, ajout de sites et renouvellement du moteur existant |
| Fertilité | Maturité postnatale, populations gamétiques, réserve et santé | Production autorisée de gamètes, fécondation contrôlée dans l’interface |
| Vieillissement | Âge d’activation et vitesse configurés | Charge croissante, baisse de réserve, réparation et prolifération réduites, fertilité limitée |
| Mort du sujet | Absence de cellules ou insuffisance physiologique persistante | Arrêt terminal ; rétablir les ressources ne ressuscite pas le sujet |

Les valeurs 32 cellules, les temps de maturation et le déclin exponentiel de réserve sont des conventions du modèle. Il ne s’agit pas d’une blastulation, d’une placentation ou d’un vieillissement humain quantitativement validés.

Avant implantation, une réserve transitoire soutient les cellules ; si la nidation reste impossible, cette réserve diminue. Après implantation, les apports dépendent de la perfusion et de l’efficacité placentaire. Après naissance, la nutrition est fournie par le système ; la dépendance au sujet maternel cesse. La respiration autonome reste un facteur de survie.

La mort n’est pas déclenchée par un âge maximal. Le vieillissement altère les capacités, puis les mécanismes de survie évaluent leurs conséquences. Une valeur `aging_rate: 0` désactive le déclin lié à l’âge sans supprimer les autres causes de mort. Pause et arrêt utilisateur ne sont pas des morts ; le bouton Arrêter suspend la génération de tous les sujets de la session.

## Paramètres

Le JSON accepte les clés de [default.json](default.json), refuse les clés inconnues et valide les bornes. Réceptivité, perfusion, efficacité placentaire et contractilité sont comprises entre 0 et 1 ; les vitesses sont finies et comprises entre 0 et 10. Les temps sont positifs ou nuls.

- `require_fertilization` : interdit l’activation autonome d’un ovule non fécondé. Le démarrage historique reste une activation hypothétique explicite pour les démonstrations. `World::startZygote` démarre un véritable zygote du modèle avec ses deux contributions chromosomiques.
- `receptivity`, `maternal_perfusion`, `placental_efficiency`, `uterine_contractility` : conditions de gestation.
- `implantation_rate`, `placental_rate`, `fetal_maturation`, `birth_rate`, `neonatal_rate` : vitesses et délai réduits.
- `maturity_age` : condition d’âge postnatal pour la disponibilité reproductive, également conditionnée aux gamètes et à la santé.
- `aging_onset`, `aging_rate` : activation et vitesse du déclin de réserve. Le fichier accéléré sert à tester le vieillissement en quelques minutes de modèle ; il ne représente pas une durée de vie naturelle.

## Parents et descendance

L’interface accepte les deux sujets reproducteurs avec les options existantes `--mate` et `--mate-config`. Après fécondation, **Voir zygote** crée un nouveau `World` ; le parent précédent est conservé et continue d’évoluer, tout comme l’autre parent. Dans **Cycle simulé**, **Autre sujet** permet de revenir au sujet conservé le plus récent puis de revenir au descendant. Le sujet maternel est identifié à partir du gamète ovocytaire ; son état vital et sa perfusion modulent le support prénatal du descendant. Une mère morte ne fournit plus ce support ; l’indépendance est acquise à la naissance.

**Générer** réinitialise le sujet courant et efface la filiation et les sujets conservés de l’expérience précédente. Le second parent fourni par `--mate` reste celui du scénario.

Avec `--reasoner-out dossier`, la fin de session exporte aussi `subjects.json` : identités de sujets, relations parent–descendance et observations des cycles. Les parents ne sont pas remplacés par une simple copie de leur génome. Il n’y a pas de reproduction automatique illimitée, de dynamique de population générale ni de comptabilité exhaustive des ressources maternelles et fœtales.

## Vérification

```sh
./build-evolution/bin/mimir_evolution --self-test
python3 examples/evolution/tests/test_executable_lifecycle.py
python3 examples/evolution/tests/lifecycle_session_ui.py
```

Les contrôles natifs couvrent implantation, naissance, déficit néonatal, perte de support maternel, vieillissement et arrêt vital irréversible. Les tests d’intégration vérifient les rapports de croissance normale, échec de nidation, échec placentaire, vieillissement accéléré et activation stricte. Le test X11 agit uniquement sur sa propre fenêtre, vérifie la conservation des parents, le changement de sujet et l’export de filiation. Ces résultats sont des preuves logicielles, pas une validation biologique ou clinique.
