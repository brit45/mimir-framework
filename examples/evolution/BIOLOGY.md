# Physiologie, cytosquelette et décisions cellulaires

Ce document distingue **principes scientifiques**, **réductions numériques** et **hypothèses calculées par IA**. Le simulateur ne reproduit pas toute la biologie connue et ne transforme pas ses hypothèses en faits. La forme reste produite depuis la séquence seule selon la grammaire fictive du [README](README.md).

## Couverture et échelles

Le registre comporte 39 types possibles d'organes ou structures : cerveau/ganglions, moelle épinière, réseau nerveux, cœur, poumons, branchies, foie/glande digestive, pancréas, estomac/cavité digestive, intestin, reins/néphridies, vessie, hypophyse, thyroïde, surrénales, gonades, épiderme, muscles, squelette, moelle osseuse, niches souches, matrice conjonctive, rate/immunité, yeux, oreille interne, mésoglée, vaisseaux, glandes salivaires, ovaires, testicules, oviductes, utérus, vagin, épididymes, canaux déférents, prostate, vésicules séminales, structures génitales externes et conduits reproducteurs.

Tous ne sont pas générés pour tous les programmes : la méduse n'acquiert ni cœur ni poumons, et les bactéries/virus ne reçoivent pas d'organes animaux. Le poisson a des branchies et une niche hématopoïétique abstraite plutôt qu'une moelle osseuse de mammifère. Le registre unifie aussi des structures qui ne sont pas des organes au sens anatomique strict.

Un organe possède un ensemble de sites, des cellules formées, une activité et un état de dommage. Les sites sont créés déterministement depuis la forme génétique du jeu. Des patches spécialisés garantissent que les régions indispensables ne disparaissent pas à cause d'un maillage grossier. Ils ne constituent pas une reconstruction embryologique validée. Les coordonnées sont des unités du jeu et les temps ne sont pas des temps de développement réels.

Les modules couvrent certains systèmes majeurs, pas l'ensemble des organes, hormones, enzymes, types cellulaires ou fonctions de toutes les espèces. Pas de reproduction sexuée biologiquement validée, immunologie détaillée, embryologie complète, épigénétique moléculaire détaillée, pharmacologie ni interprétation de variants réels.

## Fluides et fonctions

Neuf compartiments ou sous-compartiments possibles : sang, interstitiel, lymphe, liquide cérébrospinal, sucs digestifs, urine, hémolymphe, plasma (inclus dans le sang) et salive/sécrétion muqueuse. Les compartiments absents d'un programme restent désactivés. Volume, oxygène, glucose, CO₂ et déchets utilisent des **unités normalisées sans correspondance clinique**.

Le système est ouvert : le milieu fournit nourriture, eau et oxygène. Le modèle suit absorption, consommation, stockage de glycogène, oxygénation, rejet de CO₂, filtration et excrétion. Il ne résout pas la conservation moléculaire exhaustive ni les équations de circulation sanguine.

- Cœur et vaisseaux commandent effectivement la perfusion ; les échanges gazeux dépendent des poumons ou branchies.
- Une diffusion embryonnaire transitoire permet le développement avant formation des organes. Les formes sans circulation de vertébré utilisent un approvisionnement diffusif simplifié.
- Foie et reins diminuent les déchets. Le compartiment urinaire reçoit le filtrat, puis se vide lorsque son seuil fictif est atteint.
- Les sucs digestifs dépendent de l'estomac et du pancréas. L'activité digestive intervient dans l'assimilation.
- Une perte de fonction réduit l'approvisionnement cellulaire ; manque d'énergie, stress et dommages peuvent conduire à la mort.

Les capacités de filtration, seuils, vitesses et stocks sont des paramètres numériques inventés. Les scores ne sont ni un diagnostic, ni des concentrations, ni des pressions réelles.

## Hormones

Quatorze signaux sont implémentés : croissance, insuline, glucagon, adrénaline, cortisol, signal thyroïdien, ADH, signal gonadique, morphogène générique, FSH, LH, œstrogènes, progestérone et testostérone. Les formes simples n'utilisent que les signaux génériques appropriés ; elles ne reçoivent pas automatiquement l'axe endocrinien d'un vertébré.

Chaque signal suit une production et une élimination. Le pancréas répond au glucose ; insuline et glucagon influencent utilisation et stockage ; l'ADH module la perte d'eau ; stress, surrénales et cortisol influencent le métabolisme ; le signal de croissance module la prolifération. Les surrénales sont regroupées fonctionnellement : leurs composantes sont représentées grossièrement, sans anatomie ou endocrinologie exhaustive.

La rétroaction négative est un principe établi, mais ces équations réduites ne sont pas un modèle endocrinien calibré : [OpenStax, hormones](https://openstax.org/books/anatomy-and-physiology-2e/pages/17-2-hormones) et [homéostasie](https://openstax.org/books/anatomy-and-physiology-2e/pages/1-5-homeostasis).

## Cellules souches, mitose et échanges

L'ovule débute dans l'état totipotent du jeu, les premières filles deviennent pluripotentes, puis la différenciation assigne un tissu et un organe. Des niches adultes conservent des unités multipotentes. Les lignages ectoderme/mésoderme/endoderme sont des catégories grossières de compatibilité. Ils **ne signifient pas qu'une cellule souche adulte réelle peut réparer n'importe quel organe de son feuillet embryonnaire**. Cette capacité de réparation est une règle de simulation.

La méduse utilise deux catégories embryonnaires et ne reçoit pas artificiellement un mésoderme de vertébré : [OpenStax, cnidaires](https://openstax.org/books/biology-2e/pages/28-2-phylum-cnidaria). La mésoglée représente aussi une matrice : chaque unité visible n'est pas nécessairement une cellule biologique littérale.

Une lésion forte provoque une apoptose schématique. Une niche compatible peut ensuite se diviser pour occuper le site manquant, avec filiation et génome conservés. Les cellules déjà différenciées ne prolifèrent pas sans limite. La croissance et le renouvellement post-embryonnaires restent actifs : des cellules âgées de tissus renouvelables sont remplacées, même lorsque la représentation a atteint son budget. Le bouton **Tester une lésion**, dans le panneau Organes, permet d'observer ce cycle.

La mitose et la cytocinèse restent distinctes : préparation/fuseau/séparation nucléaire puis étranglement et remplacement de la mère par deux filles. L'actine et les microtubules doivent être suffisants pour autoriser la division.

Des stocks de vésicules suivent entrée et sortie de matière, avec coût énergétique. Microtubules et actine modulent les flux. Les compteurs cumulés d'endocytose et d'exocytose proviennent de ces transferts, pas d'un compteur d'animation. Ce modèle n'inclut pas toute la machinerie des endosomes/Golgi : [Alberts et al., trafic vésiculaire](https://www.ncbi.nlm.nih.gov/books/NBK21045/).

## Cytosquelette, fibres et forme

Chaque unité animale possède actine, microtubules, filaments intermédiaires, adhésions et polarité. Les quantités évoluent avec l'énergie et les dommages.

- **Actine** : contraction, trafic court et anneau de cytocinèse.
- **Microtubules** : transport et fuseau mitotique orienté.
- **Filaments intermédiaires** : résistance mécanique.
- **Adhésions et matrice extracellulaire** : transmission des forces entre cellules ; coefficients distincts de collagène et d'élastine dans les ressorts de voisinage.

Ces rôles s'appuient sur les principes du [cytosquelette](https://www.ncbi.nlm.nih.gov/books/NBK26862/) et de la [cytocinèse](https://www.ncbi.nlm.nih.gov/books/NBK26831/). Leur représentation par quelques scalaires, ressorts et lignes 3D est une approximation ; il ne s'agit pas de polymères moléculaires explicitement résolus.

Les tissus ont des contraintes locales, de l'adhésion, une croissance différentielle et une courbure préférée. Des courbes cubiques internes interpolent la déformation ; elles sont un outil numérique, pas l'interprétation de « spyne », qui désigne ici le cytosquelette et les fibres.

La mécanique d'adhésion/prolifération peut participer à l'organisation épithéliale : [Farhadifar et al., 2007](https://pubmed.ncbi.nlm.nih.gov/18082406/). Les paramètres de ce jeu ne reproduisent pas leur modèle quantitatif.

Les mécanismes de repli ne sont pas universels :

- Les contraintes de croissance et de muscle participent aux replis intestinaux dans les expériences décrites par [Shyer et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4045245/).
- [Walton et al., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4760312/) mettent en évidence une différence chez la souris : le modèle garde donc un gabarit de signalisation distinct du flambage musculaire. Il ne simule pas réellement les réseaux BMP/Hh.
- Le programme souris sain conserve un cortex lisse ; il ne généralise pas une gyrification normale à tous les mammifères. [Nonaka-Kinoshita et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/3926188/) distinguent les réponses de progéniteurs chez souris et furet.

## IA pour les paramètres manquants

`HypothesisPolicy` est un MLP Mímir natif **8 → 12 → 1**, préentraîné localement sur un coût mécanique synthétique explicite. Il utilise 256 échantillons d'entraînement, 64 réservés à la validation et 768 mises à jour SGD déterministes.

Il propose amplitude de déformation, rigidité et anisotropie parmi des candidats bornés. Des gardes exactes contrôlent oxygénation, énergie et coût mécanique analytique. La proposition ne peut pas annuler une contrainte scientifique codée, comme le cortex lisse de la souris. Les valeurs restent des **hypothèses numériques**, sans entraînement sur des mesures biologiques. Une baisse d'erreur sur ces données synthétiques ne valide pas la biologie.

Les dix fiches de [biological_knowledge.hpp](biological_knowledge.hpp) indiquent principe, domaine, référence et statut. Le modèle ne complète pas les lacunes scientifiques en inventant silencieusement de nouveaux organes ou de nouvelles lois.

## Raisonnement et réflexion sur l'assemblage

`CellAssemblyReasoner` est un modèle de décision opérationnel, pas un modèle de langage ni une affirmation de conscience. Deux graphes natifs :

1. **Transition : 19 → 24 → 3**, préentraîné sur 512 transitions synthétiques, 64 cas réservés et 1 536 mises à jour SGD. Il prédit coût, énergie et contrainte.
2. **Réflexion : 23 → 12 → 1**, initialement neutre en sortie, entraîné sur les erreurs réellement observées du simulateur. Il estime le risque de prévision dans un contexte donné.

Avant une division, jusqu'à huit sites et trois orientations sont comparés. Le choix utilise état du parent, viabilité, lignage, besoin de l'organe, proximité, voisinage, orientation et distance au prochain site libre. Cette dernière est un indice de continuité à un pas supplémentaire, pas un déroulement complet du développement futur.

Les contraintes de survie et de lignage sont dures. Le score combine un objectif analytique et les prévisions apprises ; l'IA ne peut pas choisir un site occupé ou un lignage incompatible. Elle peut attendre si les préconditions sont insuffisantes. Le choix modifie réellement le site attribué et la direction de séparation des filles. Les bactéries utilisent le même schéma de placement avec leurs contraintes propres, sans anneau animal ou organes. Le cycle viral reste séparé.

Les choix comportent désormais des prévisions distinctes à **0,5 et 4 secondes simulées**. L’horizon normalisé est la dix-neuvième entrée du graphe de transition. Les observations vérifient le maintien des deux branches de descendance, l’énergie moyenne et la contrainte/distance au site visé. Une fille remplacée par ses propres filles ne compte plus comme une mort. Les observations sont traitées selon leur échéance, même si un bilan à quatre secondes reste en attente.

Une mémoire bornée conserve **256 expériences observées**. Chaque bilan entraîne les deux graphes, puis déclenche une relecture cyclique et une relecture privilégiant les erreurs élevées lorsqu’au moins deux expériences sont disponibles. Le critique apprend une combinaison de l’erreur de prévision et de la perte d’une branche ; ce score de risque n’est pas une probabilité biologique calibrée. Une distance aux expériences passées mesure la nouveauté du contexte, et le poids des prévisions apprises diminue lorsque leur erreur moyenne augmente. Les contraintes analytiques et physiologiques restent obligatoires. Le calcul du coût mesuré demeure une règle normalisée du simulateur, pas une mesure biologique. L'onglet **Décisions** affiche comparaison, action et bilan. Ces bilans sont des critères calculés et des observations, pas un texte de pensée inventé.

L'entraînement initial est commun et déterministe, mais les ajustements et épisodes sont propres à chaque organisme. Deux générations identiques ne partagent pas leurs mises à jour en ligne. À mêmes bases et mêmes conditions, les décisions restent reproductibles.

```sh
./examples/evolution/run.sh --file examples/evolution/sequences/chat.fasta \
  --warmup 180 --panel decisions --reasoner-out /tmp/mimir-cell-reasoner
```

À la fermeture, `transition/` et `reflection/` contiennent des checkpoints Mímir RawFolder avec poids et état de l'optimiseur. `reasoning.json` contient métriques, alternatives, prévisions et résultats des derniers épisodes. Le rapport version 2 indique les deux horizons, les relectures, la mémoire et les bilans tardifs. Les graphes ont changé de dimensions : les anciens poids 18/22 entrées ne sont pas compatibles avec les nouveaux graphes 19/23. Le nombre d’épisodes affichés/exportés est limité à 128, indépendamment des observations encore en attente ; celles-ci continuent d’alimenter l’apprentissage même si leur épisode n’est plus affiché. La file en attente est bornée opérationnellement à 512 observations par le refus de nouveaux choix lorsqu’elle est pleine. La mémoire d’expériences n’est pas restaurée depuis les checkpoints ; l'export n'est pas une sauvegarde complète du monde ou une reprise automatique de partie.

## Interface et preuves

Vues 3D : **1** anatomie, **2** squelette, **3** cellules, **4** enveloppe, **5** réseau nerveux, **6** fluides, **7** cytosquelette. Le réseau montre connexions et activité ; les particules des fluides suivent le flux calculé. Les filaments, fuseaux et anneaux sont des visualisations des états du modèle.

Panneaux : **Cellule**, **Organes** (molette et lésion), **Signaux** (hormones/compartiments), **Tissus** (flux, réparation et mécanique), **Décisions** (raisonneur). `--panel cells|organs|signals|tissues|decisions` choisit uniquement la présentation.

Les tests vérifient développement, organes actifs, rétroaction glucose/insuline, rétention d'eau par ADH, arrêt du transport sans cœur, filtration rénale, blocage nerveux, flux vésiculaires, réparation compatible et blocage de division par le cytosquelette. Ils vérifient aussi les bornes de l'IA mécanique, les erreurs sur validation synthétique, les mises à jour réelles des poids, les décisions sous hypoxie et la parité d'un checkpoint natif rechargé. Ce sont des preuves de fonctionnement informatique, pas des validations physiologiques ou médicales.

## Continuité du cycle de vie

La maturation n’est pas un état terminal. Après le plan embryonnaire, un facteur de taille progressif et des sites supplémentaires prolongent la croissance ; des niches compatibles les occupent. La représentation est plafonnée à 480 unités, tandis que les divisions de renouvellement continuent. Une cellule renouvelable âgée est retirée progressivement et peut être remplacée ; les niches souches ne sont pas supprimées par ce mécanisme. Ces rythmes sont des conventions numériques.

L'arrêt automatique correspond à un état `VitalFailure`, et l'arrêt utilisateur à `UserStopped`. Ni l'effectif cible initial ni la maturité ne déclenchent ces états. Le rendu reste actif après l'arrêt pour inspecter le dernier état et permettre une nouvelle génération. Les critères de signes vitaux sont simplifiés : cellules présentes, énergie, oxygénation et activité cardiaque pour les vertébrés établis, avec un délai de confirmation ; ce ne sont pas des critères médicaux.

Le moteur d’épissage annoté et de régulation épigénétique réduite est décrit dans [GENETICS.md](GENETICS.md). Ses mécanismes sont documentés, ses constantes de démonstration restent synthétiques ; il ne valide pas le développement d’un organisme réel.

Les assemblages protéiques, le sang et les organes reproducteurs sont décrits dans [MOLECULES.md](MOLECULES.md). Le modèle de chromosomes et de fécondation du jeu est documenté dans [CHROMOSOMES.md](CHROMOSOMES.md).

### Matériaux organiques et expression de la séquence

L'ADN codant et son équivalent ARN (U remplaçant T) passent par le même
interpréteur. Les traits exprimés modulent désormais l'entretien de l'actine,
des microtubules et des filaments intermédiaires, en plus du cycle de division,
du collagène, de l'élastine et des adhérences. L'axe local des sites du même
organe/tissu oriente les fibres et le fuseau avant la mitose ; l'adhérence et
la motilité exprimées pondèrent cet alignement. Le raisonneur peut ensuite
choisir l'axe final de division sous les contraintes existantes.

L'activité des organes et glandes dépend aussi de l'efficacité exprimée et
du potentiel codant des cellules vivantes. Les sources de protéines du mode
jeu sont pondérées par cette expression : sans potentiel codant, elles sont
nulles. Les flux de protéines annotées conservent leurs rôles explicites.
Cela relie les assemblages musculaires et la composition des fluides aux
cellules exprimant la séquence, plutôt qu'à la seule présence d'un organe.

Le rendu de surface et de coupe anatomique emploie des matériaux procéduraux
avec pores irréguliers, faisceaux orientés, marbrures, réflexion humide et
approximation de diffusion lumineuse. Les paramètres viennent des cellules
vivantes du tissu (polarité, collagène, élastine, énergie). L'élastine sert ici
de proxy visuel de souplesse/hydratation, pas de mesure physique d'eau.

Ces coefficients et la grammaire anatomique restent des hypothèses de jeu,
non une relation génome/anatomie validée. Une courte séquence arbitraire ne
permet pas de déduire scientifiquement un organe, une espèce, ni les protéines
spécifiques d'un tissu ; ces rôles demandent des annotations explicites.

### Géométrie des tissus à l'échelle anatomique

Les vues Anatomie, Squelette et Fibres utilisent des maillages spécialisés
(`tissue_geometry.hpp`), et non des noyaux sphériques par cellule :

- muscles : faisceaux fusiformes à extrémités effilées, sillons longitudinaux
  en géométrie et compartiments séparés ;
- tendons : cordons fibreux étroits reliant une extrémité musculaire à un
  site osseux vivant proche ;
- os : diaphyses amincies, extrémités élargies, plaques crâniennes voûtées ;
- muqueuses digestives : parois d'épaisseur finie, lumière ouverte et plis
  internes en relief, avec une fenêtre longitudinale pour l'observation ;
- conjonctif : nappes ondulées et cordons de collagène ;
- vaisseaux et nerfs : réseaux tubulaires ; glandes/parenchymes : volumes
  allongés ou lobés, regroupés par organe et compartiment anatomique.

La reconstruction utilise les positions des cellules vivantes, leurs organes,
leur polarité et leur collagène. Une région absente ne reçoit pas de maillage,
et les composantes éloignées ne sont pas comblées artificiellement. Les
cellules individuelles restent représentées à l'échelle microscopique dans
la vue Cellules. Les insertions tendineuses et les formes sont des illustrations
procédurales : le modèle ne possède pas d'atlas des muscles nommés, ni de
cartographie histologique exhaustive.

Contrôle de géométrie indépendant du contexte graphique :

```sh
cmake --build build-evolution --target mimir_evolution_geometry_test
./build-evolution/bin/mimir_evolution_geometry_test
```

Les points osseux de cette simulation sont des supports macroscopiques épars :
les diaphyses interpolent les supports voisins et la plaque crânienne est
raccordée au support osseux proche. Cette reconstruction ne fournit pas une
segmentation os par os ni un atlas anatomique complet. Les muqueuses ouvertes
sont une coupe de visualisation, pas une lésion simulée.

## Référence anatomique humaine documentée

Le profil humain utilise désormais BodyParts3D (adulte masculin), avec des repères
d'organes issus du manifeste de référence et un rendu de ses maillages source.
Les formes génériques procédurales des autres programmes ne sont pas une validation
d'anatomie humaine. Les tissus érectiles sont représentés uniquement dans un contexte
anatomique non sexuel, avec chambres caverneuses, corps spongieux/urètre et perfusion.

Références pour la séparation des structures :
- [DBCLS, description et coordonnées de BodyParts3D](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/README_e.html).
- [Texas Tech, tables du périnée et des organes génitaux externes](https://anatomy.ttuhscep.edu/reproductive_system/perineum_tables.html).
- [OpenStax, couches cutanées](https://openstax.org/books/anatomy-and-physiology-2e/pages/5-1-layers-of-the-skin)
  et [annexes cutanées](https://openstax.org/books/anatomy-and-physiology-2e/pages/5-2-accessory-structures-of-the-skin).

Les fibres neuronales, ramifications capillaires, follicules et glandes ajoutés
par le générateur sont des compléments de simulation, pas une segmentation
histologique mesurée de l'individu. Les orifices de la reconstruction procédurale
sont des ouvertures de surface, les surfaces d'atlas conservent leur géométrie
source. L'horloge d'âge relatif est une mesure de durée à échelle explicitée,
indépendante d'une prétendue calibration clinique du cycle de vie.
