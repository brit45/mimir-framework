# Atelier du vivant — génération depuis la séquence seule

Voir aussi [physiologie, cytosquelette et raisonneur](BIOLOGY.md) pour les organes, hormones, fluides, réseaux nerveux, réparation et modèles Mímir de décision.

Jeu C++17 / SFML 3 / OpenGL 2.1 utilisant des graphes Mímir natifs. **La forme initiale, les proportions et la graine de développement du jeu sont dérivées de la séquence ADN/ARN**. Une configuration optionnelle d’annotations fournit les exons et les paramètres régulateurs qui ne peuvent pas être déduits de la séquence seule. Le bouton de choix d'organisme et l'option `--organism` ont été supprimés. Le nom du fichier et l'en-tête FASTA ne servent pas à choisir la forme.

**La relation séquence → forme est une grammaire de jeu inventée, documentée ci-dessous. Ce n'est pas une reconnaissance d'espèce ni une reconstruction biologique réelle.** Les poids du décodage génétique sont définis à la main, sans entraînement sur des génomes et organismes réels. Les politiques mécaniques et d’assemblage sont entraînées séparément sur des objectifs synthétiques et des observations du simulateur, sans validation biologique.

```sh
./examples/evolution/run.sh
./examples/evolution/run.sh --sequence ATGAACGCTGGTTAA
./examples/evolution/run.sh --file examples/evolution/sequences/chat.fasta
./examples/evolution/run.sh --file examples/evolution/sequences/meduse.fasta --warmup 180 --view surface
./examples/evolution/run.sh --file examples/evolution/sequences/virus.fasta --no-host
```

Le premier lancement compile dans `build-evolution` : CMake, compilateur C++17, dépendances Mímir, SFML **3** et OpenGL. `MIMIR_BUILD_JOBS=4` règle le parallélisme. Les suivants réutilisent la compilation. Binaire direct : `./build-evolution/bin/mimir_evolution`. Calculs Mímir sur CPU, sans CUDA/ROCm/OpenCL/Vulkan ; rendu via le pilote OpenGL matériel ou logiciel, contexte de compatibilité 2.1 et profondeur 24 bits. La police Linux par défaut est DejaVu Sans ; ailleurs, passer `--font /chemin/police.ttf`.

Les vues peau et anatomie reconstruisent des surfaces continues à partir des cellules vivantes, avec normales lissées, variations de matière discrètes, éclairage à trois sources et ombre de contact au sol. Les fibres courtes des mammifères suivent la surface reconstruite. Ces détails visuels ne modifient ni le génome ni les décisions de développement. La vue Cellules conserve les unités individuelles.

Pendant la phase ovule/embryon, un milieu liquide protecteur est représenté par une enveloppe translucide, des particules en suspension et de légères ondulations. Son volume suit les cellules vivantes ; il s'efface sur les 18 premières secondes post-embryonnaires. La teinte est plus chaude chez les mammifères et plus aquatique pour les autres profils. Il s'agit d'une illustration de culture protectrice, pas d'une simulation de composition du liquide amniotique, d'osmose ou de mécanique des fluides. Les apports restent assurés par le système. Bactéries et virus ne reçoivent pas cette enveloppe embryonnaire.

## Éditeur de séquence

Le champ présente trois lignes de 72 bases, regroupées par codons, avec numéros de position et couleurs des bases. La mise en page n'ajoute aucune base ou espace au génome.

- Cliquer place le curseur. Glisser, Maj+clic ou Maj+flèches étend la sélection.
- Gauche/droite : une base ; Ctrl+gauche/droite : trois bases. Haut/bas : une ligne. Page précédente/suivante : trois lignes.
- Début/Fin : début/fin de ligne ; Ctrl+Début/Fin : début/fin de séquence.
- **Ctrl+A sélectionne tout sans effacer**. Taper ou coller remplace la sélection.
- Ctrl+C copie la sélection, ou toute la séquence si rien n'est sélectionné. Ctrl+X coupe la sélection. Ctrl+V colle au curseur.
- Retour arrière/Suppr effacent la sélection ou une base. Ctrl+Z annule ; Ctrl+Y ou Ctrl+Maj+Z rétablit. Effacer peut être annulé.
- La molette sur le champ fait défiler les lignes. Le curseur reste visible pendant la navigation au clavier.
- **Importer** ouvre un champ de chemin : saisir/coller un chemin, puis Entrée ou Charger. Échap/Annuler ferme la boîte. Le fichier importé devient un brouillon ; il ne remplace pas automatiquement la simulation.
- **Générer** ou Entrée dans l'éditeur applique les bases et redémarre le développement. Une saisie invalide conserve l'organisme courant. Échap quitte l'édition. L'édition et la boîte d'import suspendent le temps.

Le pied du champ indique ADN/ARN, nombre de bases, taux GC, nombre de régions codantes candidates, curseur, sélection et présence de modifications non appliquées. « Forme décodée » prévisualise la règle du jeu, tandis que l'en-tête et le titre de la fenêtre décrivent la simulation appliquée. Une erreur indique notamment la position d'une base invalide. Les caractères invalides ASCII restent visibles en rouge pour correction.

Entrée : au moins 3 bases, sans plafond fixe de longueur, ADN `ATCG` ou ARN `AUCG`, casse indifférente. Espaces et sauts de ligne ignorés. Un FASTA **à un seul enregistrement** est accepté ; son en-tête et les commentaires `;` sont ignorés. Plusieurs enregistrements sont rejetés sans concaténation. Les plafonds de 12 000 bases et de 1 Mio par fichier sont supprimés. La longueur reste limitée par la mémoire et le temps de calcul disponibles, sans troncature silencieuse. Bases ambiguës et mélanges T/U sont refusés lors de la génération. Les caractères non ASCII sont refusés à l'import/collage.

## Grammaire génétique fictive

L'ADN est le brin codant 5' → 3'. L'ARN est normalisé par U → T pour le calcul et l'hérédité. Le type ARN reste indiqué pour les particules virales. Sans T ou U, l'origine ADN/ARN est indiscernable. Des séquences ADN/ARN équivalentes produisent la même forme et la même graine.

Tous les triplets de la séquence sont analysés sur les deux brins et dans les six cadres de lecture. Le premier ATG/AUG conserve uniquement son rôle dans la grammaire de forme historique. Le **codon complet immédiatement suivant** est un « organisateur » artificiel du jeu. Il commande la famille anatomique via le graphe Mímir ; les autres caractéristiques et fréquences de codons modulent les proportions. Ces correspondances n'ont aucune valeur de classification biologique.

| Organisateur ADN (ARN équivalent accepté) | Forme du jeu | Exemple dans `sequences/` |
| --- | --- | --- |
| `GCT` | Vertébré générique | `generique.fasta` |
| `AAA` | Souris, oreilles rondes, pattes courtes, queue | `souris.fasta` |
| `AAC` | Chat, quadrupède aux pattes plus longues | `chat.fasta` |
| `AAG` | Dauphin, nageoires, queue, poumons | `dauphin.fasta` |
| `AAT` | Loche, poisson avec branchies | `loche.fasta` |
| `ACA` | Limace, corps mou sans os | `limace.fasta` |
| `ACC` | Méduse, ombrelle et huit tentacules | `meduse.fasta` |
| `ACG` | Bactérie unicellulaire, fission binaire | `bacterie.fasta` |
| `ACT` | Particule virale, assemblage dépendant d'un hôte | `virus.fasta` |

Un organisateur inconnu ou incomplet utilise la forme générique. Sans initiateur, la cellule initiale reste non proliférante. Aucun nom d'espèce, bouton caché, métadonnée FASTA ou paramètre de type externe n'entre dans le décodeur. Les fichiers proposés contiennent uniquement des **séquences synthétiques de démonstration**, pas les génomes des espèces nommées.

Exemple : `ATGAACGCTGGTTAA` contient l'organisateur `AAC` et produit la forme de chat du jeu. Changer ce codon change le programme anatomique ; modifier le reste peut modifier les proportions, les traits ou l'organisation. Chaque ATG, y compris un départ interne, ouvre une région codante candidate jusqu’au prochain STOP dans son cadre ou au dernier triplet complet. Les coordonnées sont exprimées sur la séquence entrée, en intervalles zéro-indexés [début, fin), hors codon STOP ; les régions sans STOP sont marquées incomplètes. La propriété `protein` historique conserve la première traduction directe pour compatibilité ; les traits et l’éligibilité à la division utilisent désormais toutes les régions candidates. Les fréquences de triplets couvrent les deux brins, y compris hors ORF ; 16 fenêtres de composition nucléotidique conservent une information de position. L’épissage nécessite les annotations explicites décrites ci-dessous ; les codes alternatifs et stratégies virales réelles ne sont pas déduits.

## Graphes Mímir et déterminisme

- **Expression : Linear(8,4) → Sigmoid**. Fractions de résidus hydrophobes, polaires, basiques, acides, glycine/proline, cystéine, taux GC et longueur protéique saturée à 40 résidus ; sorties croissance, adhésion, mobilité, efficacité énergétique.
- **DevelopmentModel : Linear(200,15) → Sigmoid**. Huit caractéristiques agrégées, 64 fréquences de triplets, 64 indicateurs du codon organisateur et 64 caractéristiques de composition par position. Les neuf premières sorties décodent la famille ; les six autres donnent longueur, largeur, tête/profondeur, membres, queue et texture. Il n'y a plus d'entrée « espèce choisie ».

La graine pseudo-aléatoire est calculée sur les bases ADN normalisées. À conditions identiques, mêmes bases → même forme et même développement, indépendamment des espaces, de la casse, du nom de fichier et de l'en-tête. Les mutations sont désactivées au départ ; l'utilisateur peut ensuite en activer pour l'évolution. Les paramètres de milieu, de mutation et d'hôte affectent naturellement le déroulement ultérieur, sans sélectionner une espèce.

Il faudrait un corpus biologique, des objectifs d'apprentissage et une validation actuellement absents pour apprendre une relation entre un génome réel et son développement. Cette grammaire déterministe ne résout pas ce problème scientifique.

## Développement, cycles et tissus

Les formes animales commencent par un ovule contenant le génome, activé sans fécondation. La mitose remplace chaque mère par deux filles identifiées, avec filiation et génome hérité. Segmentation, morula, blastula, gastrulation et embryon sont des étapes schématiques dépendant de l'effectif. Les positions, cibles et forces sont tridimensionnelles. Les proportions Mímir et le programme décodé dirigent la morphogenèse. Le premier plan comporte au maximum 240 cellules représentatives ; 15 secondes à effectif complet marquent le passage post-embryonnaire. Cela ne termine plus la simulation : croissance juvénile, augmentation progressive des sites (jusqu’à 480 unités affichées), activité adulte et renouvellement cellulaire continuent. Le plafond borne la représentation, pas le nombre cumulé de divisions.

Selon la forme, tissus : épiderme, muscles, digestif, nerveux, osseux, conjonctif, vasculaire, cardiaque, pulmonaire, branchial et mésoglée. Les vertébrés ont un squelette ; limace et méduse n'en reçoivent pas. Digestion/circulation/respiration modulent l'assimilation, le tissu osseux stabilise la forme et un signal nerveux commande les contractions. Les scores sont des fractions de tissus représentatifs formés, sans biochimie ou mécanique des fluides validées.

Les bactéries forment une colonie de 64 individus par fission binaire, sans ovule, noyau ni tissus animaux. La grille de colonie est une disposition de visualisation, pas un biofilm réaliste. Une évacuation périodique d’individus permet de poursuivre les fissions à la limite de 64 individus affichés ; elle est comptée séparément des morts.

Les virus sont stockés comme particules distinctes des cellules. Sans hôte, aucune réplication, même si le milieu est nourri. Un lot de quatre hôtes abstraits autorise quatre vagues de 16 nouveaux virions, soit 65 avec le fondateur. Ce scénario numérique n'est associé à aucun virus réel et ne décrit pas de protocole biologique. **H** active/retire l'accès à l'hôte ; redémarrer renouvelle le lot d'hôtes épuisés.

La loche est un poisson vertébré ; la limace est couverte séparément. Bactéries et virus ne sont pas classés parmi les animaux invertébrés.

## Vie après l'embryon et arrêt

La maturation initiale débouche sur une phase juvénile, puis une activité adulte. La taille croît progressivement selon les traits génétiques ; des sites compatibles sont ajoutés et alimentent de nouvelles divisions. Des cellules âgées de tissus renouvelables sont progressivement remplacées par les niches souches. Au plafond de représentation, ce renouvellement continue sans agrandir indéfiniment la population.

Aucune durée de partie ou étape fœtale n'arrête automatiquement l'animal. Le milieu, les hormones, les fluides, les nerfs, les décisions et le rendu continuent tant que le modèle conserve ses signes vitaux.

- **Pause / Espace** suspend temporairement le temps ; Reprendre le poursuit.
- **Arrêter** termine la génération courante sur demande. Le rendu, la caméra et l'éditeur restent accessibles ; **Générer** commence un nouveau développement depuis la séquence.
- L'absence de cellules vivantes arrête la simulation. Pour les animaux adultes, un état critique persistant d'énergie, d'oxygénation ou d'activité cardiaque peut également la terminer. Les seuils et délais sont des critères de jeu, sans signification clinique.
- Un arrêt vital est irréversible pour la partie : rétablir les ressources ne ressuscite pas automatiquement l'organisme. Générer crée une nouvelle cellule initiale.
- Les virus restent un cycle acellulaire dépendant des hôtes : ils n'ont pas d'indicateur de signes vitaux. L'épuisement des hôtes suspend leur réplication sans arrêter l'affichage.

L'indicateur **Vie**, l'étape et l'onglet **Tissus** montrent état, âge post-embryonnaire, taille et renouvellements. Les secondes simulées et durées de renouvellement sont conventionnelles, pas des âges biologiques réels.

## Milieu et vue 3D

Nourriture, nutriments, eau et lumière sont renouvelés automatiquement. Températures conventionnelles du jeu : 37 °C pour mammifères/générique, 22 °C pour loche/limace, 20 °C pour méduse, 30 °C pour bactérie. Aucun nourrissage manuel. Ces valeurs ne sont pas des recommandations biologiques.

- Pause/Espace : suspendre ; Vitesse : ×1/×4/×16.
- Mutation : 0/0,2/2 % par base copiée ; le plan organisateur initial reste fixe, les traits des copies sont recalculés.
- Clic droit glissé dans la scène : rotation ; molette : zoom ; R : caméra initiale.
- Touches 1–7 ou Vue 3D : anatomie ouverte, squelette, cellules, enveloppe externe, réseau nerveux, fluides, fibres/tendons (cytosquelette aux premiers stades).
- Clic gauche : inspecter une cellule/particule selon sa projection et sa profondeur.

Surfaces implicites extraites par tétraèdres depuis les cellules présentes, perspective, profondeur, deux lumières, reflets et détails procéduraux. Surfaces actualisées après changement d'effectif ou toutes les 0,5 seconde simulée. Rendu anatomique stylisé, sans photoréalisme ni précision médicale. Pas de sauvegarde complète du monde, ni de fécondation ou d’embryogenèse biologiquement validées.

## Gestion biologique et raisonneur

Les onglets **Organes**, **Signaux**, **Tissus** et **Décisions** exposent les états réellement calculés. Les organes ont des cellules, une formation et une activité ; les fluides transportent des ressources et déchets ; les hormones ont production, élimination et rétroaction. Le cytosquelette agit sur mécanique, transport et division. Les niches souches peuvent réparer des lésions selon des contraintes de lignage simplifiées.

Le raisonneur Mímir compare les sites et orientations, applique une décision, observe les filles puis corrige ses modèles de transition et de risque. Les poids appris et les épisodes peuvent être exportés :

```sh
./examples/evolution/run.sh --file examples/evolution/sequences/chat.fasta --warmup 180 --panel decisions --reasoner-out /tmp/mimir-cell-reasoner
```

Cette couverture est un socle non exhaustif. Les mécanismes scientifiques, approximations et hypothèses IA sont distingués dans [BIOLOGY.md](BIOLOGY.md), avec références et limites.

## Vérification

```sh
./build-evolution/bin/mimir_evolution --self-test
python3 examples/evolution/tests/ui_smoke.py
./build-evolution/bin/mimir_evolution --file examples/evolution/sequences/chat.fasta --warmup 180 --view surface --frames 3 --screenshot /tmp/chat.png
```

Les tests sans écran vérifient l'éditeur, FASTA unique/multiple, absence de troncature, décodage depuis les bases seules, invariance ADN/ARN/casse/métadonnées, graine déterministe, génération des neuf formes, organes, fission, dépendance virale à l'hôte, hérédité/mutations, apports, maillages et caméra.

Le test X11 nécessite Python standard, `libX11` et DISPLAY. Il injecte des événements uniquement dans la fenêtre du processus qu'il lance (vérification du PID), sans toucher au presse-papiers ni déplacer le pointeur. Il exerce sélection, insertion/suppression, annulation/rétablissement, import et génération. Il confirme la forme et la longueur appliquées par le titre de fenêtre, puis produit `/tmp/mimir-editor-ui.png` pour inspection.

Références pour les distinctions générales de cycles : [OpenStax — procaryotes](https://openstax.org/books/biology-2e/pages/22-2-structure-of-prokaryotes-bacteria-and-archaea), [National Academies / NCBI — How Infection Works](https://www.ncbi.nlm.nih.gov/books/NBK209710/), [OpenStax — cycle viral](https://openstax.org/books/microbiology/pages/6-2-the-viral-life-cycle). Elles ne valident pas les règles génétiques inventées de ce jeu.

## Limites du moteur génétique

L’analyse couvre toute la séquence acceptée, sans troncature. Aucun plafond fixe de bases ou de taille de fichier ne subsiste. ADN, protéine historique et régions candidates sont partagés entre les cellules tant que le génome est identique ; une mutation crée un nouveau stockage. Les scans restent linéaires en longueur et les ORF stockées consomment de la mémoire : un génome humain complet n’a pas été validé ici. Les ORF sont des candidats syntaxiques, pas des gènes identifiés, et leur agrégation n’est pas une mesure expérimentale d’expression. Le code nucléaire standard est utilisé. Le moteur ne déduit pas les exons, les promoteurs, les enhancers, les marques de chromatine, l’empreinte parentale ou les variants diploïdes depuis la séquence seule. Les annotations permettent l’épissage et une régulation réduite, décrits dans [GENETICS.md](GENETICS.md). La forme reste issue d’une grammaire artificielle ; aucun résultat n’établit une viabilité embryonnaire.

Exporter l’analyse sans fenêtre (coordonnées, brins, cadres, régions complètes/incomplètes et descripteurs transmis au modèle) :

```sh
./examples/evolution/run.sh --file sequence.fasta --genome-report /tmp/genome.json
```

## Épissage, épigénétique et régulation annotés

```sh
./examples/evolution/run.sh --file examples/evolution/genetics/splicing_demo.fasta --genetic-config examples/evolution/genetics/splicing_demo.json
./examples/evolution/run.sh --file examples/evolution/genetics/splicing_demo.fasta --genetic-config examples/evolution/genetics/splicing_demo.json --genome-report /tmp/genome-spliced.json
```

Cet exemple est synthétique. Il illustre deux isoformes, les états épigénétiques propres à chaque cellule et un réseau activateur/répresseur. Les mécanismes sont documentés ; leurs constantes et le lien aux traits du jeu ne sont pas calibrés expérimentalement. Voir [GENETICS.md](GENETICS.md) pour le format, les équations, les sources et les limites. Sans annotations, aucune marque épigénétique ni aucun exon n’est inventé.

L'import structurel d'un couple NCBI FASTA/GFF3 est disponible via
`python3 examples/evolution/tools/import_ncbi.py --fasta genome.fna --gff3 genomic.gff --seqid ACCESSION.VERSION --out-dir /tmp/import-ncbi`.
Il génère un FASTA sélectionné, les annotations JSON pour le moteur et un rapport
des exclusions. Les taux régulateurs ne sont pas déduits du GFF3. Voir
[GENETICS.md](GENETICS.md#import-de-références-ncbi-gff3fasta) pour l'utilisation et les limites.

La traduction annotée prend en charge les codes NCBI 1, 2 et 11 et leurs codons d’initiation. L’importeur accepte `--proteins protein.faa` pour ne conserver que les peptides identiques à leur référence par accession/version. Le rapport distingue cette vérification d’une simple conversion structurelle.

`--proteins protein.faa` fonctionne aussi directement avec `run.sh`, accompagné de `--genetic-config annotations.json`. La vérification native exige une correspondance pour chaque transcrit et signale les références manquantes ou différentes avant de démarrer la génération.

Exemple HBB : `--file` reçoit le CDS ADN de 444 bases et `--proteins` reçoit la protéine de référence de 147 acides aminés. Ce gène code une sous-unité de l’hémoglobine ; il ne constitue pas un génome humain complet.

```sh
./examples/evolution/run.sh \
  --file examples/evolution/sequences/hbb_cds.fasta \
  --proteins examples/evolution/sequences/hbb_protein.faa \
  --genetic-config examples/evolution/genetics/hbb_config.json
```

La référence protéique est issue de [UniProt P68871](https://rest.uniprot.org/uniprotkb/P68871.fasta), avec l’identifiant FASTA normalisé en `P68871`, également renseigné dans `protein_accession`. Le transcrit conserve son identifiant interne `HBB_P68871`.

Le raisonneur d’assemblage compare désormais les résultats à 0,5 et 4 secondes, suit les branches de descendance et révise une mémoire bornée de 256 expériences. L’onglet Décisions affiche les deux bilans et les relectures. Les graphes Mímir 19→24→3 et 23→12→1 utilisent les observations du simulateur ; leurs résultats ne constituent pas une validation biologique.

## Vue microscope par défaut

La vue `cells` (touche **3**) devient la vue de départ : fond clair, membranes translucides avec halo fin, cytoplasme granuleux, noyaux internes et petites inclusions. Les spécimens sont triés par profondeur pour composer les transparences. Le pincement de la membrane accompagne la cytocinèse ; les noyaux/amas de chromatine changent avec le cycle. Les bactéries présentent un nucléoïde diffus, sans noyau animal. Les positions, divisions et ressources du simulateur ne sont pas modifiées par ces effets.

- Clic droit glissé : tourner le volume en 3D.
- Molette sur le champ : zoom.
- **Maj + molette** sur le champ : mise au point ; le contraste et les détails s’atténuent selon la profondeur.
- **R** : réinitialiser caméra et mise au point.
- Les autres couches restent accessibles par les touches 1 à 7 ou le bouton de vue.

Le rendu est une illustration procédurale inspirée du contraste de phase, pas une simulation quantitative de l’optique ni une véritable image acquise au microscope. Les grains et inclusions ne représentent pas des molécules identifiées ; aucune échelle en micromètres n’est déduite des unités du jeu. Les shaders GLSL 1.20 fonctionnent dans le contexte OpenGL 2.1 existant ; un rendu translucide simplifié sert de repli si les shaders ne sont pas disponibles. Le cycle viral conserve son illustration distincte.

Dans la vue microscope, la caméra suit le centre de la colonie bactérienne pour conserver le spécimen dans le champ ; ce déplacement est aussi pris en compte pour la sélection des cellules.

## Protéines, sang et reproduction

L’onglet **Assembl.** et `--panel molecules` exposent les assemblages actine/myosine, mucines, hémoglobine, protéines plasmatiques, plaquettes et fibrine, ainsi que les populations germinales. Le bouton **Lésion vasculaire** déclenche la réponse de coagulation réduite. Voir [MOLECULES.md](MOLECULES.md).

Le bouton **Chromosomes** permet d’importer le découpage et les seconds homologues depuis un JSON, puis de l’appliquer avec **Générer**. L’onglet **Chromos.** montre les copies modélisées et les hypothèses. `--chromosomes fichier.json` permet le même chargement au lancement. La méiose et la fécondation entre deux parents simulés sont décrites avec un exemple complet dans [CHROMOSOMES.md](CHROMOSOMES.md). Ces mécanismes sont des modèles réduits de jeu, sans validation de viabilité biologique.

## Base de connaissances biologiques

Le bouton **Base biologique** (ou `./examples/evolution/run.sh --knowledge`) ouvre un corpus consultable de 60 règles, 108 entités et 41 sources. Division, protéines/lipides, vitamines, hormones, tissus, fluides et organes sont reliés avec leurs conditions, portée et limites. Les règles sont documentaires et ne changent pas automatiquement les paramètres du moteur. La base JSON et SQLite, les commandes de recherche et les limites scientifiques sont décrites dans [knowledge/README.md](knowledge/README.md).

## Rendu du corps

La vue **Peau** est la vue de départ ; la touche **3** conserve l’observation au microscope. Le corps développé utilise une enveloppe continue des volumes anatomiques déjà produits par le modèle, avec contrôle de présence des cellules autour de chaque partie. Les cellules restent visibles dans les premières phases et pour les formes sans plan anatomique volumique. Cette reconstruction visuelle comble les espaces de l’échantillonnage cellulaire ; elle ne représente pas chaque cellule de surface individuellement.

Les raccords entre volumes, les normales lissées, les détails positionnés sur la tête et une matière à rugosité contrôlée réduisent l’aspect d’amas de sphères. Le matériau combine diffusion, reflet microfacettes et une faible diffusion enveloppante illustrative. Il ne s’agit ni d’une mesure des propriétés optiques des tissus, ni d’un calcul complet de transport sous la peau ou de fourrure. Un rendu OpenGL classique reste disponible automatiquement si le shader ne peut pas être chargé.

L’anatomie conserve les proportions et les limites du programme de développement existant : un rendu plus naturel ne valide pas une morphologie prédite depuis un génome réel. Le nom d’un fichier FASTA ne choisit pas une espèce. Pour voir le profil synthétique de démonstration du dauphin, utiliser :

```sh
./examples/evolution/run.sh --sequence ATGAAGGCTGGTAAACCTTCTGAACTGCGTGGTTATGATGCTGCTGGTTAA --warmup 300 --view surface
```

## Exécution du cycle de vie

Le bouton **Cycle simulé** et `--panel lifecycle` présentent maintenant les mécanismes natifs de gestation, naissance, adaptation néonatale et vieillissement. Les paramètres, expériences sans fenêtre et limites scientifiques sont détaillés dans [lifecycle/README.md](lifecycle/README.md). Exemple : `./examples/evolution/run.sh --life-config examples/evolution/lifecycle/accelerated_aging.json --panel lifecycle`. Les parents sont conservés et continuent d’évoluer lorsqu’on observe leur descendant.

## Exploiter le NN de décision

Le contrôleur reçoit désormais 27 signaux, incluant voisinage, approvisionnement et réserve du cycle de vie. Il apprend des corrections au prior avec deux têtes temporelles, et mesure séparément les pertes de descendance. `--decision-mode adaptive|rules|frozen` permet de comparer les politiques ; `--reasoner-in dossier` réutilise les poids d’un checkpoint v5 sur une nouvelle trajectoire. Le panneau **Décisions** expose erreurs NN/prior, influence, motifs et retours observés. Voir [DECISIONS.md](DECISIONS.md) pour les objectifs, limites, exports et commandes de comparaison.

## Référence humaine et génération anatomique

Le lanceur sans argument ouvre désormais le profil humain, avec une anatomie
masculine de référence. Le fichier `sequences/human_program_demo.fasta` est un **programme
synthétique de test**, pas un génome humain. Les autres séquences restent
utilisables avec `--file` ou `--sequence`.

Le rendu humain utilise les véritables surfaces de **BodyParts3D 4.0** : muscles,
os, tendons, artères, veines, organes, système nerveux, peau et structures
uro-génitales. Les fichiers miroirs `FJ…M.obj` sont conservés, avec leurs noms
et identifiants FMA. Les maillages de l'archive du fournisseur sont importés
sans réduction supplémentaire de polygones. Cette archive est elle-même la
distribution « polygon reduction 99% » du fournisseur : il ne s'agit pas des
surfaces originales non décimées. Voir `assets/bodyparts3d/NOTICE.txt` et le
manifeste pour les comptes, la provenance, les modifications et le SHA-256.

Acquisition/reprise et conversion, sans dépendance Python externe :

```sh
bash examples/evolution/tools/fetch_bodyparts3d.sh
./examples/evolution/run.sh
```

Les données sont sous [CC BY 4.0, selon le fournisseur](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html).
Attribution : **BodyParts3D, © The Database Center for Life Science licensed
under CC Attribution 4.0 International**. Le pack représente un adulte masculin ;
il ne valide pas une anatomie féminine, un développement embryonnaire individuel
ou un phénotype déduit d'un génome. Les compléments calculés (capillaires fins,
arborisations neuronales, poils, follicules et glandes cutanées) sont distingués
des surfaces de référence dans le rapport.

- Touches **1–7** : anatomie, squelette, cellules, peau, nerfs, circulation,
  muscles/tendons ; **8** : anatomie uro-génitale, **9** : peau/follicules/glandes.
- Le bouton **Anatomie** donne les comptes des structures et du maillage de référence.
- Les vues 8 et 9 cadrent respectivement le bassin et la région céphalique du profil humain.
- `--panel decisions` montre les recherches du générateur, les propositions NN,
  les candidats mesurés et les mises à jour ; `--panel anatomy` montre la couverture.

```sh
./build-evolution/bin/mimir_evolution \
  --file examples/evolution/sequences/human_program_demo.fasta \
  --genetic-config examples/evolution/genetics/human_reference_testicular.json \
  --warmup 220 --view anatomy --panel anatomy
```

### Âge de l'entité

L'âge relatif part de la cellule fondatrice/du zygote, s'arrête avec la simulation
et revient à zéro pour un nouveau sujet. Il est accumulé en double précision,
indépendamment de l'âge des cellules remplacées. L'interface affiche années,
mois, jours, heures, minutes et secondes ; le panneau Cycle et le rapport JSON
donnent aussi les totaux dans chaque unité. Une année de durée vaut 365,25 jours,
un mois un douzième d'année : ce ne sont pas des mois calendaires.

Par défaut, une seconde simulée ajoute une seconde d'âge relatif. Exemple
explicite de changement d'échelle d'affichage : `--age-scale 86400` (une journée
relative par seconde simulée), ou `age_seconds_per_simulation_second` dans la
configuration du cycle. Cette option ne calibre pas les vitesses biologiques
de maturation ou de gestation.

### Validation

```sh
cmake --build build-evolution --target mimir_evolution_geometry_test mimir_evolution_age_test mimir_evolution_atlas_test
./build-evolution/bin/mimir_evolution_geometry_test
./build-evolution/bin/mimir_evolution_age_test
./build-evolution/bin/mimir_evolution_atlas_test
python3 examples/evolution/tests/test_human_anatomy.py
```

Pour une séquence humaine réelle, utiliser `--genetic-config
examples/evolution/genetics/human_reference_testicular.json` (champ explicite
`species_tag: Homo sapiens`) avec son propre `--file`. La référence humaine est
alors déclarée par les métadonnées et non devinée depuis un codon arbitraire ;
les traits et les entrées du générateur continuent à provenir de la séquence
fournie. Cela ne transforme ni un gène isolé ni l'atlas adulte en prédiction
d'un individu ou en simulation clinique de son développement.

Le fichier historique `sequences/humain.fasta` a subi un écrasement accidentel
pendant cette modification. Voir [la note de récupération](sequences/RECOVERY_humain.md) :
la version archivée du 22 novembre a été restaurée octet pour octet depuis
l’historique VS Code, avec contrôle SHA-256. La démonstration utilise exclusivement
`human_program_demo.fasta`.

### Architectures IA pour la morphogenèse

Le panneau **Architectures IA** (`--panel architectures`, accessible depuis
Anatomie) expose trois nouvelles architectures entraînées par le runtime natif
Mímir, en complément du proposeur et du raisonneur cellulaire existants :

- **GraphSAGE** : deux passes de messages apprises entre organes reliés par
  proximité ou par un vaisseau. Les 16 caractéristiques de chaque organe
  décrivent position, dimensions, état cellulaire et traits génomiques. Le réseau
  apprend les déplacements et changements de dimensions réellement observés
  deux secondes plus tard. Les corrections des cibles cellulaires et de l'atlas
  sont bornées à 0,5 unité par axe et 2 % de taille.
- **GRU temporel** : quatre observations successives, espacées d'environ deux
  secondes, avec huit états physiologiques et huit commandes anatomiques.
  Il prédit énergie, oxygénation et contrainte mécanique futures. Les erreurs
  sont mesurées avant apprentissage, face au maintien du dernier état.
  Son influence dans le classement des plans dépend de cette calibration.
- **Mélange de trois experts avec porte Softmax apprise** : experts de surface
  et musculosquelettique, vasculaire, et neural/appendices. Ils proposent trois
  programmes spécialisés et leur mélange ; chaque programme est construit et
  évalué géométriquement avant sélection. Les experts apprennent les paramètres
  du programme retenu ; la porte apprend les coûts mesurés des propositions.

Les agrégations de voisins et leur gradient sont explicites ; les encodeurs,
les deux transformations de messages, les têtes, le GRU et la porte utilisent
les opérateurs et l'autograd Mímir. Neuf réseaux supplémentaires sont sauvegardés
sous `anatomy/architectures/`, avec contrat des entrées ordonnées, topologies et
empreintes des poids vérifiés au chargement. Les anciens checkpoints anatomiques
sans ce dossier restent acceptés : les nouveaux réseaux démarrent alors vierges.
Le chargement transfère les poids, sans réutiliser une ancienne trajectoire ni
ses statistiques de calibration.

`--decision-mode adaptive` apprend sur les observations ; `frozen` conserve les
poids et mesure les prédictions ; `rules` désactive leur influence.
`--anatomy-architectures all|off|graph|temporal|experts` permet l'ablation des
nouveaux réseaux. Le coût géométrique principal ne peut pas augmenter par rapport
au programme précédent dans le même état. La sélection tient aussi compte de la
couverture nerveuse, de la longueur matérielle des nerfs et du risque prédit
calibré. Le réseau de graphe n'agit qu'après une amélioration mesurée de ses
prédictions face à la persistance. Les compteurs affichent les corrections
cellulaires réellement appliquées et les mises à jour des poids.

Ces modèles apprennent les transitions et objectifs du simulateur ; la séquence
alimente leurs caractéristiques et les règles de développement. Leur ajout
n'établit pas une prédiction biologique validée d'une anatomie humaine à partir
de l'ADN. Le rendu des organes humains reste fondé sur les maillages anatomiques
BodyParts3D, enrichis et déformés par le programme simulé.

```sh
cmake --build build-evolution --target mimir_evolution_architectures_test
OMP_NUM_THREADS=2 ./build-evolution/bin/mimir_evolution_architectures_test
python3 examples/evolution/tests/test_anatomy_ai.py
```
