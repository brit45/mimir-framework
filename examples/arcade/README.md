# Mímir Arcade — neuf jeux et apprentissage visible


Neuf jeux dans la **même fenêtre**, avec leurs modèles natifs Mímir et leurs évaluations affichées :

- **Neon Catch** : attraper les étoiles et éviter les météorites.
- **Neon Rally** : déplacer une raquette, anticiper les rebonds et renvoyer la balle.
- **Échecs**, **Go 9 × 9**, **Dames 10 × 10** : apprentissage pendant les parties visibles, sans préentraînement, en auto-jeu, contre vous ou contre Ollama.

- **Snake** : apprentissage en direct par essais, échecs et nouvelles tentatives.
- **Pac-Man** : labyrinthe original, pastilles, super-pastilles et trois fantômes.
- **Locomotion** : bipède, quadrupède, apode, hexapode, octopode, décapode ou myriapode ; atteindre la case rouge en 45 secondes.
- **Casse-brique** : déplacer la raquette, faire rebondir la balle et détruire les 50 briques avant de perdre trois vies.

Les jeux conservent leurs apprentissages séparément. Snake, Pac-Man et le casse-brique apprennent aussi de vos commandes en mode humain.

Les boutons en haut et **F1 / F2 / F3 / F4 / F5 / F6 / F7 / F8 / F9** changent de jeu sans ouvrir une autre fenêtre.
Chaque partie conserve sa position, son score, sa pause et son mode IA/clavier
lors du changement. Seul le jeu affiché avance. Les checkpoints et les reprises
des jeux sont séparés. Chaque adversaire personnel part de poids aléatoires par
défaut et peut reprendre votre apprentissage explicite avec `--resume-player`.

```sh
./examples/arcade/run.sh                # Catch ; F2 ouvre Rally
./examples/arcade/run.sh --game rally   # Commencer directement par Rally
```

## Échecs, Go et Dames : apprendre devant vous

**Aucun préentraînement pour ces trois jeux.** Par défaut, aucun fichier de poids
n’est chargé. À l’ouverture, une première IA **A** est initialisée aléatoirement,
puis une IA **B** reçoit une copie de ses poids. Elles ont donc la même
architecture et les mêmes valeurs initiales, avec des modèles, des gradients
et des états Adam séparés. Les deux démarrent **en pause, avec zéro mise à jour**.
La simple ouverture ou la pause n’entraîne aucune IA. Leur apprentissage reste
en mémoire lorsque vous changez de jeu et peut être repris explicitement avec
`--resume-player`.

```sh
./examples/arcade/run.sh --game chess     # F3
./examples/arcade/run.sh --game go        # F4
./examples/arcade/run.sh --game draughts  # F5
```

- **Espace** : lancer la confrontation **IA A contre IA B** et les gradients en
  direct, ou mettre en pause.
- **S** : jouer un seul coup et apprendre sa conséquence, même en pause.
- **+ / −** : régler la vitesse de 0,5 à 20 coups par seconde.
- **Tab** : jouer le premier côté contre le modèle, ou revenir à l'auto-jeu.
- **O** : activer/désactiver le duel contre Ollama local ; Mímir joue le camp
  initial (Blanc aux échecs/dames, Noir au Go). Les coups Ollama sont demandés
  en arrière-plan.
- Au tour humain : cliquer une pièce puis une destination surlignée ; au Go,
  cliquer une intersection. **P** passe au Go. Une promotion humaine devient
  automatiquement une dame aux échecs ; le modèle peut choisir les quatre promotions.
- **R** : nouvelle partie en conservant les deux IA et leurs apprentissages.
- **N** : nouvelle paire de modèles, compteurs remis à zéro, en pause.

Le panneau central identifie les couleurs de **A** et **B**, le modèle au trait,
les **mises à jour réelles d’Adam de chaque IA**, leurs pertes et les résultats
de leurs confrontations. Le panneau de droite affiche les coups légaux évalués
pour l’IA au trait, la valeur de la suite, le bonus de matériel et la perte du
modèle ayant joué. Au départ, un quart des coups IA sont exploratoires ; ce choix
est indiqué. Seul le jeu affiché avance et apprend.

Chaque réseau de valeur est un graphe natif `1208 → 48 → 24 → 1`,
Linear/ReLU/Tanh, initialisé avec Xavier. Les entrées encodent les pièces des deux
camps du point de vue du joueur au trait et quelques informations de règle.
Après un coup d’auto-jeu, **seule l’IA qui vient de jouer** met à jour ses poids.
Sa cible TD utilise la valeur de l’autre IA à la position suivante, avec signe
inversé et actualisation 0,99, un bonus de variation de matériel de 0,025 et une
perte quadratique. L’anticipation des réponses utilise aussi le modèle du camp
concerné à chaque demi-coup.

À la fin d’une partie, chaque IA apprend le résultat final sur ses propres
positions réellement jouées : +1 si elle gagne, −1 si elle perd, 0 pour une nulle.
Les choix exploratoires et les mises à jour indépendantes permettent aux modèles
de diverger et d’essayer d’autres suites de coups. Ils ne recopient pas leurs
poids l’un dans l’autre après chaque tour. Les couleurs alternent après les
parties d’auto-jeu achevées pour que chaque IA joue les deux camps ; une partie
interrompue avec R conserve l’affectation des couleurs.

Avec **O**, le réseau de valeur Mímir joue contre le modèle Ollama local. Pour
chaque tour d'Ollama, Arcade envoie la position et la liste complète des coups
légaux ; le modèle ne choisit qu'un index dans cette liste, que l'application
valide avant de jouer. Les coups et le résultat final des deux camps entraînent
le même réseau Mímir, avec son état Adam habituel. La requête tourne en arrière-plan ;
une erreur Ollama est affichée et met la partie en pause au lieu de bloquer la fenêtre.
Le modèle par défaut est `qwen3.5:latest`. Configurez `MIMIR_ARCADE_OLLAMA_MODEL`
pour en choisir un autre, et `MIMIR_ARCADE_OLLAMA_PORT` si Ollama écoute sur un
autre port. La connexion reste limitée à `127.0.0.1`; aucun service distant
n'est contacté. Le mode, le modèle et les poids appris sont conservés dans le
profil personnel.

Ce sont de vrais gradients natifs, sans ouvertures apprises, Stockfish, moteur Go,
dataset ou réseau externe. Les débuts sont donc faibles ; l’exploration et une
baisse de perte ne prouvent pas à elles seules une amélioration de la force de jeu.

Avec **Tab**, le mode humain reste un duel contre l’IA principale A. Les coups
de ce duel entraînent uniquement A ; le profil personnel reçoit uniquement vos
choix humains. Si le mode change en cours de partie, les positions d’auto-jeu déjà
jouées restent attribuées à leur IA pour l’apprentissage du résultat final.
Au premier lancement de l’auto-jeu après un apprentissage humain,
B reçoit les poids actuels de A. Après cette première synchronisation, revenir à
l’auto-jeu conserve les deux apprentissages indépendants.

Les options `--train`, `--evaluate` et `--resume` sont refusées pour ces plateaux :
l'apprentissage se fait uniquement dans la fenêtre. Les tests exécutent quelques
coups temporaires sans conserver de poids ; ils ne fournissent aucun modèle appris.

### Tous les jeux : apprendre de vous et tenter de vous battre

```sh
./examples/arcade/run.sh --manual
# F1 Catch · F2 Rally · F3 Échecs · F4 Go · F5 Dames · F6 Snake · F7 Pac-Man · F8 Locomotion · F9 Casse-brique
# Aux plateaux : Espace démarre la partie ; vous jouez le premier côté.
```

Le modèle de vos préférences apprend **uniquement vos actions humaines** : clics
sur les plateaux et choix gauche/attendre/droite au clavier dans les jeux d'action.
Les coups de l'IA, de l'auto-jeu et la touche S ne sont jamais des étiquettes
humaines. Un modèle de préférences distinct est conservé pour chaque jeu. Les profils ne se
mélangent pas entre jeux ou entre dossiers de joueurs.

**Échecs, Go, Dames.** Le réseau de choix `24 → 32 → 1` est appris en ligne par
entropie croisée sur les coups légaux, avec Adam et les 256 derniers choix humains.
Ses caractéristiques décrivent notamment les positions, déplacements, promotions,
prises, matériel ou voisinage des pierres ; le Go inclut explicitement la passe.
Il estime vos ripostes à chaque coup envisagé de l'IA. Jusqu'à huit réponses les
plus probables sont évaluées avec le réseau de valeur, puis pondérées pour
ajuster le classement des coups. Ce budget borne le coût de calcul au Go.
L'adaptation monte avec les observations, jusqu'à 75 %. Le réseau de valeur
apprend toujours les victoires, défaites et positions effectivement rencontrées.
Un compteur de victoires **Vous / IA** ne compte que les parties dont tous les
coups du premier côté ont réellement été choisis par vous.

**Catch et Rally.** Comme ce sont des jeux de score, le défi se joue en deux tours :
vous jouez d'abord, puis l'IA repart de **la même graine et du même état initial**
pour tenter de faire mieux. Les trajectoires ultérieures peuvent dépendre des
coups, notamment les rebonds et nouveaux services de Rally. L'IA a son propre
réseau de valeurs Double DQN, initialement aléatoire, qui apprend de vos transitions
état/action/récompense puis de sa propre tentative. Un réseau de choix apprend
vos commandes et contribue au classement des actions projetées. L'apprentissage
IA reçoit aussi **+2 si elle bat votre score, −2 si elle perd**, zéro si égalité.
Les expériences sont limitées à 4 096, les cibles sont resynchronisées toutes les
25 mises à jour, et les gradients s'appliquent pendant les parties affichées.
La démonstration préentraînée reste un mode séparé, sans mettre à jour ses poids.

Dans Catch/Rally, **Tab** alterne défi personnel et démonstration ; **R** relance
un défi sans effacer les poids. Après votre tour, le passage au tour IA est
automatique ; le résultat compare les deux scores et attend R pour le défi suivant.
Un tour annulé avec Tab ou R n'est pas annoncé comme gagné ou perdu.

L'interface affiche les observations humaines, mises à jour, scores personnels,
réponses anticipées et ajustements de classement. Les probabilités de choix ne
sont pas une certitude, et quelques exemples ne garantissent pas une IA plus forte.

### Profils locaux et reprise

Les sauvegardes sont automatiques après vos coups sur les plateaux, périodiquement
pendant l’auto-jeu, en fin de partie et à la fermeture. Les plateaux sauvegardent
les deux réseaux de valeur et leurs états Adam, même sans coup humain observé.
Les positions, trajectoires réellement jouées, RNG, couleurs et compteurs de
confrontation sont conservés avec le profil personnel. Catch/Rally conservent
aussi le replay et la cible DQN.
Le pointeur `latest.json` est publié après une sauvegarde complète ; deux générations
sont conservées. Le chargement ne lance aucun apprentissage hors partie.

```sh
# Reprendre vos propres apprentissages dans tous les jeux visités.
./examples/arcade/run.sh --manual --resume-player
# Séparer les profils de plusieurs joueurs (un sous-dossier par jeu).
./examples/arcade/run.sh --manual --resume-player --player-profile /tmp/mon-profil
```

Le dossier par défaut est `artifacts/player-profiles/`, avec des sous-dossiers
`neon-catch-v2`, `neon-rally-v1`, `chess-live`, `go-live`, `draughts-live`, `snake-live`,
`pacman-live` et `breakout-live`. La locomotion utilise un sous-dossier distinct
par morphologie et signature de squelette, décrit dans sa section.
Sans `--resume-player`, les adversaires personnels démarrent toujours neufs.
Avec cette option, un profil existant est repris ; un jeu sans profil reste neuf.
Les anciens profils à un seul réseau restent reconnus, y compris les profils de
dames historiques. Leur réseau et leur profil humain sont repris ; le second
réseau reçoit les mêmes poids, avec un nouvel état Adam, et une nouvelle partie
commence. Les nouveaux snapshots de plateau reprennent aussi la position et
l’historique des règles, les trajectoires et les deux apprentissages. Comme
Snake, Pac-Man, la locomotion et le casse-brique, leur reprise démarre en pause.
`--manual` permet de reprendre en mode humain.
**N** réinitialise les modèles et le profil actif. Les snapshots de récupération
encore retenus ne constituent pas une suppression complète des anciennes données.
Aucun profil personnel pré-appris n'est fourni.

[Profil et réponse anticipée](artifacts/preview-player-style.png) ·
[Défi personnel Catch/Rally](artifacts/preview-personal-challenge.png).

Les tests natifs vérifient les cinq modèles, la séparation des jeux, l'influence
sur les décisions, l'objectif battre votre score et les reprises. Les tests
`all_personal_ui_smoke.py` et `player_style_ui_smoke.py` utilisent uniquement des
profils temporaires, supprimés ensuite, et vérifient les vrais contrôles humains.

### Règles des variantes de l'arcade

- **Échecs 8 × 8** : coups respectant l'échec au roi, roque, prise en passant,
  quatre promotions, mat et pat. Nulles automatiques à trois répétitions,
  100 demi-coups sans pion ni capture, matériel manifestement insuffisant
  (roi seul ou roi + une pièce mineure contre roi), ou limite de 400 demi-coups.
  Les procédures de réclamation et toutes les positions mortes des tournois
  ne sont pas reproduites.
- **Go 9 × 9** : captures de groupes sans libertés, suicide interdit,
  superko positionnel, deux passes pour terminer, score de surface avec komi 7,5.
  Les groupes morts doivent être capturés avant de passer : il n'y a pas de
  négociation ou de marquage des pierres mortes. À 360 coups, le score de surface
  clôt la partie automatiquement.
- **Dames 10 × 10** : vingt pions par camp, prises avant et arrière, prise du
  maximum de pièces obligatoire, rafles, dames volantes, promotion après la
  fin du coup. Les pièces prises bloquent encore les trajectoires jusqu'à la
  fin de la rafle. Nulles à trois répétitions, 50 demi-coups de dames sans
  capture ni mouvement de pion, ou limite de 400 demi-coups.

La vérification native comprend le perft d'échecs **20 / 400 / 8 902**, le mat,
le roque attaqué, la prise en passant, les promotions, les rafles maximales,
les dames volantes, le ko, le suicide et le komi. Le test graphique vérifie
l'initialisation à zéro, les gradients visibles des trois jeux, le reset des
poids et un coup humain e2–e4 :

```sh
./examples/arcade/run.sh --self-test
python3 examples/arcade/tests/board_ui_smoke.py  # Session graphique X11
python3 examples/arcade/tests/ollama_opponent_ui_smoke.py  # X11 + serveur Ollama local simulé
```

[Aperçu de l'apprentissage visible](artifacts/preview-boards-live.png).

## Snake — « try and retries »

```sh
./examples/arcade/run.sh --game snake
```

**F6** ouvre Snake dans la même fenêtre. Le modèle commence neuf et en pause.
**Espace** lance les essais ; après chaque collision ou boucle sans nourriture,
le serpent est recréé et **le même modèle garde ses poids et ses expériences**.
**+ / −** règle la vitesse de 2 à 200 pas par seconde. Les délais de nouvelle
tentative raccourcissent avec l'accélération pour permettre davantage d'essais.
**S** exécute un pas, **R** recommence sans oublier, **N** remet le modèle à zéro.
**Tab** passe au clavier : les flèches contrôlent la direction, sans demi-tour
immédiat. Au clavier, une défaite attend R ; en mode IA, les reprises sont automatiques.

Le terrain fait 12 × 12 cases. Manger allonge le serpent ; heurter un mur ou le
corps termine l'essai. Entrer dans la case libérée par la queue est autorisé
si la nourriture n'impose pas une croissance. Remplir toute la grille gagne
l'essai. Une limite sans nourriture empêche les boucles infinies.

### Apprentissage réel par essais et erreurs

Le réseau natif Mímir `37 → 96 → 64 → 3` évalue **gauche, tout droit ou droite**,
relativement à la tête. Les observations décrivent les dangers adjacents, la
direction, la nourriture, le corps, les distances et le temps sans nourriture.
Les indications de danger ne masquent pas les actions : le modèle peut se tromper,
recevoir la pénalité et apprendre. Aucun joueur expert, chemin programmé ou modèle
pré-entraîné ne choisit les actions. Hors exploration, la réflexion compare les
suites simulées sur quatre coups à partir de ces valeurs apprises.

- Nourriture : **+5** ; grille remplie : **+10**.
- Collision : **−5** ; boucle sans nourriture : **−2**.
- Pas : −0,01, plus 0,03 fois le rapprochement de la nourriture.
- Après un record humain complet, l'IA reçoit aussi +2 / −2 / 0 en fin d'essai
  selon qu'elle dépasse, manque ou égale ce record. Les essais mixtes humain/IA
  ne sont pas comptés comme des records d'un seul joueur.

C'est un **Double DQN** à replay de 16 384 transitions, lots de 64, perte de Huber,
Adam à 0,0007 et actualisation 0,97. Les gradients commencent après 64 pas, puis
s'appliquent tous les deux pas. La cible est synchronisée toutes les 50 mises à jour.
L'exploration aléatoire descend de 90 % à 5 % sur 20 000 pas. Le panneau montre
les vrais scores Q, le choix exploratoire ou estimé, le dernier retour, les
essais terminés, le record et la perte TD. Une baisse de perte ne garantit pas
à elle seule une hausse du score : observer aussi les pommes et les échecs.

Le mode humain alimente un modèle de commandes distinct et les transitions DQN.
Le mode IA apprend de ses propres conséquences, sans enregistrer ses choix comme
s'ils venaient du joueur. Par défaut, tout l'apprentissage s'effectue dans la
fenêtre, à partir de poids aléatoires ; `--train` hors fenêtre est refusé.

### Reprise de Snake

```sh
./examples/arcade/run.sh --game snake --resume-player
```

Les fichiers locaux de `artifacts/player-profiles/snake-live/` conservent le
serpent, la nourriture, les RNG, les deux réseaux Q, Adam, les expériences,
l'exploration, les records et les essais. Une sauvegarde complète est publiée
après chaque fin d'essai et à la fermeture ; deux générations sont retenues.
La reprise démarre en pause. Sans `--resume-player`, une nouvelle session reste
neuve. Aucun poids de test n'est fourni comme apprentissage initial.

Les tests natifs vérifient murs, corps, queue mobile, faim, croissance, grille
remplie, conservation des poids entre essais, vrais gradients et continuation
identique après rechargement d'Adam/replay/RNG. Le test graphique utilise un dossier
temporaire :

```sh
python3 examples/arcade/tests/snake_ui_smoke.py
```

[Aperçu des essais visibles](artifacts/preview-snake-trials.png).

## Neon Rally (démonstration et règles)

La balle rebondit sur les côtés et le haut du terrain. La raquette se déplace
avec les flèches ou A/D ; **Tab** bascule vers l'IA, **Espace** met en pause,
**R** relance la partie du jeu affiché. L'objectif est **15 renvois** avant de
perdre les **trois vies**. Un renvoi rapporte 10 points et augmente la vitesse ;
une balle perdue coûte une vie et 15 points. La partie est aussi limitée à
800 pas de simulation.

Rally utilise un réseau Mímir distinct `37 → 96 → 64 → 3`, soit 10 051 paramètres.
Treize entrées décrivent la raquette, la position et la vitesse de la balle,
les vies, le temps, les renvois et les écarts relatifs ; les autres sont à zéro.
La position d'arrivée estimée par rebonds est une entrée calculée à partir de
la balle visible, pas un futur tirage. Double DQN apprend par les récompenses :
+1 par renvoi, −2 par balle perdue, −0,001 par pas et un petit signal de progression
vers le point d'arrivée visible (0,03 fois la réduction de distance).

Le même panneau de réflexion compare gauche/attendre/droite sur trois pas,
en utilisant les rebonds connus puis la valeur Q apprise. Une projection qui
perd la balle s'arrête : elle ne tire pas le service suivant. Les repères 1/2/3
montrent la trajectoire projetée de la balle. Les poids restent gelés en jeu.

Entraînement local réalisé : **180 000 interactions**, **44 873 mises à jour**,
environ **67,9 secondes**, graine 7319. Le checkpoint choisi sur 40 parties de
validation est celui du pas 30 000. Sur **200 autres graines de test** :

| Pilote Rally | Renvois réussis | Parties gagnées | Score moyen |
|---|---:|---:|---:|
| Réseau entraîné + projection | 3 000 / 3 000 | 200 / 200 | 150 |
| Réseau entraîné seul | 3 000 / 3 000 | 200 / 200 | 150 |
| Actions aléatoires | 233 / 833 | 0 / 200 | −33,35 |
| Réseau non entraîné | 158 / 758 | 0 / 200 | −37,1 |

Ces résultats concernent les règles actuelles et ces graines. Les parties
aléatoires se terminent plus tôt, donc le nombre d'échanges observés diffère.
[Rapport Rally](artifacts/neon-rally-v1/evaluation.json) ·
[Aperçu de la même interface avec Rally](artifacts/preview-rally.png).

```sh
# Un autre dossier permet de conserver le modèle fourni.
./examples/arcade/run.sh --game rally --train --steps 180000 --out /tmp/rally-run
./examples/arcade/run.sh --game rally --evaluate
# Reprendre un run existant, avec son jeu et sa graine d'origine :
./examples/arcade/run.sh --game rally --train --resume --steps 200000
python3 examples/arcade/tests/verify_rally.py
```

Les artefacts Rally sont dans `artifacts/neon-rally-v1/`. Le replay, l'optimiseur,
les positions, les vitesses et les états aléatoires sont sauvegardés comme pour
Catch. Le test natif couvre aussi les rebonds, le renvoi, la victoire, l'absence
de service futur dans la projection et la reprise déterministe Rally.
Le test graphique `tests/ui_smoke.py` vérifie F1/F2, les boutons de sélection,
la conservation des pauses, le maintien d'une fenêtre unique et le gel des deux modèles.

## Neon Catch v2

Déplacer un vaisseau sur cinq voies pour attraper les étoiles et éviter les
météorites. La v2 ajoute **trois objets simultanés**, une dérive latérale avec
rebonds, des bonus boucliers, des combos, trois vies et 45 objets par secteur.
Les durées de chute raccourcissent pendant la partie. Des objets peuvent arriver
ensemble sur des voies différentes : certaines étoiles doivent être sacrifiées.
Le même simulateur sert au clavier, à l'apprentissage et à la projection.

## Lancer le jeu

Depuis la racine du dépôt :

```sh
./examples/arcade/run.sh
```

[Aperçu de la vraie fenêtre et du panneau de réflexion](artifacts/preview-v2.png).

Le lanceur compile `build-evolution/bin/mimir_arcade` et charge le modèle entraîné
localement dans `examples/arcade/artifacts/neon-catch-v2/policy/`.

- **Tab** : basculer entre IA et clavier.
- **← →** ou **A/D** : déplacer le vaisseau au clavier.
- **Espace** : pause ; le panneau de réflexion reste lisible.
- **R** : nouvelle partie ; **Échap** : quitter.
- Les boutons à droite du terrain changent de pilote et relancent une partie.
- `--manual` permet de jouer sans checkpoint ; `--font CHEMIN.ttf` choisit une police.

Les étoiles rapportent de 12 à 20 points selon le combo. Une étoile manquée ou
un impact sans protection casse le combo. Une météorite coûte une vie et
15 points, sauf si elle consomme un bouclier. Un bonus violet ajoute un bouclier
(jusqu'à deux) et 3 points. La partie termine après les 45 objets ou à zéro vie.

## Réflexion affichée et réellement utilisée

Le panneau **Réflexion du pilote** présente les trois actions candidates et :

- leur valeur **Q** directement produite par le réseau natif ;
- leur **score de projection**, qui détermine l'action jouée ;
- la décomposition entre retour simulé sur les objets visibles et valeur future
  estimée par le réseau ;
- les étoiles, dégâts et boucliers consommés sur la trajectoire candidate ;
- le choix retenu et l'écart entre les deux meilleurs scores.

Le pilote développe toutes les suites d'actions de longueur trois : jusqu'à
**39 transitions simulées et 27 feuilles**. Le réseau Mímir évalue les feuilles
en un lot. Pour chaque première action, le meilleur chemin est conservé :

```text
score = r0 + 0,97 × r1 + 0,97² × r2 + 0,97³ × max Q(état projeté)
```

La simulation suit les positions, les rebonds, les boucliers et les collisions
connus. **La création de nouveaux objets est désactivée dans les projections** :
le pilote ne lit ni les futurs tirages ni l'état aléatoire du jeu. Les effets
de ces objets inconnus ne sont donc pas simulés sur cet horizon court.
La partie réelle n'avance pas et les poids restent gelés pendant la réflexion.

Les repères 1/2/3 sur le terrain indiquent les positions envisagées sur le chemin
retenu. Le bas du panneau conserve quatre actions et leurs récompenses réellement
observées. En mode clavier, le panneau montre une **proposition IA**, tandis que
l'action exécutée reste celle du joueur. En pause, le calcul est suspendu.

Ces nombres sont des estimations de retours et des projections de physique,
pas des probabilités de réussite. Le modèle est un réseau de valeurs ; aucun
modèle de langage ne rédige d'explication. Le détail des trois chemins et de
leurs scores est aussi présent dans la ligne `ARCADE_PLAY_COMPLETE` à la fermeture.

## Démonstration Catch : entraînement et résultats mesurés

Le modèle natif **37 → 96 → 64 → 3** a **10 051 paramètres**. Les entrées sont
les états visibles : position du vaisseau, vies, boucliers, combo, progression,
délai avant apparition et trois objets (présence, position, temps restant,
dérive, phase du rebond, type et distance horizontale). Il n'utilise pas les pixels.

Il apprend par **Double DQN**, sans démonstrateur : mémoire de 40 000 transitions,
lots de 64, perte de Huber, Adam à 0,0007, actualisation 0,97 et réseau cible
synchronisé toutes les 500 mises à jour. L'exploration descend de 1 à 0,08 sur
120 000 interactions. Les couches Linear/ReLU, le backward et Adam sont ceux
de Mímir C++17. Le lanceur utilise un thread CPU et désactive les runtimes GPU.

Récompenses : étoile +1 + 0,12 × combo, étoile manquée −0,35, dégât de météorite
−2, météorite évitée +0,15, blocage par bouclier −0,1, bonus capturé +0,3,
et −0,002 par pas. La projection est ajoutée au moment de jouer : la politique
DQN et le réseau cible sont appris à partir des actions explorées et des
récompenses du jeu, sans cibles fournies par le planificateur.

Run réalisé : **180 000 interactions**, **44 873 mises à jour**, graine 7319,
environ **66,2 secondes** pour la boucle et ses évaluations sur cette machine.
La sélection utilise le score du réseau seul sur 40 parties de validation ;
le checkpoint retenu est celui de l'interaction 150 000.

Comparaison sur **200 graines de test communes**, différentes de la validation :

| Pilote | Étoiles attrapées | Secteurs terminés | Score moyen |
|---|---:|---:|---:|
| Réseau entraîné + projection | 93,9 % | 100 % | 477,94 |
| Réseau entraîné seul | 83,4 % | 94,5 % | 369,22 |
| Actions aléatoires | 19,9 % | 63 % | 33,37 |
| Réseau non entraîné | 16,3 % | 70,5 % | 26,05 |

Le pilote avec projection attrape 5 109 étoiles sur 5 442, évite 2 654 météorites
et bloque cinq autres impacts avec ses boucliers : **aucun dégât aux vies**.
Une partie perdue s'arrête tôt, donc les pilotes ne rencontrent pas toujours le
même nombre d'objets. Le score moyen et le taux de secteurs terminés complètent
les taux de capture. Ces résultats concernent ce jeu et cette liste de graines.
[Rapport détaillé local](artifacts/neon-catch-v2/evaluation.json).

## Reproduire et reprendre

```sh
# Un autre --out permet de conserver le modèle fourni.
./examples/arcade/run.sh --train --steps 180000 --seed 7319 --out /tmp/neon-run
./examples/arcade/run.sh --evaluate
./examples/arcade/run.sh --self-test
python3 examples/arcade/tests/verify_trained.py
```

La validation utilise 40 graines à partir de 1 000 000. Les graines
d'entraînement sont inférieures à 900 000. Le test utilise 200 graines à partir
de 2 000 000. Les résultats de test n'interviennent pas dans la sélection du
checkpoint. L'évaluation distingue le réseau seul du pilote avec projection.

Dans le dossier du run : `policy/` contient le checkpoint RawFolder sélectionné,
`selection.json` sa validation, `evaluation.json` les comparaisons finales et
`training.csv` la progression. `resume/step_…/` conserve les poids en ligne et
cible, Adam, le replay, les trois objets, les vies, les bonus et les RNG.
`latest.json` n'est publié qu'après une sauvegarde complète.

```sh
./examples/arcade/run.sh --train --resume --steps 200000 --seed 7319
```

`--steps` est le total visé. La sauvegarde a lieu toutes les 10 000 interactions
et à la fin : une interruption peut perdre les interactions depuis la dernière
sauvegarde. Les artefacts sont locaux, ignorés par Git. Le run refuse un
écrasement implicite. Les checkpoints v1 sont conservés dans leur ancien dossier
et sont **refusés par la v2**, dont les règles et les entrées ont changé.

## Vérifications et capture

Le test natif couvre les collisions, la dérive, les vies, les boucliers, les
combos, la reprise déterministe d'Adam/replay/RNG et le gel en évaluation. Pour la
réflexion, il vérifie les 39 transitions, la décomposition numérique des scores,
l'action gagnante et l'indépendance vis-à-vis du RNG futur. Le test Python
recharge le modèle dans un nouveau processus et rejoue le test tenu à part.

```sh
# Depuis une session graphique X11 :
python3 examples/arcade/tests/ui_smoke.py
./examples/arcade/run.sh --frames 180 --screenshot /tmp/neon-catch-v2.png
```

Le test UI envoie Tab/Espace/R uniquement à sa propre fenêtre, vérifie les
scores de réflexion exposés et enregistre une capture. Les contrôles visuels
utilisent les mêmes scores que l'argmax du pilote.
`MIMIR_ARCADE_BUILD_DIR` permet un autre dossier de compilation.

## Anticipation des coups

Catch et Rally comparent les suites sur trois coups (quatre en défi personnel)
avec leur physique visible et une estimation finale par le réseau Mímir.
Snake utilise quatre coups : il
projette les mouvements du corps, les collisions et la pomme visible, puis évalue
les positions avec son réseau. La projection s'arrête après cette pomme sans
consulter le générateur aléatoire ni révéler la suivante.

Échecs, Go et Dames comparent chaque coup légal à toutes les réponses adverses
légales (deux demi-coups), puis approfondissent sélectivement jusqu’à trois
demi-coups et évaluent le cas le plus défavorable avec le réseau.
Le profil humain peut ensuite ajuster cette estimation selon les réponses apprises.
Le contexte inclut les positions et les compteurs de partie des règles existantes.
Les simulations ne modifient ni la partie ni les poids ; seuls les coups réellement
joués alimentent l'apprentissage. L'exploration aléatoire reste active : une action
d'exploration peut donc différer de la meilleure projection affichée.

### Difficulté et adaptation tactique

Les plateaux cherchent les réponses adverses légales et approfondissent les quatre
propositions les mieux évaluées jusqu'à trois demi-coups. La recherche sélective
examine une continuation après la réponse jugée la plus dangereuse et, contre un
humain connu, après sa réponse la plus probable. Ce budget limité ne garantit pas
la découverte de toutes les combinaisons.

Le modèle de choix apprend les décisions humaines récentes et rejoue des exemples
plus anciens. Sa fiabilité est mesurée **avant** la mise à jour par le score de
Brier comparé à une distribution uniforme. La fiabilité et la concentration des
probabilités modulent l'adaptation ; toutes les réponses légales participent à
l'estimation personnelle. Le supplément d'exploitation est plafonné à 0,25 dans
l'échelle des valeurs du jeu. Il ne constitue pas une garantie contre les pièges.

En duel de plateau contre vous, l'exploration passe à 2 %. En auto-jeu, elle décroît
de 25 % vers 4 % avec les coups appris par chaque IA. Les profils sauvegardent la fiabilité ; les
anciens profils restent lisibles et commencent avec une fiabilité neutre.
Les défis Catch/Rally et Snake approfondissent leur anticipation à quatre coups ;
leur adaptation aux préférences humaines est aussi pondérée par la fiabilité.
Ces jeux de score apprennent à dépasser votre résultat ; ils n'ont pas d'adversaire
qui joue alternativement sur leur terrain, contrairement aux jeux de plateau.

## Pac-Man — labyrinthe et apprentissage live

```sh
./examples/arcade/run.sh --game pacman
# Jouer au clavier :
./examples/arcade/run.sh --game pacman --manual
# Reprendre le modèle et la partie :
./examples/arcade/run.sh --game pacman --resume-player
```

**F7** ou le bouton **F7 PACMAN** ouvre ce jeu dans la fenêtre de l'arcade.
Le labyrinthe de 15 × 15 et les graphismes sont créés pour cet exemple.
Ramassez toutes les pastilles pour gagner. Vous disposez de trois vies. Une
super-pastille rend les fantômes vulnérables pendant 30 pas ; un fantôme mangé
revient au centre et reste temporairement inactif. Les fantômes se déplacent un
pas sur deux et alternent poursuite et patrouille ; l'un vise devant vous.

Le jeu démarre neuf et en pause : **Espace** lance/arrête, **Tab** alterne clavier
et IA, les **flèches** préparent le prochain virage possible, **S** joue un pas,
**R** recommence en gardant les poids, **N** crée un nouveau modèle aléatoire et
**+ / −** règle la vitesse. Après une défaite ou une victoire, l'IA réessaie ; en
mode humain, utilisez R. La limite de 180 pas sans pastille ou 2 000 pas par essai
empêche une partie bloquée de tourner indéfiniment.

Le modèle natif Mímir `697 → 64 → 32 → 4` reçoit les murs, pastilles, fantômes,
position, direction, vies et compteurs. Il apprend par Double DQN, replay et Adam
sur les actions réellement exécutées (y compris vos commandes), sans joueur expert
ni poids préentraînés. Les quatre directions sont évaluées par une projection de
trois coups de la physique déterministe visible. L'exploration décroît de 80 % à
4 % en 25 000 pas. Récompenses : pastille +1, super-pastille +2, fantôme +5,
vie perdue −8, victoire +15, ainsi que de petits coûts de temps/mur et un signal de
progression vers les pastilles. Le modèle doit apprendre ; sa réussite n'est pas garantie.

Les sauvegardes restent séparées dans `artifacts/player-profiles/pacman-live` :
poids en ligne/cibles, optimiseur, replay, RNG et partie. Elles sont enregistrées
en fin d'essai et à la fermeture après un coup. `--player-profile DOSSIER` permet
un emplacement distinct ; `--resume-player` reprend explicitement en pause.

Validation : `python3 examples/arcade/tests/verify_boards.py` inclut les règles,
les gradients et la reprise déterministe de Pac-Man. Depuis une session X11,
`python3 examples/arcade/tests/pacman_ui_smoke.py` vérifie la fenêtre, F7, les
commandes, l'apprentissage, le reset et la reprise avec des profils temporaires.

## Locomotion autonome — apprendre à utiliser un squelette

```sh
./examples/arcade/run.sh --morph biped
./examples/arcade/run.sh --morph hexapod
./examples/arcade/run.sh --morph apode --resume-player
```

**F8 MARCHE** est un environnement d'apprentissage autonome. Le modèle Mímir
commande les moteurs articulaires et apprend par essais et erreurs à atteindre
une case rouge aléatoire en **45 secondes de simulation**, puis à s'y stabiliser
pendant 0,6 seconde. Le nouveau modèle commence aléatoire et apprend dès
l'ouverture ; sa capacité à marcher ou à atteindre la cible n'est pas garantie.

Il n'y a **aucun pilotage humain** dans ce jeu. Les touches de jambes, les flèches
et Tab sont ignorées ; `--manual` est refusé pour la locomotion. Les autres jeux
conservent leurs modes humains.

| Supervision | Effet |
| --- | --- |
| Espace | Suspendre / reprendre l'apprentissage |
| S | Une décision du modèle, avec physique et apprentissage |
| R | Nouvel essai et nouvelle cible, poids conservés |
| N | Nouveau modèle aléatoire, en pause |
| M / boutons de morphologie | Choisir le squelette |
| + / − | Vitesse de simulation et des essais |

### Squelettes et moteurs

| Morphologie | Pattes | Articulations motorisées |
| --- | ---: | ---: |
| Bipède (exemple Annotor par défaut) | 2 | 15 (bassin, cou, bras, mains, jambes et pieds) |
| Quadrupède | 4 | 8 |
| Apode | 0 | 7 articulations de colonne, 8 segments |
| Hexapode | 6 | 12 |
| Octopode | 8 | 16 |
| Décapode | 10 | 20 |
| Myriapode | 20 | 40 |

Les identifiants CLI sont `biped`, `quadruped`, `apode`, `hexapod`, `octopod`,
`decapod`, `myriapod`. `--game biped` et `--game locomotion` ouvrent aussi F8.

Le squelette reprend la structure Annotor : `name`, `points` avec `name`,
`parent`, `role`, `position`, et les éventuelles `edges`. Le bipède chargé par
défaut provient de `examples/personnage_exemple.json` : 20 points physiques,
19 os, 18 contraintes angulaires dont 15 moteurs. Le bassin, le torse, le cou,
la tête, les épaules, les coudes, les poignets, les mains, les hanches, les genoux,
les chevilles et les pieds sont présents.

```sh
./examples/arcade/run.sh --skeleton examples/personnage_exemple.json
./examples/arcade/run.sh --skeleton mon_annotation.json --skeleton-entity personnage_1
```

L'import lit `entities[].skeleton`. Plusieurs squelettes exigent une sélection
explicite par `--skeleton-entity`. `width` et `height` sont requis pour convertir
les coordonnées normalisées sans déformer le rapport largeur/hauteur. L'axe
vertical est inversé et la pose est mise à l'échelle dans le monde 2D ; le graphe
et ses proportions proviennent des points, pas d'une détection sur le JPG.

Les rôles explicites sont prioritaires ; en leur absence, les noms sont reconnus
comme dans Annotor (bassin, épaules, genoux, mains, pieds…).
Les rôles `support` définissent les pieds, `saisie` les mains, et `articulation
majeure` les pivots motorisés. Les jonctions `point` sont maintenues passivement.
Les points faciaux restent des métadonnées et ne deviennent pas des membres ou
moteurs. Les positions `null`, les marqueurs et les directions restent dans la
structure sauvegardée ; aucune oreille masquée n'est inventée. Un enfant physique
positionné dont le parent est absent ou non positionné est refusé. Les cycles,
noms dupliqués, coordonnées hors image et os nuls sont refusés.

Le JSON fourni contient une pose annotée approximative, pas des limites
biomécaniques mesurées. Les bornes et couples de simulation restent distincts,
dans `simulation` à l'export. Pour un squelette importé, les paramètres par défaut
sont des débattements mécaniques de ±0,95 rad autour de la pose annotée et un
couple maximal de 2 unités ; ils ne sont pas déduits anatomiquement de l'image.
Les jonctions non motorisées ont un débattement de 0,002 rad. Une extension Arcade
optionnelle du squelette permet de préciser les paramètres :

```json
"physics": {
  "height_m": 1.7,
  "joints": {
    "genou gauche": {"half_range": 0.8, "max_torque": 4.0},
    "épaule gauche": {"half_range": 1.2, "max_torque": 2.0}
  }
}
```

`half_range` est exprimé en radians autour de l'angle de référence annoté.
`physics.points` peut aussi définir `mass` et `radius` par nom de point. Les
formes procédurales gardent leurs propres paramètres physiques ; leur définition
exportée utilise aussi les champs Annotor, avec un bloc `simulation` séparé pour
les contraintes résolues. Le fichier d'annotation d'origine n'est pas réécrit.
Le chargement est limité à 64 nœuds et 40 contraintes angulaires.

Le modèle peut régler chaque moteur à couple négatif, nul ou positif, ou relâcher
tous les moteurs. Les réglages persistent jusqu'à la prochaine décision qui les
change. Les moteurs appliquent des efforts internes opposés aux os voisins.
Aucune action ne translate directement le corps ou les pieds, ne lève un membre,
ne pose un pied et ne choisit un groupe de marche préprogrammé. L'apode doit
également apprendre à coordonner ses articulations ; les ancrages et changements
de longueur commandés ont été supprimés.

Cette physique 2D utilise gravité, inertie, friction du sol et projection itérative
des contraintes de longueur et d'angle. Les contacts apparaissent lorsque les
membres touchent le sol. C'est une simulation arcade contrainte, pas un simulateur
biomécanique validé. Le solveur conserve une tolérance de 0,5 mm pour les longueurs et de 0,002 rad
pour les butées. Un calcul qui ne converge pas termine l'essai sur la dernière
pose valide.

### Apprentissage et reprise

Le réseau natif Mímir `448 → 64 → 32 → 121` apprend par Double DQN, replay et
Adam. Les observations comprennent les positions/vitesses des nœuds, angles,
vitesses articulaires, couples, limites, contacts, cible et temps. Le nombre
d'actions actives dépend du squelette : une relaxation globale et trois réglages
par articulation. Les sorties des moteurs absents sont masquées pour la décision,
l'exploration et la cible d'apprentissage. Le modèle apprend à anticiper les
récompenses futures via ses valeurs Q ; aucun contrôleur expert ne fournit de
marche ni de démonstrations.

Chaque morphologie et chaque définition de squelette conservent leur modèle et
leur replay. La signature inclut la structure, les proportions et les contraintes. Les nouveaux profils sont
isolés dans `artifacts/player-profiles/articulated-annotor-v3/<morphologie>/<signature>` (ou sous
`--player-profile`). Les anciens profils des pieds pilotés restent sur disque,
mais leurs actions et observations ne sont pas compatibles avec les moteurs
articulaires. Ils ne sont pas chargés par cette version.

`--resume-player` reprend explicitement en pause : squelette, nœuds, vitesses,
couples, cible, chrono, RNG, replay, poids et optimiseurs. Le squelette sauvegardé
doit correspondre aux longueurs, butées et moteurs du squelette courant. Les
sauvegardes ont lieu en fin d'essai et à la fermeture après une décision.

Validation : `python3 examples/arcade/tests/verify_boards.py` couvre les sept
squelettes, les contraintes sous couples aléatoires, l'absence de poussée externe
par les moteurs en l'air, les masques d'actions, les gradients et la reprise exacte.
`python3 examples/arcade/tests/locomotion_ui_smoke.py` vérifie la fenêtre,
l'apprentissage autonome, l'absence de pilotage au clavier et la reprise avec des
profils temporaires. Ces tests ne démontrent pas qu'un réseau entraîné a appris
une marche réussie.

Les tests Annotor incluent l'exemple fourni : noms et parents, bras et mains,
rapports de dimensions, rôles, positions nulles et directions conservées,
sélection d'entité, validation du graphe, gradients natifs et reprise exacte.
Le test de fenêtre vérifie aussi le bipède Annotor utilisé par défaut.

## Casse-brique — raquette, rebonds et apprentissage live

```sh
./examples/arcade/run.sh --game breakout
./examples/arcade/run.sh --game breakout --manual
```

**F9** ou le bouton **BRIQUES** ouvre ce jeu dans la même fenêtre. Il démarre
neuf et en pause. Le terrain contient cinq rangées de dix briques et trois vies.
La balle rebondit sur les murs, les briques restantes et la raquette ; une balle
perdue retire une vie et provoque un nouveau service. Détruire les 50 briques
gagne la partie. Le score d'une brique vaut de 10 à 50 points selon sa rangée.

- **Espace** : démarrer ou mettre en pause ; **S** : avancer d'un pas en pause.
- **Tab** : alterner joueur humain et IA ; **← / →** ou **A / D** : déplacer la
  raquette en mode humain. La souris peut aussi indiquer sa destination sur le terrain.
- **+ / −** : régler la vitesse de simulation.
- **R** : nouvelle partie avec les mêmes poids et expériences.
- **N** : nouveau modèle aléatoire et compteurs remis à zéro, en pause.

Le réseau natif Mímir `62 → 96 → 64 → 3` lit les 50 briques et 12 informations
sur la partie. Il estime les valeurs **gauche / attendre / droite**, avec deux
couches ReLU et une initialisation Xavier. Le Double DQN apprend des transitions
réellement jouées : replay de 8 192 expériences, lots de 32, perte de Huber et
Adam à 0,0007, actualisation 0,99. Les mises à jour commencent au pas 32 puis
s'effectuent tous les quatre pas ; la cible est copiée toutes les 100 mises à jour.
L'exploration diminue de 90 % à 5 % sur 50 000 pas.

Les récompenses valent +0,4 par brique, +0,12 par renvoi de raquette, −2 par vie
perdue et +5 pour la victoire, avec un coût de −0,0005 par pas. Un essai est borné
à 18 000 pas, ou 6 000 pas sans brique détruite. L'IA recommence automatiquement
après la fin d'un essai et conserve son apprentissage. Aucun contrôleur expert,
réseau externe ou poids préentraîné ne choisit ses mouvements. Le panneau affiche
les vraies mises à jour, les valeurs Q et la perte TD ; ces mesures ne garantissent
pas qu'un modèle débutant réussira à vider le terrain.

Vos commandes en mode humain alimentent aussi les transitions et le modèle
de choix personnel. Les actions de l'IA ne sont pas étiquetées comme vos actions.
Les profils des autres jeux restent séparés.

```sh
./examples/arcade/run.sh --game breakout --resume-player
./examples/arcade/run.sh --game breakout --resume-player --player-profile /tmp/mon-profil
```

La reprise est explicite et démarre en pause. Les snapshots de
`artifacts/player-profiles/breakout-live/` conservent les briques, la balle, la
raquette, les vies, les scores, les réseaux, Adam, le replay et les RNG.
Les sauvegardes sont publiées en fin d'essai et à la fermeture après un pas ;
deux générations sont retenues. Sans `--resume-player`, le modèle démarre neuf.
Changer de jeu conserve la partie en mémoire ; seul le jeu affiché avance.
Les options d'entraînement hors fenêtre sont refusées pour ce jeu.

```sh
python3 examples/arcade/tests/verify_breakout.py
python3 examples/arcade/tests/breakout_ui_smoke.py  # Session graphique X11
```

Le premier test couvre les collisions, les vies, les briques, les gradients
natifs et la reprise déterministe. Le second contrôle F9 et le bouton de menu,
les commandes humaines, les poids neufs, l'apprentissage visible, R, N et la
reprise dans une vraie fenêtre. Ses profils et captures restent temporaires.
