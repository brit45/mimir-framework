# Chromosomes, méiose et fécondation

## Import dans l'interface

Cliquer sur **Chromosomes** dans le champ 3D ou sur **Importer chromosomes** dans
l'onglet **Chromos.**. Saisir le chemin d'un JSON, charger, puis cliquer sur
**Générer** pour appliquer le découpage au contenu actuel de l'éditeur. Les erreurs
ne remplacent pas la configuration active. Le bouton **Paire supposée** permet de
revenir à l'hypothèse d'une paire identique. Le panneau affiche le nombre de copies
modélisées, les longueurs des deux homologues et la présence d'hypothèses.

```json
{
  "schema_version": 1,
  "species_tag": "synthetic_demo",
  "chromosomes": [
    {"id": "fragment", "begin": 0, "end": 9, "homologue": "ATGAAATAA"}
  ]
}
```

Les intervalles `[begin,end)` sont indexés à zéro dans la séquence ADN de l'éditeur.
Ils doivent être triés, couvrir **toute** la séquence sans trou ni chevauchement,
et porter des identifiants uniques. Le premier homologue provient de l'intervalle
ADN ; `homologue` fournit le second, de même longueur et en ATCG. En son absence,
la copie identique est une hypothèse explicitement marquée. Les homologues avec
indels, le phasage automatique, les chromosomes sexuels de tailles différentes
et les génomes d'organites ne sont pas modélisés ici.

La liste peut aussi être contenue dans `--genetic-config`, ou chargée par
`--chromosomes fichier.json`. L'exemple `genetics/chromosomes_demo.json` découpe
**la séquence générique fournie par défaut** en deux fragments : ce ne sont pas
des chromosomes d'une espèce réelle. Un CDS HBB isolé n'est ni un génome complet,
ni une preuve de caryotype humain ; le nombre affiché compte les fragments
modélisés, pas les chromosomes réels déduits par le programme.

```sh
./examples/evolution/run.sh \
  --chromosomes examples/evolution/genetics/chromosomes_demo.json \
  --panel chromosomes
```

## Transmission et expression

La mitose conserve un jeu diploïde partagé entre filles. Le stockage utilise des
segments immuables ; les croisements réutilisent des segments, sans recopier tout
le génome. Les mutations somatiques du moteur existant affectent l'homologue
exprimé par la séquence principale ; le second reste conservé. Ce traitement
n'est pas un modèle complet des mutations et réparations chromosomiques.

Lorsque deux homologues sont fournis, leurs descripteurs génomiques participent
aux traits Mímir, avec une moyenne de jeu. Les transcrits annotés sont traduits sur
les deux copies ; le nombre de copies sans rupture syntaxique module la production
protéique. Cela ne prédit pas la dominance, l'empreinte parentale, l'inactivation
chromosomique, la fonction d'un variant faux-sens ou sa pénétrance. La grammaire de
forme historique reste fictive. `--proteins` impose la correspondance des copies
traduites à la référence lorsqu'il est demandé.

## Méiose et gamètes

Une méiose prépare quatre chromatides par paire. Un croisement réciproque entre
deux chromatides non sœurs échange leurs segments à une position choisie ; les
paires sont réparties indépendamment. Les produits conservent le nombre de paires
et deux exemplaires de chaque allèle à chaque position dans l'ensemble de la
tétrade. La localisation des centromères et des points chauds est abstraite.

Le modèle testiculaire conserve quatre spermatozoïdes haploïdes représentatifs.
Le modèle ovarien conserve un ovocyte secondaire avec ses deux chromatides sœurs
par chromosome et un premier globule polaire. Le potentiel de ségrégation de
méiose II est préparé, mais son achèvement est différé à la fécondation. Les
populations physiologiques sont agrégées ; les objets gamètes sont des
représentants produits à intervalles de jeu, pas une numération réelle.
La réserve conserve au maximum 32 représentants par parent.

## Fécondation et nouveau développement

Deux parents distincts et des gamètes de types complémentaires sont nécessaires.
La compatibilité est un contrôle sur `species_tag`, les identifiants et les
longueurs des chromosomes, **pas** une prédiction des barrières reproductrices
réelles. Un gamète utilisé ne peut pas être réutilisé. La fécondation achève la
méiose II de l'ovocyte, conserve le second globule polaire et forme le jeu diploïde
du zygote avec un homologue de chaque parent.

Un second parent se charge avec `--mate` et, éventuellement, `--mate-config` ; il
se développe dans la même chronologie, sans être rendu dans le champ principal.
Les gamètes ne sont disponibles qu'après les conditions de maturation du jeu.
Dans **Assembl.**, **Féconder** prépare un zygote, puis **Voir zygote** commence
un nouveau développement cellulaire dans le champ principal. Les homologues
restent transmis aux cellules filles, avec les traits des deux parents. Les
références protéiques parentales ne sont plus imposées au nouvel organisme.

Exemple de deux individus synthétiques, avec la même séquence mais des profils
reproducteurs explicitement différents :

```sh
./examples/evolution/run.sh \
  --file examples/evolution/sequences/chat.fasta \
  --genetic-config examples/evolution/genetics/reproductive_ovarian.json \
  --mate examples/evolution/sequences/chat.fasta \
  --mate-config examples/evolution/genetics/reproductive_testicular.json \
  --warmup 300 --panel molecules
```

Le modèle ne simule pas le transport des gamètes dans les conduits, les interactions
zona pellucida/acrosome, les oscillations calciques, l'embryon dans un utérus ou la
reprogrammation épigénétique réelle. L'état diploïde est rétabli opérationnellement ;
aucune validation de fertilité ou de viabilité humaine n'est revendiquée.

Fondements : [crossing-over, NHGRI](https://www.genome.gov/genetics-glossary/Crossing-Over),
[méiose, NCBI](https://www.ncbi.nlm.nih.gov/books/NBK430708/) et
[ovocytes, NCBI](https://www.ncbi.nlm.nih.gov/books/NBK26842/).
