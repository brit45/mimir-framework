# Moteur génétique : mécanismes et limites de validation

## Séquences longues

Les plafonds de 12 000 bases, de 1 Mio par fichier et de collage ont été supprimés.
Le FASTA reste mono-enregistrement ; plusieurs chromosomes ne sont pas concaténés
silencieusement. Les symboles acceptés restent ATCG ou AUCG, sans mélange T/U.
L'analyse traite toute la séquence. Aucun échantillonnage ni raccourcissement n'est effectué.

Les cellules partagent un stockage immuable contenant l'ADN, la première protéine
historique et les régions ORF candidates. Une mutation crée un nouveau stockage.
Sans mutation, une division ne copie ni ne redécode le génome. Les états régulateurs
restent propres à chaque cellule. Le rendu compare l'identité du stockage ; il ne
compare plus tout l'ADN à chaque image. Les descripteurs de composition utilisent
des compteurs entiers 64 bits, puis une normalisation.

Ce n'est pas un moteur illimité : parsing, normalisation, brin complémentaire,
éditeur, historique et export consomment de la mémoire. Le nombre d'ORF candidates
peut croître avec la longueur de la séquence. Une analyse complète ou une mutation
reste linéaire en longueur. L'éditeur et l'analyse sont synchrones. La validation
effectuée ici comprend une entrée de plus de 1 Mio ; elle ne démontre pas le
chargement interactif d'un génome humain de plusieurs milliards de bases.

## Annotations d'épissage

Charger un JSON avec `--genetic-config chemin.json`. L'exemple complet se trouve
dans [genetics/splicing_demo.json](genetics/splicing_demo.json), avec son FASTA
synthétique. `schema_version` vaut 1. `provenance` est obligatoire. Chaque élément
de `transcripts` possède :

| Champ | Signification |
|---|---|
| `id`, `evidence` | Identifiant unique et provenance/qualité des annotations et constantes ; aucune certification automatique |
| `strand` | `+` ou `-` |
| `exons` | Intervalles génomiques `[début, fin)`, indexés à zéro, triés par coordonnée croissante et sans chevauchement |
| `cds` | Intervalle `[début, fin)` dans l'ARN **épissé orienté 5′→3′**, comprenant le codon stop terminal |
| `require_gt_ag` | Vérifier les jonctions canoniques déclarées ; `false` accepte une annotation de jonction non canonique |

Le moteur assemble les exons annotés, puis inverse et complémente l'ensemble pour
le brin négatif. Les coordonnées du CDS ne sont donc pas des coordonnées génomiques.
La traduction utilise la table NCBI déclarée par `genetic_code` (1 par défaut ; 1, 2 et 11 disponibles). Un CDS sans codon d’initiation autorisé, sans
stop terminal ou avec un stop prématuré ne produit pas de protéine régulatrice.
Les erreurs de coordonnées et de cadre sont rejetées explicitement.

Plusieurs transcrits peuvent utiliser des exons du même locus pour représenter
des isoformes alternatives. Leurs taux d'expression sont spécifiés indépendamment.
Le moteur ne prédit pas le choix des exons ni la disponibilité du spliceosome.
La vérification GT–AG ne vérifie pas le site de branchement et ne suffit pas à
établir la validité d'un intron. Une mutation de jonction vérifiée rend le transcrit
non traduisible dans ce modèle ; elle ne ferme pas la fenêtre. Les transcrits sont
recalculés après substitution, sans perdre l'état régulateur de la cellule.

L'export `--genome-report` inclut les ARN épissés, peptides et leur statut de
traduction lorsque `--genetic-config` est présent. Sans annotations, les ORF
syntaxiques continuent d'alimenter le jeu historique ; aucun exon n'est inventé.

## Épigénétique et régulation

La régulation est intégrée aux cellules animales et bactériennes représentées.
Le cycle viral abstrait ne représente pas les cellules hôtes ; une configuration
régulatrice pour un profil viral est donc rejetée explicitement.

Chaque transcrit dispose de variables cellulaires : ARN, protéine, méthylation
moyenne de son promoteur et accessibilité moyenne de la chromatine. Les deux
dernières sont des paramètres annotés entre 0 et 1, **pas** une prédiction depuis
la séquence ni une carte de marques histoniques ou de CpG individuels.

Paramètres non négatifs, en unités normalisées du simulateur : `transcription`,
`rna_decay`, `translation`, `protein_decay`, `methylate_rate`, `demethylate_rate`.
`methylation` et `accessibility` donnent l'état initial. Un fichier d'annotations
peut fournir un état différent par transcrit. Aucune mesure réelle n'est incluse
dans l'exemple de démonstration.

Les éléments de `bindings` possèdent `source`, `mode` (`activate` ou `repress`),
`kd > 0` et `hill > 0`. `source` désigne l'`id` d'un autre transcrit, ou l'un des
signaux `signal:morphogen`, `signal:oxygen`, `signal:stress`. Ces trois raccords
aux variables du jeu sont des hypothèses de simulation, pas des associations
biologiques universelles. Les sources inconnues sont refusées.

Pour une concentration régulatrice x, l'activation est xⁿ/(Kdⁿ+xⁿ), la répression
Kdⁿ/(Kdⁿ+xⁿ). Le produit des occupations module la transcription. Le modèle est :

```
dm/dt = k_methylation × (1 − m) − k_demethylation × m
transcription_effective = transcription × accessibilite × (1 − m) × occupations
dARN/dt = transcription_effective − degradation_ARN × ARN
dProteine/dt = traduction × ARN − degradation_proteine × Proteine
```

Les occupations utilisent l'état précédent de tous les régulateurs : changer
l'ordre des transcrits ne change pas la causalité du réseau. La méthylation et
les équations de production/dégradation sont intégrées analytiquement à taux
constants sur chaque pas. Le couplage ARN/protéine utilise l'ARN au début du pas ;
le système complet reste une approximation temporelle. La fermeture de chromatine
est un état annoté, sans cinétique histonique détaillée.

Les cellules filles héritent des concentrations et des marques de leur mère,
dans une approximation à volumes proportionnellement divisés. Leurs états sont
ensuite indépendants. Le modèle ne reproduit pas la reprogrammation épigénétique
de la lignée germinale ni les erreurs stochastiques de maintenance.

`trait_effects` contient quatre valeurs entre −1 et 1 : croissance, adhésion,
mobilité, efficacité. Ces valeurs modulent les traits issus du graphe Mímir selon
la protéine normalisée p/(1+p). Ce raccord au jeu est explicite et hypothétique ;
il ne transforme pas une annotation de gène humain en anatomie humaine. Sans
`trait_effects`, le réseau évolue sans modifier ces quatre traits.

## Ce qui est validé

Les tests vérifient les séquences d'ARN et de peptides de constructions synthétiques,
les deux orientations, des isoformes alternatives, les erreurs de jonctions, la
répression par méthylation et fermeture de chromatine, l'activation et la répression
de Hill, la décroissance analytique, la déméthylation, l'héritage et le partage
d'un génome long. Ce sont des validations logicielles et des contrôles de cohérence.

Les mécanismes généraux s'appuient sur des connaissances documentées :

- [NCBI, From DNA to RNA](https://www.ncbi.nlm.nih.gov/books/NBK26887/) : assemblage des exons, spliceosome et complexité de l'épissage alternatif.
- [NHGRI, Epigenomics Fact Sheet](https://www.genome.gov/about-genomics/fact-sheets/Epigenomics-Fact-Sheet) : marques épigénétiques, expression et transmission.
- [NCBI, Methylation Pattern and the Control of Transcription](https://www.ncbi.nlm.nih.gov/books/NBK10038/) : méthylation de régions régulatrices et répression.
- [Gardner, Cantor et Collins, Nature (2000)](https://www.nature.com/articles/35002131) : exemple expérimental de réseau de répression mutuelle et modèle réduit de régulation. Cet article ne valide pas nos constantes ni le développement animal du jeu.

**Aucune calibration sur un organisme réel ni validation du développement humain
n'est revendiquée.** Il faudrait des annotations de référence, des mesures
d'expression et d'épigénétique adaptées aux types cellulaires et aux stades,
des paramètres mesurés, puis une comparaison à des données indépendantes.
Les poids anatomiques Mímir et la grammaire d'espèce restent ceux du jeu fictif.

## Import de références NCBI GFF3/FASTA

Le script Python standard `tools/import_ncbi.py` prépare les entrées du moteur
C++/Mímir ; il ne remplace pas le moteur par un modèle Python. Il utilise un FASTA
et un GFF3 locaux provenant de la même référence. Les coordonnées GFF3 sont
converties vers le format interne et les CDS sont projetés dans les exons épissés,
avec conservation des UTR quand des exons sont disponibles. Les phases des CDS
sont vérifiées dans l'ordre de traduction, sans retirer les fragments de codon
aux jonctions. Ces conventions suivent la
[documentation GFF3 NCBI](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/).

```sh
python3 examples/evolution/tools/import_ncbi.py \
  --fasta genome.fna --gff3 genomic.gff \
  --seqid NC_000001.11 --out-dir /tmp/reference-importee

./examples/evolution/run.sh \
  --file /tmp/reference-importee/sequence.fasta \
  --genetic-config /tmp/reference-importee/genetic-config.json
```

`NC_000001.11` n'est ici qu'un exemple d'identifiant : il doit exister exactement
avec cette version dans les deux fichiers. Le script sélectionne cet enregistrement
même dans un FASTA multiséquence ; il ne concatène pas les chromosomes. Il ne
prouve pas à lui seul que deux fichiers portant le même identifiant sont intacts.
Les fichiers doivent être décompressés. Le dossier de sortie doit être nouveau
ou vide, afin de ne pas réutiliser des sorties d'un ancien import après une erreur.

Le résultat comprend `sequence.fasta`, `genetic-config.json` et
`import-report.json`. Le rapport conserve les chemins d'entrée, les types de
features, une trace des annotations importées (lignes, sources, attributs,
coordonnées) et la liste des transcrits exclus avec leur raison. Un import sans
CDS compatible produit le rapport puis échoue explicitement.

La prise en charge est limitée aux CDS complets et aux tables NCBI 1, 2 et 11, avec leurs initiations autorisées. Les CDS partiels, pseudogènes, exceptions de traduction, codes
non pris en charge (y compris celui déclaré par une feature `region`), chevauchements et
modèles incompatibles sont signalés. Les références contenant des bases ambiguës
sur la séquence choisie sont refusées sans suppression de bases. Les CDS directs
sans mRNA peuvent être importés comme séquences codantes seules, sans prétendre
reconstituer des UTR absentes de l'annotation. Les ARN non codants ne sont pas
convertis en protéines ni en modèles de dynamique d'ARN fonctionnels.

**Aucune cinétique ou carte épigénétique n'est contenue dans cet import structurel.**
Les taux de transcription et traduction importés sont initialisés à zéro et les
effets sur les traits à zéro. Ils doivent être paramétrés à partir de mesures
appropriées ; aucune constante expérimentale n'est inventée. L'importer ne
transforme pas les données NCBI en simulation complète du développement humain.

L'exemple `genetics/splicing_demo.gff3` est une construction synthétique compatible
avec `splicing_demo.fasta`, pas un enregistrement RefSeq authentique. Tests :

```sh
python3 examples/evolution/tests/test_ncbi_import.py
```

## Codes génétiques et comparaison aux protéines de référence

La traduction annotée utilise les tables [NCBI 1, 2 et 11](https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi) : standard, mitochondries de vertébrés et bactéries/archées/plastes. Le code s’applique à chaque transcrit. L’import GFF3 transmet `transl_table` au moteur, y compris le code hérité de `region` ; des codes explicites contradictoires sont refusés. Le choix de table ne permet pas de déduire l’espèce ou l’anatomie du jeu.

Un codon d’initiation autorisé est traduit en méthionine au début du CDS. À l’intérieur, il conserve l’affectation de sa table. Les scans ORF généraux, sans annotation, restent au code standard et démarrent sur ATG ; ils ne sont pas convertis automatiquement en annotations d’organites. Les exceptions contextuelles, frameshifts et terminaisons mitochondriales incomplètes complétées par polyadénylation restent exclus ; la table 2 seule ne reproduit pas ces mécanismes.

L’option `--proteins protein.faa` de l’importeur compare chaque peptide calculé au FASTA de référence, par accession protéique exacte et version. Une référence absente ou une séquence différente exclut le transcrit de la configuration produite et figure dans le rapport. Un astérisque terminal du FASTA de référence est retiré pour la comparaison ; les résidus ambigus ne sont pas traités comme des jokers. Sans cette option, le rapport indique que la comparaison n’a pas été effectuée. Une identité de séquence valide la traduction de ce CDS contre cette référence, pas sa fonction ni le développement de l’organisme.

Exemple synthétique vérifiable de bout en bout (dossier de sortie nouveau ou vide) :

```sh
python3 examples/evolution/tools/import_ncbi.py \
  --fasta examples/evolution/genetics/splicing_demo.fasta \
  --gff3 examples/evolution/genetics/splicing_demo.gff3 \
  --proteins examples/evolution/genetics/splicing_demo.faa \
  --seqid synthetic_splicing_fixture_NOT_human_genome \
  --out-dir /tmp/ncbi-verifie

./examples/evolution/run.sh --file /tmp/ncbi-verifie/sequence.fasta \
  --genetic-config /tmp/ncbi-verifie/genetic-config.json \
  --genome-report /tmp/ncbi-traduction.json
```

Un transcrit annoté possédant une initiation autorisée peut fournir un potentiel codant aux cellules, même si le scan ORF historique ne trouve aucun ATG. Les traits Mímir et les cycles de division historiques restent des règles de jeu : les taux nuls de l’import structurel coupent la production du réseau régulateur annoté, pas toutes les fonctions cellulaires du jeu.

## Option `--proteins` dans le programme principal

`--proteins` est également reconnue par `run.sh` et le binaire C++. Elle nécessite `--genetic-config` : les annotations doivent identifier les transcrits et leurs accessions `protein_accession` (à défaut, l’`id` du transcrit sert d’identifiant exact). Le programme vérifie toutes les traductions avant de démarrer et à chaque nouvelle génération depuis l’éditeur. Une référence absente, un transcrit non traduisible ou une différence de séquence rejette le démarrage, avec un message précisant le transcrit. La simulation existante reste disponible si une nouvelle génération est refusée. Les mutations ultérieures ne sont pas obligées de reproduire la référence initiale.

Avec `--genome-report`, le JSON inclut `protein_validation`. L’importeur Python peut filtrer les transcrits incompatibles ; le programme principal, lui, exige que toute la configuration fournie corresponde aux références.

```sh
./examples/evolution/run.sh \
  --file examples/evolution/genetics/splicing_demo.fasta \
  --genetic-config examples/evolution/genetics/splicing_demo.json \
  --proteins examples/evolution/genetics/splicing_demo.faa
```
