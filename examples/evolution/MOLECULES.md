# Assemblages protéiques, sang et reproduction

## Nature du modèle

Il s'agit de réactions et de populations **agrégées en unités de jeu**, pas d'une
simulation atomique, d'un prédicteur de repliement ou d'une embryogenèse validée.
Les réactions consomment leurs précurseurs ; les complexes peuvent se dégrader.
La masse protéique normalisée est suivie, avec bilan des sources et pertes.
Les populations ne sont pas des numérations sanguines ou gamétiques cliniques.

En l'absence de transcrits annotés, les tissus actifs fournissent des protéines
selon des règles fictives. Avec des transcrits annotés, ces sources automatiques
sont désactivées : chaque transcrit peut déclarer `product_role` parmi `actin`,
`myosin`, `mucin`, `albumin`, `fibrinogen`, `alpha_globin`, `beta_globin`, ou `none`.
La production du réseau régulateur alimente alors le stock correspondant. Le rôle
est fourni par l'annotation ; il n'est pas deviné depuis quelques codons. Le lien
concentration intracellulaire → source de compartiment est réduit, sans transport
moléculaire individuel ni localisation subcellulaire détaillée.

HBB est annoté comme `beta_globin`. HBB seul ne fournit ni chaînes alpha, ni
myosine, ni mucines ; il ne construit donc pas à lui seul ces autres structures.

## Réactions représentées

- Actine → filament fin ; myosine → filament épais ; les deux précurseurs
  permettent un complexe de type sarcomère. Le modèle de contraction utilise sa
  disponibilité et la commande nerveuse. Il ne simule pas les cycles ATP/calcium
  et chaque tête de myosine individuellement.
- Deux unités de mucine → dimère → réseau hydraté. La disponibilité en eau
  intervient dans l'assemblage et une viscosité illustrative. Les glandes
  salivaires fournissent aussi une composante aqueuse. Ce réseau ne reproduit pas
  à lui seul toutes les propriétés de la salive réelle.
- Deux chaînes alpha + deux chaînes bêta → tétramère d'hémoglobine ; son chargement
  dans la population érythrocytaire module le transport d'oxygène du jeu.
- Albumine et fibrinogène restent des protéines du compartiment plasmatique.
  Le plasma est représenté comme une **partie du volume sanguin**, contenant eau,
  nutriments et protéines : ce n'est pas un polymère ni un compartiment à ajouter
  une seconde fois au volume sanguin. L'albumine module une rétention liquidienne
  réduite ; les coefficients ne sont pas des paramètres physiologiques mesurés.

Le sang comprend des populations d'hématies et de leucocytes. Chez les mammifères,
une population de mégacaryocytes produit des plaquettes, représentées comme des
fragments sans noyau. Le poisson utilise une production de thrombocytes nucléés,
sans mégacaryocytes mammaliens. Limace, méduse, bactérie et virus ne reçoivent pas
ce système sanguin de vertébré.

Une lésion du compartiment vasculaire active les plaquettes/thrombocytes, forme
un bouchon et permet une conversion fibrinogène → fibrine. Le colmatage réduit la
perte de volume sanguin. Aucune fibrine n'est produite spontanément dans ce
modèle en l'absence de lésion. La cascade complète de coagulation, les plaquettes
individuelles et les pathologies thrombotiques ne sont pas simulées.

Dans la vue Fluides, les éléments figurés sont des représentants visuels de ces
populations, avec des tailles illustratives. Les filaments musculaires apparaissent
à l'intérieur des cellules musculaires de la vue Microscope lorsque les complexes
sont disponibles. Les assemblages de mucines et fibrine ont une représentation
schématique dans la vue Fluides, pas une résolution moléculaire réelle.

## Organes reproducteurs et cellules spécialisées

Les profils ovariens et testiculaires utilisent des sites anatomiques distincts :
ovaires/oviductes, ou testicules/conduits déférents ; les profils mammaliens ajoutent
les structures représentées correspondantes (utérus/vagin, ou épididyme/prostate,
ainsi que structures externes). Les glandes accessoires varient avec le profil :
les vésicules séminales ne sont pas ajoutées au chat ou au dauphin. Ce registre
reste partiel et ne prétend pas décrire toute l'anatomie de chaque espèce.

Les populations incluent cellules germinales, spermatocytes, spermatides,
spermatozoïdes, cellules de Sertoli/Leydig, ovocytes primaires/secondaires,
premiers globules polaires et cellules de granulosa/thèque. La production
postpubertaire dépend d'une maturation et d'un axe FSH/LH simplifiés. Les temps
sont des temps de jeu. Les ovocytes secondaires restent dans un état de méiose II
inachevée avant l'activation lors de la fécondation du modèle chromosomique.

Par défaut, le programme anatomique de jeu choisit un profil ovarien ou testiculaire
selon un bit de la graine génomique. **Ce n'est pas une détermination biologique du
sexe à partir de l'ADN**, de SRY ou de chromosomes sexuels. On peut fournir
`reproductive_profile: "ovarian"`, `"testicular"` ou `"undifferentiated"` dans la
configuration génétique. La limace utilise un profil hermaphrodite réduit ; la
méduse un compartiment gonadique simple. Les profils invertébrés ne reçoivent pas
les organes accessoires mammaliens. L'axe hormonal représenté n'est pas un modèle
endocrinien comparatif validé.

```sh
./examples/evolution/run.sh --file examples/evolution/sequences/chat.fasta \
  --genetic-config examples/evolution/genetics/reproductive_ovarian.json \
  --warmup 300 --panel molecules --view fluids
```

L'onglet **Assembl.** présente stocks, complexes et populations. **Lésion vasculaire**
permet de vérifier la réponse au dommage. Les tests contrôlent le bilan de matière,
l'absence d'assemblage sans partenaires, la coagulation et la déplétion plaquettaire,
ainsi que les étapes de maturation et les profils anatomiques.

## Sources et limites scientifiques

- [Actine, myosine et mouvement cellulaire, NCBI](https://www.ncbi.nlm.nih.gov/books/NBK9961/) : fondement de l'interaction des filaments, pas validation de nos coefficients.
- [Ridley et al., assemblage de MUC5B, 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4047408/) : organisation de mucines gélifiantes. Notre modèle ne reproduit ni leurs domaines ni leurs interactions ioniques.
- [Blood and the cells it contains, NCBI](https://www.ncbi.nlm.nih.gov/sites/books/NBK2263/) et [coagulation, NHLBI](https://www.nhlbi.nih.gov/health/clotting-disorders/how-blood-clots) : composants sanguins et rôle du bouchon plaquettaire/fibrine.
- [Endocrinology of the Testis and Spermatogenesis, NCBI](https://www.ncbi.nlm.nih.gov/sites/books/NBK279031/) : étapes et cellules de soutien.
- [Eggs, NCBI](https://www.ncbi.nlm.nih.gov/books/NBK26842/) : maturation et globules polaires.
- [Comparative morphology of cetacean prostates](https://anatomypubs.onlinelibrary.wiley.com/doi/full/10.1002/ar.24285) : différences de glandes accessoires.

Ces sources étayent les distinctions biologiques générales ; elles ne démontrent
pas la viabilité d'un organisme généré par le jeu.
