# Annoter l’espèce, la locomotion et l’anatomie d’un personnage

Ce tutoriel montre comment compléter une annotation d’image dans
[l’atelier Annotor](../../annotator/README.md). Pour l’installation et la
navigation de l’atelier, suivre d’abord son guide.

## Renseigner les caractéristiques

1. Ouvrir une image et le panneau **Identification**.
2. Dans **Espèce**, nommer l’espèce si elle est reconnaissable. Pour un être
   mythologique ou fantastique, utiliser son nom précis si les indices visibles
   le permettent ; sinon, laisser le champ vide.
3. Dans **Catégorie de locomotion ou appui**, décrire la morphologie ou l’appui
   observable : bipède, quadrupède, plantigrade, digitigrade, ongligrade,
   nageoire, ailes ou combinaison pertinente. Ne pas déduire une locomotion
   invisible à partir d’une pose ambiguë.
4. Dans **Description anatomique visible**, nommer clairement les parties
   corporelles visibles et leurs caractéristiques. Une description explicite
   est permise ; ne pas inventer les détails cachés, hors champ ou ambigus.
5. Vérifier les suggestions automatiques et sauvegarder l’annotation.

Ces champs facultatifs sont enregistrés séparément de l’identité reconnue dans
`identity` et des valeurs `stance` associées aux points d’un squelette :

```json
{
  "character": {
    "species": "centaure",
    "locomotion_category": "quadrupède, ongligrade",
    "anatomy": "Torse humain relié à un corps équin ; quatre membres terminés par des sabots."
  }
}
```

Il s’agit d’un exemple de structure. N’attribuer l’espèce, la catégorie et les
détails anatomiques qu’après vérification de l’image. Une valeur inconnue peut
rester vide ; les autres champs d’annotation ne sont pas remplacés.
