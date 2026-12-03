# Philosophie du framework

Expliquer pourquoi Mímir prend ces choix techniques, sans entrer dans les détails d'implémentation.

**Public concerné :** Toute personne qui veut comprendre l'ADN du projet en 30 secondes.

> **Prérequis**
>
> Rien. Cette page est volontairement très courte.

## Diagrammes d'explication

![Vue d'ensemble du framework](graphs/00_framework_overview.svg)

![Architecture en couches](graphs/01_layered_architecture.svg)

![Carte des composants](graphs/02_component_map.svg)

## Pourquoi ces choix ?

- Pourquoi C++ ? Pour garder le contrôle bas niveau, les performances et la portabilité du coeur.
- Pourquoi Lua ? Pour un scripting simple, lisible et stable autour du moteur.
- Pourquoi JavaScript ? Pour composer et prototyper des architectures objet avec `nn.Module`, puis les exécuter dans le moteur natif.
- Pourquoi JSON ? Pour des workflows reproductibles, inspectables et faciles à automatiser.
- Pourquoi CPU-first ? Pour rester previsible, portable et facile a debuguer avant toute acceleration.
- Pourquoi un Registry ? Pour centraliser les architectures et rendre les modeles decouvrables.
- Pourquoi un Planner ? Pour separer l'intention metier de l'execution effective.
- Pourquoi un Runtime independant ? Pour pouvoir changer la couche d'execution sans casser le modele.
- Pourquoi compiler le moteur et les modèles du registre ? Pour contrôler les opérations natives et leur intégration ; les prototypes JS sont validés lors de leur construction.

## Qui définit l’architecture ?

Les architectures du registre sont définies en C/C++ dans une classe dérivée de
`Model`. Les scripts et JSON sélectionnent, configurent et exécutent ces modèles.
JavaScript permet aussi de définir les couches et connexions dans `nn.Module`
ou `nn.Sequential` : `build()` transmet le graphe au constructeur natif validé
`ScriptedGraphModel`. Calculs, paramètres et gradients restent dans Mímir.

MPK transporte une description d’architecture sans les poids. Le format reste
expérimental ; son chargement dépend des opérateurs pris en charge. Le
[contrat des architectures](07-Devs/08-Architecture-Contract.md) précise les
voies de construction. Le [tutoriel JS et MPK](08-Tuto/18-Tuto-Architecture-JavaScript.md)
présente le parcours de prototypage.

## Étapes suivantes

- Consultez l'[index de la documentation](00-INDEX.md).
- Découvrez les [concepts essentiels](02-User-Guide/01-Core-Concepts.md).
- Étudiez la [vue d'ensemble du moteur](04-Architecture-Internals/01-Engine-Overview.md).
