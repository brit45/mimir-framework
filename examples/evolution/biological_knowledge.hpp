#pragma once
#include <array>
#include <string_view>
namespace evolution {
enum class EvidenceLevel { EstablishedPrinciple, ReducedModel, LearnedHypothesis };
struct EvidenceRule {std::string_view name,scope,reference,implementation;EvidenceLevel level;};
inline constexpr std::array<EvidenceRule,10> biologicalKnowledge={{
    {"Actine et anneau de cytocinese","Cellules animales ; pas une regle pour tous les organismes","https://www.ncbi.nlm.nih.gov/books/NBK26831/","Actine : contraction, cout energetique, seuil de division et anneau visuel",EvidenceLevel::EstablishedPrinciple},
    {"Microtubules et filaments intermediaires","Principes du cytosquelette eucaryote","https://www.ncbi.nlm.nih.gov/books/NBK26862/","Transport, fuseau, polarite et rigidite : approximation a gros grains",EvidenceLevel::ReducedModel},
    {"Endocytose et exocytose","Trafic vesiculaire eucaryote","https://www.ncbi.nlm.nih.gov/books/NBK21045/","Stocks de vesicules, entree, sortie et consommation d'energie",EvidenceLevel::ReducedModel},
    {"Retroaction endocrine","Schema vertebre ; pas un modele clinique","https://openstax.org/books/anatomy-and-physiology-2e/pages/17-2-hormones","ODE normalisees insuline/glucagon, ADH et autres signaux",EvidenceLevel::ReducedModel},
    {"Mecanique epitheliale","Interactions, adhesion et proliferation","https://pubmed.ncbi.nlm.nih.gov/18082406/","Ressorts, adhesion, contraintes et croissance differentielle",EvidenceLevel::ReducedModel},
    {"Replis intestinaux","Modele mecanique experimental notamment chez le poulet","https://pmc.ncbi.nlm.nih.gov/articles/PMC4045245/","Principe mecanique non generalise comme loi universelle",EvidenceLevel::EstablishedPrinciple},
    {"Motifs intestinaux de la souris","La deformation musculaire ne determine pas le motif dans cette etude","https://pmc.ncbi.nlm.nih.gov/articles/PMC4760312/","Modele de motif distinct du flambage musculaire",EvidenceLevel::ReducedModel},
    {"Cortex murin naturellement lisse","Ne pas imposer une gyrification normale au modele souris","https://pmc.ncbi.nlm.nih.gov/articles/3926188/","Courbure pliee interdite pour le cortex du programme souris",EvidenceLevel::EstablishedPrinciple},
    {"Cnidaires diploblastiques","Pas de mesoderme ou d'organes de vertebre pour la meduse","https://openstax.org/books/biology-2e/pages/28-2-phylum-cnidaria","Lignages ectoderme/endoderme et structures simplifiees",EvidenceLevel::EstablishedPrinciple},
    {"Parametres inconnus proposes par IA","Hypothese numerique, aucune nouvelle connaissance biologique","","Mimir apprend un cout mecanique synthetique ; bornes exactes sur energie, oxygenation et objectif",EvidenceLevel::LearnedHypothesis}
}};
} // namespace evolution
