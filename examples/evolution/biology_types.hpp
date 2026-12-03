#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>

namespace evolution {
enum class Organism { Generic, Mouse, Cat, Dolphin, Loach, Slug, Jellyfish, Bacterium, Virus, Human, Count };
constexpr size_t organismCount=static_cast<size_t>(Organism::Count);
inline const char* organismKey(Organism o) {
    static constexpr const char* names[]={"generic","mouse","cat","dolphin","loach","slug","jellyfish","bacterium","virus","human"};
    return names[static_cast<size_t>(o)];
}
inline const char* organismName(Organism o) {
    static constexpr const char* names[]={"Generique","Souris","Chat","Dauphin","Loche (poisson)","Limace","Meduse","Bacterie","Virus","Humain"};
    return names[static_cast<size_t>(o)];
}
inline bool vertebrate(Organism o){return o<=Organism::Loach||o==Organism::Human;}
inline bool animal(Organism o){return o<Organism::Bacterium||o==Organism::Human;}
inline bool humanReferenceSpeciesTag(const std::string& tag){return tag=="human"||tag=="Homo sapiens"||tag=="Homo_sapiens";}
inline bool upright(Organism o){return o==Organism::Generic||o==Organism::Human;}
struct Morphology {float length,width,head,limb,tail,texture;};
enum class Tissue { Stem, Skin, Muscle, Digestive, Neural, Bone, Connective, Vascular, Cardiac, Pulmonary, Gill, Mesoglea, Microbial, Hepatic, Renal, Pancreatic, Endocrine, Immune, Reproductive, Sensory, Count };
constexpr size_t tissueCount=static_cast<size_t>(Tissue::Count);
inline const char* tissueName(Tissue t) {
    switch(t) {
        case Tissue::Skin:return "Epiderme protecteur";
        case Tissue::Muscle:return "Tissu musculaire";
        case Tissue::Digestive:return "Tube digestif";
        case Tissue::Neural:return "Tissu nerveux";
        case Tissue::Bone:return "Tissu osseux / squelette";
        case Tissue::Connective:return "Tissu conjonctif";
        case Tissue::Vascular:return "Tissu vasculaire";
        case Tissue::Cardiac:return "Tissu cardiaque";
        case Tissue::Pulmonary:return "Tissu pulmonaire";
        case Tissue::Gill:return "Tissu branchial";
        case Tissue::Mesoglea:return "Mesoglee (support gelatineux)";
        case Tissue::Microbial:return "Cellule procaryote sans noyau";
        case Tissue::Hepatic:return "Tissu hepatique";
        case Tissue::Renal:return "Tissu renal / urinaire";
        case Tissue::Pancreatic:return "Tissu pancreatique";
        case Tissue::Endocrine:return "Tissu endocrine";
        case Tissue::Immune:return "Tissu immunitaire";
        case Tissue::Reproductive:return "Tissu reproducteur";
        case Tissue::Sensory:return "Tissu sensoriel";
        default:return "Cellule souche / progenitrice";
    }
}
enum class Lineage { Any, Ectoderm, Mesoderm, Endoderm };
enum class Potency { Totipotent, Pluripotent, Multipotent, Differentiated };
inline const char* potencyName(Potency p) {
    switch(p){case Potency::Totipotent:return "Totipotente";case Potency::Pluripotent:return "Pluripotente";case Potency::Multipotent:return "Multipotente";default:return "Differenciee";}
}
inline Lineage lineageOf(Tissue t) {
    switch(t){
        case Tissue::Skin:case Tissue::Neural:case Tissue::Sensory:return Lineage::Ectoderm;
        case Tissue::Digestive:case Tissue::Hepatic:case Tissue::Pancreatic:case Tissue::Pulmonary:case Tissue::Gill:return Lineage::Endoderm;
        case Tissue::Stem:return Lineage::Any;
        default:return Lineage::Mesoderm;
    }
}
enum class OrganId { None, Brain, SpinalCord, NerveNet, Heart, Lungs, Gills, Liver, Pancreas, Stomach, Intestine, Kidneys, Bladder, Pituitary, Thyroid, Adrenals, Gonads, Skin, Muscles, Skeleton, Marrow, StemNiche, Connective, Spleen, Eyes, Ears, Mesoglea, Vessels, SalivaryGlands, Ovaries, Testes, Oviducts, Uterus, Vagina, Epididymis, VasDeferens, Prostate, SeminalVesicles, ExternalGenitalia, ReproductiveDucts, Count };
constexpr size_t organCount=static_cast<size_t>(OrganId::Count);
inline const char* organName(OrganId id) {
    static constexpr const char* names[]={"Aucun","Cerveau / ganglions","Moelle epiniere","Reseau nerveux","Coeur","Poumons","Branchies","Foie / glande digestive","Pancreas","Estomac / cavite digestive","Intestin","Reins / nephridies","Vessie","Hypophyse","Thyroide","Surrenales","Gonades","Peau","Muscles","Squelette","Moelle osseuse","Niches souches","Matrice conjonctive","Rate / immunite","Yeux","Oreille interne","Mesoglee","Vaisseaux","Glandes salivaires","Ovaires","Testicules","Oviductes","Uterus","Vagin","Epididymes","Canaux deferents","Prostate","Vesicules seminales","Structures genitales externes","Conduits reproducteurs"};
    return names[static_cast<size_t>(id)];
}
enum class HormoneId { Growth, Insulin, Glucagon, Adrenaline, Cortisol, Thyroid, ADH, Sex, Morphogen, FSH, LH, Estrogen, Progesterone, Testosterone, Count };
constexpr size_t hormoneCount=static_cast<size_t>(HormoneId::Count);
inline const char* hormoneName(HormoneId id) {
    static constexpr const char* names[]={"Croissance","Insuline","Glucagon","Adrenaline","Cortisol","Thyroide","ADH","Signal gonadique","Morphogene","FSH","LH","Oestrogenes","Progesterone","Testosterone"};return names[static_cast<size_t>(id)];
}
enum class FluidId { Blood, Interstitial, Lymph, CSF, Digestive, Urine, Hemolymph, Plasma, Saliva, Count };
constexpr size_t fluidCount=static_cast<size_t>(FluidId::Count);
inline const char* fluidName(FluidId id) {
    static constexpr const char* names[]={"Sang","Interstitiel","Lymphe","Liquide cerebrospinal","Sucs digestifs","Urine","Hemolymphe","Plasma","Salive / secretion muqueuse"};return names[static_cast<size_t>(id)];
}
enum class ProteinRole { None, Actin, Myosin, Mucin, Albumin, Fibrinogen, AlphaGlobin, BetaGlobin, Count };
constexpr size_t proteinRoleCount=static_cast<size_t>(ProteinRole::Count);
inline const char* proteinRoleName(ProteinRole role){static constexpr const char* names[]={"none","actin","myosin","mucin","albumin","fibrinogen","alpha_globin","beta_globin"};return names[static_cast<size_t>(role)];}
inline ProteinRole proteinRole(const std::string& name){
    const std::array<std::string,proteinRoleCount> names={"none","actin","myosin","mucin","albumin","fibrinogen","alpha_globin","beta_globin"};
    for(size_t i=0;i<names.size();++i)if(names[i]==name)return static_cast<ProteinRole>(i);
    throw std::invalid_argument("Role proteique inconnu : "+name);
}
enum class ReproductivePlan { None, Undifferentiated, Ovarian, Testicular, Hermaphrodite, Gonadal };
inline const char* reproductiveName(ReproductivePlan p){switch(p){case ReproductivePlan::Ovarian:return "Ovarien";case ReproductivePlan::Testicular:return "Testiculaire";case ReproductivePlan::Hermaphrodite:return "Hermaphrodite";case ReproductivePlan::Gonadal:return "Gonadique simple";case ReproductivePlan::Undifferentiated:return "Gonade indifferenciee";default:return "Absent";}}
} // namespace evolution
