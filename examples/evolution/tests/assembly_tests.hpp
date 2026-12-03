#pragma once
#include "../simulation.hpp"
namespace evolution {
inline void assemblyTests(){
    auto check=[](bool ok,const char* why){if(!ok)throw std::runtime_error(why);};
    MolecularAssembly a;a.bloodEnabled=a.mammalianPlatelets=true;
    a.amount(ProteinRole::Actin)=2;a.amount(ProteinRole::Myosin)=2;a.amount(ProteinRole::Mucin)=2;
    a.amount(ProteinRole::AlphaGlobin)=2;a.amount(ProteinRole::BetaGlobin)=2;a.amount(ProteinRole::Fibrinogen)=2;
    const double mass=a.proteinMass();std::array<float,proteinRoleCount> none{};
    for(int i=0;i<400;++i)a.step(.05,none,1,1,1,0,1);
    check(a.sarcomeres>0&&a.mucinGel>0&&a.boundHemoglobin>0,"protein complexes form from compatible precursors");
    check(a.platelets>0&&a.megakaryocytes>0&&a.fibrin==0&&a.activatedPlatelets==0,"platelets produced without spontaneous coagulation");
    check(std::abs(a.proteinMass()+a.proteinDegraded-mass)<1e-8,"protein stoichiometry and degradation balance");
    auto injury=a;for(int i=0;i<400;++i)injury.step(.05,none,1,1,1,1,1);
    check(injury.fibrin>0&&injury.plateletPlug>0&&injury.bloodLost>0,"vascular injury triggers platelet plug and fibrin");
    auto depleted=a;depleted.platelets=depleted.activatedPlatelets=depleted.plateletPlug=0;depleted.megakaryocytes=0;
    for(int i=0;i<400;++i)depleted.step(.05,none,0,0,1,1,1);
    check(depleted.fibrin==0&&depleted.bloodLost>injury.bloodLost-a.bloodLost,"platelet depletion prevents effective sealing");
    MolecularAssembly beta;beta.bloodEnabled=true;beta.amount(ProteinRole::BetaGlobin)=1;
    beta.amount(ProteinRole::Actin)=1;for(int i=0;i<400;++i)beta.step(.05,none,1,1,1,0,1);
    check(beta.hemoglobin==0&&beta.boundHemoglobin==0&&beta.sarcomeres==0,"HBB alone is not hemoglobin or muscle");
    ReproductiveState male;male.plan=ReproductivePlan::Testicular;
    for(int i=0;i<400;++i)male.step(.05,1,0,1,1);
    check(male.sperm==0&&male.spermatocytes==0,"no embryonic spermatogenesis");
    for(int i=0;i<1000;++i)male.step(.05,1,200,1,1);
    check(male.sperm>0&&male.sertoli>0&&male.leydig>0,"postpubertal spermatogenesis and supporting cells");
    ReproductiveState female;female.plan=ReproductivePlan::Ovarian;
    for(int i=0;i<400;++i)female.step(.05,1,0,1,1);
    check(female.primaryOocytes>0&&female.secondaryOocytes==0,"primary oocytes before maturation");
    for(int i=0;i<1000;++i)female.step(.05,1,200,1,1);
    check(female.secondaryOocytes>0&&female.polarBodies>0&&female.granulosa>0&&female.sperm==0,"ovarian pathway and first polar bodies");
    World world;world.reset(exampleSequence(Organism::Cat));
    check(world.physiology.find(OrganId::SalivaryGlands),"salivary gland anatomical sites");
    if(world.physiology.reproduction.plan==ReproductivePlan::Ovarian)check(world.physiology.find(OrganId::Ovaries)&&world.physiology.find(OrganId::Uterus),"ovarian organ generation");
    else check(world.physiology.find(OrganId::Testes)&&world.physiology.find(OrganId::Epididymis),"testicular organ generation");
    World fish;fish.reset(exampleSequence(Organism::Loach));
    check(!fish.physiology.find(OrganId::Uterus)&&!fish.physiology.find(OrganId::Prostate)&&!fish.physiology.assembly.mammalianPlatelets,"fish use nucleated thrombocytes and appropriate reproductive organs");
    World bacterium;bacterium.reset(exampleSequence(Organism::Bacterium));
    check(!bacterium.physiology.assembly.bloodEnabled&&bacterium.physiology.reproduction.plan==ReproductivePlan::None,"no animal systems in bacteria");
    World slug;slug.reset(exampleSequence(Organism::Slug));std::vector<Cell> tissueCells;
    for(size_t i=0;i<slug.body.size();++i){Cell cell;cell.id=i+1;cell.organ=slug.body[i].organ;cell.tissue=slug.body[i].tissue;cell.genome=slug.foundingGenome;cell.traits=cell.baseTraits=slug.cells.front().traits;cell.energy=1;tissueCells.push_back(cell);}
    for(int i=0;i<100;++i)slug.physiology.step(.05f,tissueCells,slug.environment,1,slug.morphology,200);
    check(slug.physiology.assembly.mucinGel>0&&slug.physiology.assembly.amount(ProteinRole::Albumin)==0&&slug.physiology.assembly.amount(ProteinRole::Fibrinogen)==0,"slug mucus does not invent mammalian plasma proteins");
    std::cout<<"ASSEMBLY_OK stoichiometry protein_partners coagulation platelet_depletion germ_cells organ_profiles\n";
}
} // namespace evolution
