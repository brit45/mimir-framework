#pragma once
#include "../simulation.hpp"
namespace evolution {
inline void chromosomeTests(){
    auto check=[](bool ok,const char* message){if(!ok)throw std::runtime_error(message);};
    auto dna=std::make_shared<const std::string>("AAAACCCC");
    auto config=nlohmann::json::array({{{"id","chrA"},{"begin",0},{"end",4},{"homologue","TTTT"}},{{"id","chrB"},{"begin",4},{"end",8},{"homologue","GGGG"}}});
    auto diploid=DiploidGenome::fromSequence(dna,config,"synthetic");
    check(diploid->chromosomeCount()==4&&!diploid->assumedHomologues,"explicit homologues and diploid count");
    SexualReproduction first,second;first.configure(diploid,417);second.configure(diploid,417);
    auto products=first.meiosis(),repeated=second.meiosis();
    for(size_t chromosome=0;chromosome<2;++chromosome){
        for(size_t base=0;base<4;++base){size_t a=0,b=0;
            for(size_t i=0;i<4;++i){auto seq=products[i][chromosome].sequence();a+=seq[base]==(chromosome==0?'A':'C');b+=seq[base]==(chromosome==0?'T':'G');
                check(seq==repeated[i][chromosome].sequence(),"deterministic independent assortment and crossovers");}
            check(a==2&&b==2,"meiotic tetrad conserves both parental alleles twice");
        }
        size_t mixed=0;for(const auto& gamete:products){auto seq=gamete[chromosome].sequence();mixed+=seq.find_first_not_of(seq[0])!=std::string::npos;}
        check(mixed==2,"two nonsister chromatids exchange reciprocal segments");
    }
    first.produce(false);second.produce(true);
    check(first.gametes[0]->sisterChromatids.size()==2,"secondary oocyte retains sister chromatids before meiosis II");
    auto child=first.mateWith(second);
    check(child.genome->chromosomeCount()==4&&child.secondPolarBody.size()==2&&child.polyspermyBlocked,"fertilization restores diploidy and completes oocyte meiosis II");
    bool blocked=false;try{SexualReproduction::fertilize(*first.gametes[0],*second.gametes[1]);}catch(const std::invalid_argument&){blocked=true;}
    check(blocked,"consumed oocyte blocks polyspermy");
    auto incomplete=config;incomplete[1]["begin"]=5;bool rejected=false;
    try{DiploidGenome::fromSequence(dna,incomplete,"synthetic");}catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"chromosome gaps rejected");
    auto assumed=DiploidGenome::fromSequence(dna,nlohmann::json::array(),"synthetic");check(assumed->assumedHomologues,"unphased default explicitly marked as assumed");
    for(int i=0;i<20;++i)second.produce(true);
    check(second.gametes.size()<=32,"bounded representative gamete pool");
    World mother,father;
    auto annotations=nlohmann::json::parse(R"({"schema_version":1,"provenance":"synthetic chromosome test","species_tag":"synthetic","transcripts":[{"id":"gene","evidence":"synthetic","strand":"+","exons":[[0,9]],"cds":[0,9]}]})");
    annotations["chromosomes"]=nlohmann::json::array({{{"id","fragment"},{"begin",0},{"end",12},{"homologue","ATGAAATAACCC"}}});
    mother.regulation=GeneRegulation::fromJson(annotations);mother.reset("ATGGCTTAACCC");
    check(mother.cells.front().geneState.transcripts->front().alternatePeptide=="MK","explicit second allele participates in expression");
    annotations["chromosomes"][0]["homologue"]="ATGGGCTAAGGG";father.regulation=GeneRegulation::fromJson(annotations);father.reset("ATGTTTTAAGGG");
    mother.sexuality.produce(false);father.sexuality.produce(true);auto zygote=mother.sexuality.mateWith(father.sexuality);
    mother.startZygote(zygote);mother.mutation=0;
    check(mother.cells.size()==1&&mother.cells.front().chromosomes==zygote.genome,"zygote becomes a new simulated diploid founder cell");
    for(int i=0;i<500;++i)mother.step(.05f);
    check(mother.births>0,"zygote continues through actual mitosis");
    for(const auto& cell:mother.cells)check(cell.chromosomes==zygote.genome,"mitotic daughters inherit both homologues");
    const auto paternalBefore=mother.cells.front().chromosomes->haplotype(true);mother.mutation=1;
    auto mutant=mother.daughter(mother.cells.front());
    check(mutant.chromosomes->haplotype(true)==paternalBefore&&mutant.chromosomes->haplotype()!=mother.cells.front().chromosomes->haplotype(),"somatic mutation changes one homologue while retaining the other");
    check(mutant.geneState.transcripts->front().functionalAlleles>=1,"intact second allele remains expressed after somatic mutation");
    std::cout<<"CHROMOSOMES_OK homologues reciprocal_crossovers assortment diploidy polyspermy zygote_development\n";
}
} // namespace evolution
