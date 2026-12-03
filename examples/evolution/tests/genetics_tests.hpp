#pragma once
#include "../simulation.hpp"
namespace evolution {
inline void geneticsTests() {
    auto check=[](bool ok,const char* why){if(!ok)throw std::runtime_error(why);};
    auto config=nlohmann::json::parse(R"({"schema_version":1,"provenance":"synthetic unit-test fixture; not experimental calibration","transcripts":[
        {"id":"isoform1","strand":"+","exons":[[0,6],[14,20]],"cds":[0,12],"require_gt_ag":true,"evidence":"synthetic","trait_effects":[0.2,0,0,0]},
        {"id":"isoform2","strand":"+","exons":[[0,3],[14,20]],"cds":[0,9],"evidence":"synthetic"}]})");
    for(const char* issue:{"negative_rate","overlap","unknown_source"}){
        auto invalid=config;
        if(std::string(issue)=="negative_rate")invalid["transcripts"][0]["rna_decay"]=-1;
        if(std::string(issue)=="overlap")invalid["transcripts"][0]["exons"]={{0,6},{4,12}};
        if(std::string(issue)=="unknown_source")invalid["transcripts"][0]["bindings"]=nlohmann::json::array({{{"source","missing"},{"mode","activate"}}});
        bool refused=false;try{GeneRegulation::fromJson(invalid);}catch(const std::invalid_argument&){refused=true;}
        check(refused,"invalid regulatory annotation accepted");
    }
    for(int code:{1,2,11}){
        std::string dna=code==2?"ATATGATAA":code==11?"GTGGCTTAA":"TTGCTGTAA";
        auto codeConfig=nlohmann::json::parse(R"({"schema_version":1,"provenance":"synthetic code test","transcripts":[{"id":"test","evidence":"synthetic","strand":"+","exons":[[0,9]],"cds":[0,9]}]})");
        codeConfig["transcripts"][0]["genetic_code"]=code;
        auto codeProgram=GeneRegulation::fromJson(codeConfig);auto translated=codeProgram.splice(decode(dna),amino);
        check(translated->front().translatable&&translated->front().peptide==(code==2?"MW":code==11?"MA":"ML"),"NCBI genetic code and alternative initiation");
        if(code==11){
            World annotated;annotated.regulation=codeProgram;annotated.reset(dna);annotated.mutation=0;
            check(!annotated.foundingGenome.hasCodingCandidate(),"alternative-start fixture has no historical ATG ORF");
            for(int i=0;i<500;++i)annotated.step(.05);
            check(annotated.births>0,"annotated alternative initiation supports actual cell division");
        }
    }
    auto program=GeneRegulation::fromJson(config);
    auto genome=decode("ATGGCTGTCCCCAGTTATAA");
    auto transcripts=program.splice(genome,amino);
    check((*transcripts)[0].mrna=="AUGGCUUUAUAA"&&(*transcripts)[0].peptide=="MAL"&&(*transcripts)[0].translatable,"annotated exon splicing and translation");
    check((*transcripts)[1].peptide=="ML","alternative annotated isoform");
    auto validation=program.verifyProteins(*transcripts,{{"isoform1","MAL"},{"isoform2","ML"}});
    check(validation["records"].size()==2,"native protein reference verification");
    bool proteinMismatch=false;try{program.verifyProteins(*transcripts,{{"isoform1","MAF"},{"isoform2","ML"}});}catch(const std::invalid_argument&){proteinMismatch=true;}
    check(proteinMismatch,"native protein mismatch must reject generation");
    bool proteinMissing=false;try{program.verifyProteins(*transcripts,{{"isoform1","MAL"}});}catch(const std::invalid_argument&){proteinMissing=true;}
    check(proteinMissing,"native missing protein must reject generation");
    std::string reverse;for(auto it=genome.dna().rbegin();it!=genome.dna().rend();++it)reverse+=*it=='A'?'T':*it=='T'?'A':*it=='C'?'G':'C';
    program.rules.resize(1);program.rules[0].reverse=true;
    auto reverseTranscripts=program.splice(decode(reverse),amino);
    check(reverseTranscripts->front().mrna==transcripts->front().mrna,"negative strand exon order");
    program.rules[0].reverse=false;
    bool rejected=false;try{program.splice(decode("ATGGCTAACCCCAGTTATAA"),amino);}catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"reject incompatible annotated splice junction");
    check(!program.splice(decode("ATGGCTAACCCCAGTTATAA"),amino,false)->front().translatable,"splice mutation inhibits translation");
    auto open=program.initial(std::make_shared<const std::vector<SplicedTranscript>>(std::vector<SplicedTranscript>{transcripts->front()}));
    auto methylated=open,closed=open;methylated.genes[0].methylation=1;closed.genes[0].accessibility=0;
    std::array<float,4> effects{};
    for(int i=0;i<200;++i){effects=program.step(open,.05,1,1,0);program.step(methylated,.05,1,1,0);program.step(closed,.05,1,1,0);}
    check(open.genes[0].protein>0&&effects[0]>0,"transcription translation and trait coupling");
    check(methylated.genes[0].rna==0&&closed.genes[0].rna==0,"promoter methylation and closed chromatin inhibit transcription");
    program.rules[0].bindings={{"signal:stress",.5,2,false}};
    auto low=program.initial(open.transcripts),high=low;
    program.step(low,.1,0,1,0);program.step(high,.1,0,1,1);
    check(high.genes[0].rna>low.genes[0].rna,"Hill activator dose response");
    program.rules[0].bindings[0].repress=true;low=program.initial(open.transcripts);high=low;
    program.step(low,.1,0,1,0);program.step(high,.1,0,1,1);
    check(high.genes[0].rna<low.genes[0].rna,"Hill repressor dose response");
    program.rules[0].bindings.clear();program.rules[0].transcription=0;auto decay=program.initial(open.transcripts);decay.genes[0].rna=10;
    program.step(decay,.1,0,1,0);check(std::abs(decay.genes[0].rna-10*std::exp(-.01))<1e-10,"analytic RNA degradation");
    program.rules[0].demethylate=1;program.rules[0].transcription=1;auto demethylated=program.initial(open.transcripts);demethylated.genes[0].methylation=1;
    program.step(demethylated,.1,0,1,0);check(demethylated.genes[0].methylation<1&&demethylated.genes[0].rna>0,"demethylation restores transcription");
    World world;world.regulation=GeneRegulation::fromJson(config);world.reset(genome.dna());world.mutation=0;
    for(int i=0;i<40;++i)world.step(.05);
    check(world.cells.front().traits.growth>world.cells.front().baseTraits.growth,"annotated expression modifies actual cell traits");
    auto daughter=world.daughter(world.cells.front());
    check(daughter.genome.sequence==world.cells.front().genome.sequence,"shared immutable genome inheritance");
    check(daughter.geneState.genes[0].methylation==world.cells.front().geneState.genes[0].methylation&&daughter.geneState.genes[0].rna==world.cells.front().geneState.genes[0].rna,"cellular regulatory state inheritance");
    daughter.geneState.genes[0].methylation=1;check(world.cells.front().geneState.genes[0].methylation==0,"independent daughter epigenome");
    std::string longDNA="ATGGCTTAA"+std::string(1100000,'C');auto longGenome=decode(longDNA);
    check(longGenome.dna().size()==longDNA.size(),"more than 1 MiB complete sequence");
    auto shared=longGenome;check(shared.sequence==longGenome.sequence,"large genome storage sharing");
    std::cout<<"GENETICS_OK annotated_splicing isoforms reverse_strand junction_mutation methylation chromatin Hill decay inheritance large_bases="<<longDNA.size()<<'\n';
}
} // namespace evolution
