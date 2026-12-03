#pragma once
#include "Model.hpp"
#include "biology_types.hpp"
#include "physiology.hpp"
#include "tissue_mechanics.hpp"
#include "cell_reasoner.hpp"
#include "gene_regulation.hpp"
#include "chromosomal_reproduction.hpp"
#include "gestational_lifecycle.hpp"
#include "entity_age.hpp"
#include "human_atlas.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <memory>
#include <random>
#include <sstream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace evolution {
constexpr size_t maxCells = 240, maxLiveCells = 480;
inline const std::string defaultDNA = "ATGGCTGCTGGTAAACCTTCTGAACTGCGTGGTTATGATGCTGCTGGTTAA";
inline std::string sequenceText(const std::string& text) {
    std::istringstream stream(text);std::string line,result;size_t records=0;
    while(std::getline(stream,line)) {
        auto first=line.find_first_not_of(" \t\r");if(first==std::string::npos)continue;
        if(line[first]=='>'){if(++records>1 || !result.empty())throw std::invalid_argument("FASTA : une seule sequence par fichier.");continue;}
        if(line[first]==';')continue;
        for(unsigned char c:line)if(!std::isspace(c)){
            if(c>127)throw std::invalid_argument("Sequence : caracteres ASCII ATCG ou AUCG uniquement.");
            result+=static_cast<char>(std::toupper(c));
        }
    }
    return result;
}
inline std::string readSequenceFile(const std::string& path) {
    std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("Fichier illisible : "+path);
    std::string content;char buffer[4096];
    while(f){f.read(buffer,sizeof(buffer));content.append(buffer,static_cast<size_t>(f.gcount()));
}
    if(f.bad())throw std::runtime_error("Erreur pendant la lecture du fichier.");
    return sequenceText(content);
}
inline uint32_t genomeSeed(const std::string& dna) {
    uint32_t seed=2166136261u;for(unsigned char c:dna){seed^=c;seed*=16777619u;}return seed;
}
struct ReadingRegion {size_t begin=0,end=0;unsigned frame=0;bool reverse=false,complete=false;};
struct GenomeSequence {
    std::string dna,protein;
    std::vector<ReadingRegion> regions;
};
struct Genome {
    std::shared_ptr<const GenomeSequence> sequence=std::make_shared<GenomeSequence>();
    const std::string& dna() const {return sequence->dna;}
    const std::string& protein() const {return sequence->protein;}
    const std::vector<ReadingRegion>& regions() const {return sequence->regions;}
    bool rna = false,additionalCodingCandidate=false;
    size_t start = std::string::npos, trailing = 0;
    std::array<float,8> features{};
    std::array<float,64> codons{},positionFeatures{};
    uint64_t translatedCandidates=0;
    uint32_t seed=0;
    bool hasCodingCandidate() const {return additionalCodingCandidate||!regions().empty();}
};
// Standard nuclear genetic code, indexed in U,C,A,G order at each position.
inline char amino(const std::string& codon) {return translateCodon(codon,1);}

inline Genome decode(const std::string& text) {
    Genome g;auto data=std::make_shared<GenomeSequence>();g.sequence=data;
    bool t=false,u=false;
    for (unsigned char c : sequenceText(text)) {
        if(std::isspace(c)) continue;
        c=static_cast<unsigned char>(std::toupper(c));
        if(std::string("ATCGU").find(c)==std::string::npos)
            throw std::invalid_argument("Base invalide a la position "+std::to_string(g.dna().size()+1)+" : "+static_cast<char>(c)+" (attendu : ATCG ou AUCG).");
        t |= c=='T'; u |= c=='U'; data->dna += c=='U' ? 'T' : c;
    }
    if(t && u) throw std::invalid_argument("Ne pas melanger T et U dans la meme sequence.");
    if(g.dna().size()<3) throw std::invalid_argument("Il faut au moins trois bases.");
    g.rna=u;
    // A coding DNA strand (5'->3'), not a template strand. First ATG starts the ORF.
    g.start=g.dna().find("ATG");
    if(g.start!=std::string::npos) {
        size_t pos=g.start;
        for(;pos+2<g.dna().size();pos+=3) {
            char a=amino(g.dna().substr(pos,3));
            if(a=='*') break;
            data->protein+=a;
        }
        g.trailing=(g.dna().size()-g.start)%3;
    }
    // All overlapping triplets and positional base composition include UTRs and
    // regions outside candidate ORFs. These descriptors are game inputs, not annotations.
    const std::string alphabet="ACGT";
    std::array<uint64_t,64> positionalCounts{},tripletCounts{};
    for(size_t i=0;i<g.dna().size();++i){size_t bin=std::min(size_t(15),i*16/g.dna().size());
        ++positionalCounts[bin*4+alphabet.find(g.dna()[i])];
    }
    for(size_t bin=0;bin<16;++bin){uint64_t total=0;for(size_t j=0;j<4;++j)total+=positionalCounts[bin*4+j];
        if(total)for(size_t j=0;j<4;++j)g.positionFeatures[bin*4+j]=static_cast<float>(static_cast<double>(positionalCounts[bin*4+j])/total);
    }
    std::string reverse;reverse.reserve(g.dna().size());
    for(auto it=g.dna().rbegin();it!=g.dna().rend();++it)reverse+=*it=='A'?'T':*it=='T'?'A':*it=='C'?'G':'C';
    std::array<double,6> composition{};uint64_t residues=0;size_t triplets=0;
    for(unsigned strand=0;strand<2;++strand){const auto& dna=strand?reverse:g.dna();
        for(size_t i=0;i+2<dna.size();++i){size_t code=alphabet.find(dna[i])*16+alphabet.find(dna[i+1])*4+alphabet.find(dna[i+2]);++tripletCounts[code];++triplets;}
        for(unsigned frame=0;frame<3;++frame){std::vector<size_t> starts;
            auto close=[&](size_t end,bool complete){
                for(size_t begin:starts)data->regions.push_back({strand?dna.size()-end:begin,strand?dna.size()-begin:end,frame,strand!=0,complete});
                starts.clear();
            };
            size_t pos=frame;
            for(;pos+2<dna.size();pos+=3){auto codon=dna.substr(pos,3);char aa=amino(codon);
                if(aa=='*'){close(pos,true);continue;}
                if(codon=="ATG")starts.push_back(pos);
                uint64_t weight=starts.size();residues+=weight;
                const std::array<std::string,6> groups={"AVILMFWY","STNQ","KRH","DE","GP","C"};
                for(size_t k=0;k<groups.size();++k)if(groups[k].find(aa)!=std::string::npos)composition[k]+=weight;
            }
            close(pos,false);
        }
    }
    if(triplets)for(size_t i=0;i<64;++i)g.codons[i]=static_cast<float>(static_cast<double>(tripletCounts[i])/triplets);
    g.translatedCandidates=residues;
    if(residues)for(size_t k=0;k<6;++k)g.features[k]=static_cast<float>(composition[k]/residues);
    g.features[6]=static_cast<float>(std::count(g.dna().begin(),g.dna().end(),'G')+std::count(g.dna().begin(),g.dna().end(),'C'))/g.dna().size();
    g.features[7]=std::min(1.f,static_cast<float>(residues)/40.f);
    g.seed=genomeSeed(g.dna());
    return g;
}
struct Traits { float growth, adhesion, movement, efficiency; };
class Expression {
    Model model;
public:
    // Hand-authored game rules evaluated by a native Mimir Linear -> Sigmoid graph.
    // These weights encode no experimentally validated genotype/phenotype relation.
    static constexpr float rules[4][9] = {
        { .2f,.3f,.6f,-.4f,.5f,.1f,.8f,.9f,-.8f },
        { .8f,.6f,-.2f,.2f,-.4f,1.2f,.3f,.2f,-.6f },
        { -.4f,.2f,.9f,.3f,1.f,-.4f,-.2f,.2f,-.5f },
        { .3f,.5f,.2f,.9f,-.2f,.3f,.6f,.7f,-.5f }
    };
    Expression() {
        model.push("genome/expression","Linear",36);
        auto& l=model.getMutableLayers().back();
        l.inputs={"__input__"}; l.output="traits_logits";
        l.in_features=8; l.out_features=4; l.use_bias=true;
        model.push("genome/traits","Sigmoid",0);
        model.getMutableLayers().back().inputs={"traits_logits"};
        model.getMutableLayers().back().output="x";
        model.allocateParams();
        float* w=model.getMutableLayers()[0].getWeights();
        for(size_t o=0;o<4;++o) {
            for(size_t i=0;i<8;++i) w[o*8+i]=rules[o][i];
            w[32+o]=rules[o][8];
        }
    }
    Traits operator()(const Genome& g) {
        auto y=model.forwardPass(std::vector<float>(g.features.begin(),g.features.end()),false);
        if(y.size()!=4 || !std::all_of(y.begin(),y.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Sortie Mimir invalide.");
        return {y[0],y[1],y[2],y[3]};
    }
};
// Artificial game grammar, NOT biological species inference. The first complete
// codon after the initiating ATG is an organizer. Unknown organizers -> generic.
inline const std::array<std::string,organismCount> organizerCodons={"GCT","AAA","AAC","AAG","AAT","ACA","ACC","ACG","ACT","AGC"};
inline std::string exampleSequence(Organism kind) {
    return "ATG"+organizerCodons[static_cast<size_t>(kind)]+"GCTGGTAAACCTTCTGAACTGCGTGGTTATGATGCTGCTGGTTAA";
}
struct DevelopmentResult {Organism kind;Morphology morphology;std::string organizer;};
class DevelopmentModel {
    Model model;
    static size_t codonIndex(const std::string& codon) {
        const std::string alphabet="ACGT";
        return alphabet.find(codon[0])*16+alphabet.find(codon[1])*4+alphabet.find(codon[2]);
    }
public:
    static constexpr size_t inputs=8+64+64+64,outputs=organismCount+6;
    DevelopmentModel() {
        model.push("development/genome","Linear",outputs*(inputs+1));
        auto& l=model.getMutableLayers().back();l.inputs={"__input__"};l.output="genome_logits";
        l.in_features=inputs;l.out_features=outputs;l.use_bias=true;
        model.push("development/decoded","Sigmoid",0);
        model.getMutableLayers().back().inputs={"genome_logits"};model.getMutableLayers().back().output="x";
        model.allocateParams();auto* w=model.getMutableLayers()[0].getWeights();
        std::fill(w,w+outputs*(inputs+1),0.f);
        constexpr float priors[organismCount][6]={
            {.5f,.5f,.5f,.5f,.5f,.5f},{.38f,.38f,.6f,.4f,.8f,.4f},
            {.65f,.55f,.65f,.75f,.65f,.7f},{.9f,.5f,.45f,.2f,.8f,.1f},
            {.85f,.2f,.3f,.15f,.5f,.2f},{.55f,.45f,.25f,.1f,.15f,.1f},
            {.5f,.8f,.5f,.85f,.1f,.1f},{.3f,.3f,.2f,.1f,.6f,.1f},{.2f,.2f,.2f,.1f,.1f,.1f},{.65f,.5f,.6f,.8f,.1f,.45f}};
        w[outputs*inputs]=1; // Generic fallback if no organizer is recognized.
        for(size_t kind=0;kind<organismCount;++kind){
            const auto index=8+64+codonIndex(organizerCodons[kind]);w[kind*inputs+index]=8;
            for(size_t o=0;o<6;++o)w[(organismCount+o)*inputs+index]=std::log(priors[kind][o]/(1-priors[kind][o]));
        }
        for(size_t o=0;o<6;++o){
            for(size_t j=0;j<8;++j)w[(organismCount+o)*inputs+j]=.25f*std::sin(static_cast<float>((o+1)*(j+2)));
            for(size_t j=0;j<64;++j)w[(organismCount+o)*inputs+8+j]=.1f*std::cos(static_cast<float>((o+2)*(j+1)));
            for(size_t j=0;j<64;++j)w[(organismCount+o)*inputs+136+j]=.025f*std::sin(static_cast<float>((o+1)*(j+1)));
        }
    }
    DevelopmentResult operator()(const Genome& g,std::optional<Organism> reference={}) {
        std::vector<float> input(g.features.begin(),g.features.end());input.resize(inputs,0);
        std::copy(g.codons.begin(),g.codons.end(),input.begin()+8);
        std::copy(g.positionFeatures.begin(),g.positionFeatures.end(),input.begin()+136);
        std::string organizer;
        if(g.start!=std::string::npos){
            if(g.start+5<g.dna().size()){organizer=g.dna().substr(g.start+3,3);input[72+codonIndex(organizer)]=1;}
        }
        if(reference){std::fill(input.begin()+72,input.begin()+136,0.f);input[72+codonIndex(organizerCodons[static_cast<size_t>(*reference)])]=1;}
        auto y=model.forwardPass(input,false);
        if(y.size()!=outputs || !std::all_of(y.begin(),y.end(),[](float x){return std::isfinite(x)&&x>0&&x<1;}))throw std::runtime_error("Decodage Mimir invalide.");
        auto kind=static_cast<Organism>(std::max_element(y.begin(),y.begin()+organismCount)-y.begin());
        return {kind,{y[organismCount],y[organismCount+1],y[organismCount+2],y[organismCount+3],y[organismCount+4],y[organismCount+5]},organizer};
    }
};
inline const char* phase(float p) {
    if(p<.38f) return "G1 - croissance";
    if(p<.62f) return "S - replication ADN";
    if(p<.72f) return "G2 - preparation";
    if(p<.79f) return "Prophase";
    if(p<.85f) return "Metaphase";
    if(p<.91f) return "Anaphase";
    if(p<.96f) return "Telophase";
    return "Cytocinese";
}
struct Environment {
    bool automatic=true;
    float nutrients=1,food=1,water=1,oxygen=1,light=.7f,temperature=37,targetTemperature=37;
    void step(float dt,size_t population) {
        if(automatic) {
            auto supply=[dt](float& value,float target){value+=(target-value)*std::min(1.f,dt*4);};
            supply(nutrients,1);supply(food,1);supply(water,1);supply(oxygen,1);supply(light,.7f);supply(temperature,targetTemperature);
        }
        const float use=dt*static_cast<float>(population)*.0003f;
        nutrients=std::max(0.f,nutrients-use);food=std::max(0.f,food-use);
        water=std::max(0.f,water-use*.7f);
    }
};
struct Cell {
    uint64_t id=0,parent=0;
    unsigned generation=0, mutations=0;
    size_t slot=0;
    float x=0,y=0,z=0,cycle=0,energy=1;
    int neighbours=0;
    OrganId organ=OrganId::None;
    Lineage lineage=Lineage::Any;
    Potency potency=Potency::Totipotent;
    float age=0,damage=0,oxygen=1,waste=0,vesicles=0,endocytosis=0,exocytosis=0;
    float actin=1,microtubules=1,intermediate=1,adhesions=1,collagen=1,elastin=1;
    float polarityX=1,polarityY=0,polarityZ=0,mechanicalStrain=0;
    Tissue tissue=Tissue::Stem;
    Genome genome;
    Traits traits{},baseTraits{};
    CellGeneState geneState;
    std::shared_ptr<const DiploidGenome> chromosomes;
    bool hasCodingPotential() const {
        return genome.hasCodingCandidate() || (geneState.transcripts && std::any_of(geneState.transcripts->begin(),geneState.transcripts->end(),[](const SplicedTranscript& transcript){return transcript.translatable;}));
    }
};
inline float cellRadius(const Cell& c) {return std::max(7.5f,24.f*std::pow(.7f,static_cast<float>(c.generation)));}
struct ViralParticle {
    uint64_t id=0,parent=0;unsigned generation=0,mutations=0;
    float x=0,y=0,z=0;Genome genome;
};
struct Site {float x,y,z;Tissue tissue;OrganId organ=OrganId::None;Lineage lineage=Lineage::Any;};
enum class PartRole { Trunk, Head, Limb, Ear, Tail, Fin };
struct AnatomyPart {float x,y,z,rx,ry,rz;PartRole role=PartRole::Trunk;};
enum class LifeState { Running, UserStopped, VitalFailure };
class World {
    Expression expression;
    DevelopmentModel development;
    std::mt19937 rng;
    uint64_t nextId=1;
    float adultAge=0;
    bool established=false;
    std::vector<Site> initialBody;
    std::vector<bool> growthVacancies;
    float nextGrowth=20,nextRenewal=90,growthScale=1,criticalDuration=0;
    size_t growthCursor=0;
    float nextCultureRelease=80;
    void updateLifecycle(float dt) {
        if(!established || !animal(kind))return;
        postEmbryonicAge+=dt;
        const float desired=1+(.18f+.12f*morphology.length)*(1-std::exp(-postEmbryonicAge/120));
        const float ratio=desired/growthScale;growthScale=desired;
        for(auto& site:body){site.x*=ratio;site.y*=ratio;site.z*=ratio;}
        for(auto& part:anatomy){part.x*=ratio;part.y*=ratio;part.z*=ratio;part.rx*=ratio;part.ry*=ratio;part.rz*=ratio;}
        if(postEmbryonicAge>=nextGrowth && body.size()<effectiveCellBudget() && physiology.health>.25f && !initialBody.empty()) {
            nextGrowth=postEmbryonicAge+15;
            for(size_t attempt=0;attempt<initialBody.size();++attempt){
                const size_t index=growthCursor++%initialBody.size();auto site=initialBody[index];
                if(site.tissue==Tissue::Stem)continue;
                float angle=static_cast<float>(body.size())*2.399963f;
                site.x=site.x*growthScale+std::cos(angle)*8;site.y=site.y*growthScale+std::sin(angle)*8;site.z=site.z*growthScale+std::sin(angle*.7f)*8;
                body.push_back(site);growthVacancies.push_back(true);mechanics.addSite(body.size()-1,site);++growthSites;break;
            }
        }
        physiology.refreshTargets(body);
        if(postEmbryonicAge>=nextRenewal){
            nextRenewal=postEmbryonicAge+30;
            auto oldest=cells.end();
            for(auto it=cells.begin();it!=cells.end();++it)if(it->potency==Potency::Differentiated && (it->tissue==Tissue::Skin || it->tissue==Tissue::Digestive || it->tissue==Tissue::Immune) && it->age>90 && (oldest==cells.end() || it->age>oldest->age))oldest=it;
            if(oldest!=cells.end()){oldest->damage=1;++naturalTurnovers;}
        }
    }
    void updateVitalSigns(float dt) {
        if(kind==Organism::Virus){vitality=0;return;}
        if(cells.empty()){lifeCourse.die(time);vitality=0;lifeState=LifeState::VitalFailure;for(auto& o:physiology.organs){o.activity=o.formation=0;}physiology.bloodFlow=physiology.neuralDrive=0;return;}
        float energy=0,oxygen=0;for(const auto& c:cells){energy+=std::min(1.f,c.energy);oxygen+=c.oxygen;}
        energy/=cells.size();oxygen/=cells.size();vitality=std::clamp(std::min(energy,oxygen),0.f,1.f);
        bool critical=energy<.04f || oxygen<.04f;
        if(established && vertebrate(kind) && physiology.find(OrganId::Heart)){vitality=std::min(vitality,physiology.activity(OrganId::Heart));critical |= physiology.activity(OrganId::Heart)<.02f;}
        criticalDuration=critical?criticalDuration+dt:0;
        if(criticalDuration>=8){lifeCourse.die(time);lifeState=LifeState::VitalFailure;vitality=0;physiology.bloodFlow=physiology.neuralDrive=0;}
    }

    void regulate(Cell& cell,float dt) {
        if(regulation.rules.empty())return;
        auto effects=regulation.step(cell.geneState,dt,physiology.hormone(HormoneId::Morphogen),cell.oxygen,cell.damage);
        cell.traits={std::clamp(cell.baseTraits.growth+effects[0],0.f,1.f),std::clamp(cell.baseTraits.adhesion+effects[1],0.f,1.f),
            std::clamp(cell.baseTraits.movement+effects[2],0.f,1.f),std::clamp(cell.baseTraits.efficiency+effects[3],0.f,1.f)};
    }
    float random() {return std::generate_canonical<float,24>(rng);}
    void buildSpecialized(const Traits&) {
        body.clear();anatomy.clear();appendagePairs=0;
        if(kind==Organism::Virus)return;
        if(kind==Organism::Bacterium){
            for(int y=0;y<8;++y)for(int x=0;x<8;++x)body.push_back({(x-3.5f)*22,(y-3.5f)*22,0,Tissue::Microbial});
            return;
        }
        auto add=[&](float x,float y,float z,float rx,float ry,float rz,PartRole role=PartRole::Trunk){anatomy.push_back({x,y,z,rx,ry,rz,role});};
        if(kind==Organism::Human){
            appendagePairs=2;
            add(0,-48,0,28,49,17);add(0,14,0,27,24,18);
            add(0,-99,0,9,15,9);add(0,-132,0,20,27,19,PartRole::Head);
            for(float side:{-1.f,1.f}){
                add(side*38,-54,0,10,31,10,PartRole::Limb);add(side*44,-1,1,8,28,8,PartRole::Limb);
                add(side*45,33,3,9,14,5,PartRole::Limb);
                add(side*16,62,0,13,39,13,PartRole::Limb);add(side*16,125,1,9,32,9,PartRole::Limb);
                add(side*16,158,9,10,8,20,PartRole::Limb);
                add(side*21,-133,0,3,9,6,PartRole::Ear);
            }
            for(auto& part:anatomy){float sx=.85f+.3f*morphology.width,sy=.85f+.3f*morphology.length,sz=.85f+.3f*morphology.head;
                part.x*=sx;part.rx*=sx;part.y*=sy;part.ry*=sy;part.z*=sz;part.rz*=sz;}
            std::vector<Site> candidates;
            for(const auto& part:anatomy){
                for(float t:{-.65f,0.f,.65f}){
                    float y=part.y+t*part.ry,radial=std::sqrt(1-t*t);
                    candidates.push_back({part.x,y,part.z,part.role==PartRole::Head?Tissue::Neural:Tissue::Bone});
                    for(int k=0;k<8;++k){float angle=k*6.2831853f/8;
                        float x=part.x+std::cos(angle)*part.rx*radial,z=part.z+std::sin(angle)*part.rz*radial;
                        candidates.push_back({x,y,z,part.role==PartRole::Head&&k<4?Tissue::Bone:Tissue::Skin});
                        if(k%2==0)candidates.push_back({part.x+(x-part.x)*.45f,y,part.z+(z-part.z)*.45f,part.role==PartRole::Head?Tissue::Neural:Tissue::Muscle});
                    }
                }
            }
            // Preserve the full height and all peripheral parts within the native cell budget.
            for(size_t i=0;i<std::min(maxCells,candidates.size());++i)body.push_back(candidates[i*candidates.size()/std::min(maxCells,candidates.size())]);
            std::stable_sort(body.begin(),body.end(),[](const Site& a,const Site& b){return a.x*a.x+a.y*a.y+a.z*a.z<b.x*b.x+b.y*b.y+b.z*b.z;});
            return;
        }
        if(kind==Organism::Mouse || kind==Organism::Cat) {
            appendagePairs=2;bool cat=kind==Organism::Cat;
            add(0,0,0,cat?48.f:40.f,cat?28.f:30.f,25);
            add(-45,-10,0,25,22,20);
            add(-65,-16,0,cat?25.f:20.f,cat?24.f:21.f,22,PartRole::Head);
            add(cat?-86.f:-82.f,-10,0,cat?15.f:10.f,10,13,PartRole::Head);
            for(float z:{-18.f,18.f}) {
                add(-36,cat?34.f:22.f,z,10,(cat?34.f:19.f)*(.8f+.4f*morphology.limb),10,PartRole::Limb);add(32,cat?34.f:22.f,z,12,cat?34.f:19.f,12,PartRole::Limb);
                add(-43,cat?65.f:40.f,z,16,8,11,PartRole::Limb);add(25,cat?65.f:40.f,z,17,8,12,PartRole::Limb);
                add(-62,-43,z,cat?8.f:18.f,cat?21.f:18.f,cat?9.f:18.f,PartRole::Ear);
            }
            for(int j=0;j<7;++j){float x=45+j*11.f;add(x,-std::sin(j*.4f)*(cat?26:10),0,10,cat?8.f:5.f,cat?8.f:5.f,PartRole::Tail);}
        }else if(kind==Organism::Dolphin) {
            add(0,0,0,82,26,27);add(-67,-3,0,32,25,25,PartRole::Head);add(-101,3,0,28,9,11,PartRole::Head);
            add(7,-29,0,20,22,7,PartRole::Fin);
            for(float z:{-1.f,1.f})add(-25,19,z*32,24,8,25,PartRole::Fin);
            add(82,0,0,30,12,13,PartRole::Tail);add(110,0,0,14,6,43,PartRole::Fin);
        }else if(kind==Organism::Loach) {
            add(0,0,0,95,18,18);add(-78,0,0,24,21,20,PartRole::Head);
            add(90,0,0,20,28,6,PartRole::Fin);add(0,-20,0,34,12,6,PartRole::Fin);
            for(float z:{-20.f,20.f})add(-45,12,z,20,6,14,PartRole::Fin);
        }else if(kind==Organism::Slug) {
            add(0,0,0,82,24,28);add(-60,-3,0,30,24,26,PartRole::Head);add(0,20,0,85,7,32);
            for(float z:{-12.f,12.f})for(int i=0;i<4;++i)add(-70-i*5,-20-i*9,z,7,9,7,PartRole::Ear);
        }else if(kind==Organism::Jellyfish) {
            // A radial bell, a central gastrovascular space and eight tentacles.
            for(int ring=0;ring<4;++ring) {
                float radius=ring*15.f;int n=ring?ring*8:1;
                for(int j=0;j<n;++j){float a=j*6.2831853f/n;
                    body.push_back({radius*std::cos(a),-std::sqrt(std::max(0.f,55*55-radius*radius))*.65f,radius*std::sin(a),ring==3?Tissue::Neural:Tissue::Mesoglea});}
            }
            body.push_back({0,-10,0,Tissue::Digestive});
            for(int k=0;k<8;++k)for(int j=0;j<6;++j){float a=k*6.2831853f/8,r=43+std::sin(j*.8f)*5;
                body.push_back({r*std::cos(a),-10+j*17.f,r*std::sin(a),j%2?Tissue::Muscle:Tissue::Skin});}
        }
        const float sx=.8f+.4f*morphology.length,sy=.8f+.4f*morphology.width,sz=.8f+.4f*morphology.head;
        for(auto& p:anatomy){
            if(p.role==PartRole::Tail){float tailScale=.6f+.6f*morphology.tail;p.x=45+(p.x-45)*tailScale;p.rx*=tailScale;}
            p.x*=sx;p.rx*=sx;p.y*=sy;p.ry*=sy;p.z*=sz;p.rz*=sz;
        }
        if(kind!=Organism::Jellyfish) {
            auto find=[&](float x,float y,float z)->const AnatomyPart* {
                const AnatomyPart* found=nullptr;
                for(const auto& p:anatomy)if((x-p.x)*(x-p.x)/(p.rx*p.rx)+(y-p.y)*(y-p.y)/(p.ry*p.ry)+(z-p.z)*(z-p.z)/(p.rz*p.rz)<=1)found=&p;
                return found;
            };
            for(int x=-132;x<=144;x+=12)for(int y=-72;y<=84;y+=12)for(int z=-48;z<=48;z+=12) {
                auto p=find(static_cast<float>(x),static_cast<float>(y),static_cast<float>(z));if(!p)continue;
                bool edge=!find(x+12,y,z)||!find(x-12,y,z)||!find(x,y+12,z)||!find(x,y-12,z)||!find(x,y,z+12)||!find(x,y,z-12);
                Tissue t=edge?Tissue::Skin:Tissue::Muscle;
                const bool head=p->role==PartRole::Head;
                if(vertebrate(kind) && ((std::abs(y)<6 && std::abs(z)<6) || (p->role==PartRole::Limb && std::abs(z-p->z)<7 && std::abs(x-p->x)<7) || (head && z>=0 && edge)))t=Tissue::Bone;
                else if(head && z<0 && !edge)t=Tissue::Neural;
                else if(kind==Organism::Loach && x<-60 && y==12)t=Tissue::Gill;
                else if(x==-24 && y==0 && z==-12)t=Tissue::Cardiac;
                else if(kind!=Organism::Loach && kind!=Organism::Slug && x==-12 && y==-12 && std::abs(z)==12)t=Tissue::Pulmonary;
                else if(std::abs(x)<48 && y==12 && z==0)t=Tissue::Digestive;
                else if(std::abs(x)<48 && y==0 && z==12)t=Tissue::Vascular;
                else if(!edge && z>0)t=Tissue::Connective;
                body.push_back({static_cast<float>(x),static_cast<float>(y),static_cast<float>(z),t});
            }
        }else for(auto& p:body){p.x*=sx;p.y*=sy;p.z*=sz;}
        if(body.size()>maxCells){
            auto candidates=std::move(body);body.clear();
            for(size_t i=0;i<maxCells;++i)body.push_back(candidates[i*candidates.size()/maxCells]);
        }
        std::stable_sort(body.begin(),body.end(),[](const Site& a,const Site& b){return a.x*a.x+a.y*a.y+a.z*a.z<b.x*b.x+b.y*b.y+b.z*b.z;});
        if(body.empty())throw std::runtime_error("Programme anatomique vide.");
    }
    void stepBacteria(float dt) {
        if(cells.size()==body.size() && time>=nextCultureRelease && environment.food>.2f && environment.water>.2f){
            cells.erase(cells.begin());++releasedCells;nextCultureRelease=time+20;
        }
        std::vector<Cell> next;std::vector<bool> occupied(body.size(),false);
        for(const auto& c:cells)occupied[c.slot]=true;
        for(auto c:cells) {
            regulate(c,dt);
            float supply=std::min(environment.food,environment.water)*std::clamp(1-std::abs(environment.temperature-environment.targetTemperature)/15,0.f,1.f);
            c.energy=std::clamp(c.energy+dt*(supply-.4f),0.f,1.5f);
            if(c.energy<=0 || c.damage>=.99f){occupied[c.slot]=false;++deaths;continue;}
            const auto& site=body[c.slot];c.x+=(site.x-c.x)*dt;c.y+=(site.y-c.y)*dt;c.z+=(site.z-c.z)*dt;
            auto free=std::find(occupied.begin(),occupied.end(),false);
            if(supply>.3f && c.hasCodingPotential() && free!=occupied.end())c.cycle+=dt*(.08f+c.traits.growth*.08f);
            if(c.cycle>=1 && free!=occupied.end()) {
                auto choice=reasoner.choose(c,body,occupied,cells,physiology,false);
                if(!choice.divide){next.push_back(std::move(c));continue;}
                free=occupied.begin()+static_cast<std::ptrdiff_t>(choice.slot);
                auto a=daughter(c),b=daughter(c);a.tissue=b.tissue=Tissue::Microbial;a.potency=b.potency=Potency::Differentiated;
                b.slot=static_cast<size_t>(free-occupied.begin());occupied[b.slot]=true;a.x-=choice.x*4;a.y-=choice.y*4;a.z-=choice.z*4;b.x+=choice.x*4;b.y+=choice.y*4;b.z+=choice.z*4;
                reasoner.commit(choice,c.id,a.id,b.id,time);
                next.push_back(std::move(a));next.push_back(std::move(b));++births;
            }else next.push_back(std::move(c));
        }
        cells=std::move(next);reasoner.observe(time,cells,body);
    }
    void stepVirus(float dt) {
        if(!hostAvailable || !hostsRemaining || particles.empty() || !foundingGenome.hasCodingCandidate())return;
        viralCycle+=dt*(.08f+morphology.length*.04f);
        if(viralCycle<1)return;
        viralCycle=0;--hostsRemaining;
        const auto parent=particles.front();
        for(int i=0;i<16 && particles.size()<65;++i){
            ViralParticle p=parent;p.id=nextId++;p.parent=parent.id;++p.generation;
            if(mutation>0){std::string sequence=p.genome.dna();
            for(char& base:sequence)if(random()<mutation){auto index=std::string("ATCG").find(base);base=std::string("ATCG")[(index+1+static_cast<size_t>(random()*3))%4];++p.mutations;++mutationEvents;}
            if(sequence!=p.genome.dna()){p.genome=decode(sequence);p.genome.rna=foundingGenome.rna;}}
            float a=static_cast<float>(particles.size())*2.399963f,r=12+static_cast<float>(particles.size())*.8f;
            p.x=std::cos(a)*r;p.y=std::sin(a)*r;p.z=std::sin(a*.7f)*24;
            particles.push_back(std::move(p));++births;
        }
    }
    void buildBody(const Genome& genome,const Traits& traits) {
        anatomy.clear();
        if(kind!=Organism::Generic){buildSpecialized(traits);return;}
        // Fictional developmental grammar: ordered bases select appendage pairs;
        // the Mimir expression controls width, length and head dimensions.
        uint32_t hash=2166136261u;
        for(char base:genome.dna()){hash^=static_cast<unsigned char>(base);hash*=16777619u;}
        appendagePairs=hash%3;
        const float width=34+traits.adhesion*24, height=60+traits.growth*45;
        const float head=25+traits.efficiency*15;
        auto inside=[&](float x,float y,float z) {
            bool torso=x*x/(width*width)+y*y/(height*height)+z*z/(30*30)<=1;
            bool brain=x*x/(head*head)+(y+height*.9f)*(y+height*.9f)/(head*head)+z*z/(head*head)<=1;
            bool limb=false;
            for(unsigned k=0;k<appendagePairs;++k) {
                float ly=-25+static_cast<float>(k)*60;
                limb |= (y-ly)*(y-ly)/225+z*z/225<1 && std::abs(x)<width+36 && std::abs(x)>width*.65f;
            }
            return torso || brain || limb;
        };
        body.clear();
        for(int row=-7;row<=6;++row)for(int col=-4;col<=4;++col)for(int depth=-1;depth<=1;++depth) {
            float x=col*18.f,y=row*18.f,z=depth*18.f;
            if(!inside(x,y,z))continue;
            bool edge=!inside(x+18,y,z)||!inside(x-18,y,z)||!inside(x,y+18,z)||!inside(x,y-18,z);
            bool bone=(std::abs(x)<9 && z>=0 && y>-65 && y<75) || (y<-height*.8f && z>=0 && edge);
            for(unsigned k=0;k<appendagePairs;++k)
                bone |= std::abs(y-(-25+static_cast<float>(k)*60))<9 && z==0 && std::abs(x)>width*.55f;
            Tissue tissue=Tissue::Muscle;
            if(bone)tissue=Tissue::Bone;
            else if(y<-height*.65f && std::abs(x)<25)tissue=Tissue::Neural;
            else if(x==-18 && y==-36 && z<=0)tissue=Tissue::Cardiac;
            else if(std::abs(x)==18 && y==-18 && z==0)tissue=Tissue::Pulmonary;
            else if(std::abs(x)<9 && z<0)tissue=Tissue::Digestive;
            else if(x==18 && z<0 && y>=0)tissue=Tissue::Vascular;
            else if(edge)tissue=Tissue::Skin;
            else if(z>0)tissue=Tissue::Connective;
            body.push_back({x,y,z,tissue});
        }
        std::stable_sort(body.begin(),body.end(),[](const Site& a,const Site& b){return a.x*a.x+a.y*a.y+a.z*a.z<b.x*b.x+b.y*b.y+b.z*b.z;});
        if(body.size()>maxCells)body.resize(maxCells);
    }
public:
    EntityAge age;
    Organism kind=Organism::Generic;
    Morphology morphology{};
    std::string organizer;
    std::vector<AnatomyPart> anatomy;
    std::vector<ViralParticle> particles;
    bool hostAvailable=true;
    unsigned hostsRemaining=4;
    float viralCycle=0;
    Physiology physiology;
    TissueMechanics mechanics;
    CellAssemblyReasoner reasoner;
    GeneRegulation regulation;
    SexualReproduction sexuality;
    LifeCourse lifeCourse;
    float nextGameteTime=20;
    bool fertilizedFounder=false;
    struct ObservationSurface {bool enabled=false;float y=55,contactFraction=0;std::string label="Support endometrial illustratif";} observationSurface;
    std::optional<uint32_t> experimentalSeed;
    void setExperimentalSeed(uint32_t seed){experimentalSeed=seed;rng.seed(seed);sexuality.reseed(seed);}
    std::string proteinReferenceFile;
    std::vector<Cell> cells;
    std::vector<Site> body;
    Genome foundingGenome;
    Environment environment;
    LifeState lifeState=LifeState::Running;
    float vitality=1,postEmbryonicAge=0;
    uint64_t naturalTurnovers=0,growthSites=0,growthDivisions=0,releasedCells=0;
    size_t cellBudget=maxLiveCells;
    size_t effectiveCellBudget() const{return std::max(initialBody.size(),std::min(cellBudget,maxLiveCells));}
    void stopGeneration(){if(lifeState==LifeState::Running)lifeState=LifeState::UserStopped;}
    bool running() const{return lifeState==LifeState::Running;}
    bool hasVitalSigns() const{return kind!=Organism::Virus && lifeState!=LifeState::VitalFailure && !cells.empty();}
    float sizeScale() const{return growthScale;}
    unsigned appendagePairs=0;
    float mutation=0, time=0;
    float digestion=0,neuralSignal=0,contraction=0,circulation=0,respiration=0,skeletalSupport=0;
    uint64_t births=0,deaths=0,mutationEvents=0;
    size_t entityCount() const {return kind==Organism::Virus?particles.size():cells.size();}
    size_t capacity() const {return kind==Organism::Virus?65:body.size();}
    const char* initialName() const {return kind==Organism::Virus?"Nouveau virion":kind==Organism::Bacterium?"Nouvelle bacterie":"Nouvel ovule";}
    const char* cycleName(float p) const {
        if(kind==Organism::Virus && !hostAvailable)return "Virion inerte : sans hote";
        if(kind==Organism::Virus && !hostsRemaining)return "Assemblage termine : hotes epuises";
        if(kind==Organism::Virus)return p<.2f?"Entree dans l'hote":p<.65f?"Copie du genome par l'hote":p<.9f?"Assemblage des capsides":"Liberation des virions";
        if(kind==Organism::Bacterium)return p<.35f?"Croissance bacterienne":p<.7f?"Copie du nucleoide":"Septum puis fission binaire";
        return phase(p);
    }
    const char* stage() const {
        if(lifeState==LifeState::UserStopped)return "Generation arretee par l'utilisateur";
        if(lifeState==LifeState::VitalFailure)return "Arret : signes vitaux absents";
        if(kind==Organism::Virus)return !hostAvailable?"Virions inertes : aucun hote":hostsRemaining?"Replication dans une cellule hote":"Virions produits : hotes epuises";
        if(kind==Organism::Bacterium)return cells.empty()?"Colonie eteinte":cells.size()==1?"Bacterie initiale (sans ovule)":"Colonie : divisions par fission binaire";
        if(cells.empty())return "Organisme eteint";
        if(cells.size()==1 && births==0)return fertilizedFounder?"Zygote diploide : premiere mitose":"Ovule initial (activation autonome)";
        if(lifeCourse.active)return lifePhaseName(lifeCourse.phase);
        if(established)return postEmbryonicAge<120?"Juvenile : croissance post-embryonnaire":"Adulte : croissance et renouvellement";
        if(cells.size()<8)return "Segmentation : blastomeres";
        if(cells.size()<16)return "Morula";
        if(cells.size()<32)return "Blastula : cavite centrale";
        if(cells.size()<48)return "Gastrulation simplifiee";
        if(cells.size()<body.size() || adultAge<15)return "Embryon : formation des organes";
        return "Organisme multicellulaire mature";
    }
    bool mature() const {return kind==Organism::Virus?hostsRemaining==0 && particles.size()>1:kind==Organism::Bacterium?!cells.empty() && cells.size()==body.size():established;}
    void reset(const std::string& sequence,std::shared_ptr<const DiploidGenome> zygote=nullptr) {
        auto genome=decode(sequence);
        auto primaryStorage=std::shared_ptr<const std::string>(genome.sequence,&genome.dna());
        auto chromosomeSet=zygote?zygote:DiploidGenome::fromSequence(primaryStorage,regulation.chromosomeAnnotations,regulation.speciesTag.empty()?organismKey(development(genome).kind):regulation.speciesTag);
        auto transcripts=regulation.splice(genome,amino,!zygote);
        if(zygote||!regulation.chromosomeAnnotations.empty()){auto alternate=decode(chromosomeSet->haplotype(true));transcripts=regulation.spliceAlleles(genome,alternate,amino,!zygote);
            for(size_t i=0;i<8;++i)genome.features[i]=(genome.features[i]+alternate.features[i])*.5f;
            for(size_t i=0;i<64;++i){genome.codons[i]=(genome.codons[i]+alternate.codons[i])*.5f;genome.positionFeatures[i]=(genome.positionFeatures[i]+alternate.positionFeatures[i])*.5f;}
            genome.additionalCodingCandidate=alternate.hasCodingCandidate();

        }
        if(!proteinReferenceFile.empty())regulation.verifyProteins(*transcripts,GeneRegulation::readProteinReference(proteinReferenceFile));
        auto traits=expression(genome);
        auto decoded=development(genome,humanReferenceSpeciesTag(regulation.speciesTag)?std::optional<Organism>(Organism::Human):std::nullopt);
        if(decoded.kind==Organism::Virus&&!regulation.rules.empty())throw std::invalid_argument("Regulation annotee : les cellules hotes du cycle viral ne sont pas representees.");
        if(!animal(decoded.kind)){if(!regulation.chromosomeAnnotations.empty())throw std::invalid_argument("Le modele chromosomique diploide est reserve aux profils animaux.");chromosomeSet.reset();}
        kind=decoded.kind;morphology=decoded.morphology;organizer=decoded.organizer;buildBody(genome,traits);
        ReproductivePlan reproductivePlan=ReproductivePlan::None;
        if(vertebrate(kind)){reproductivePlan=regulation.reproductiveProfile=="undifferentiated"?ReproductivePlan::Undifferentiated:regulation.reproductiveProfile=="ovarian"?ReproductivePlan::Ovarian:regulation.reproductiveProfile=="testicular"?ReproductivePlan::Testicular:(genome.seed%2?ReproductivePlan::Ovarian:ReproductivePlan::Testicular);}
        else if(kind==Organism::Slug)reproductivePlan=ReproductivePlan::Hermaphrodite;
        else if(kind==Organism::Jellyfish)reproductivePlan=ReproductivePlan::Gonadal;
        physiology.configure(kind,body,morphology,reproductivePlan);if(kind==Organism::Human)fitHumanReference(body,physiology,morphology);mechanics.configure(kind,body);reasoner.reset(kind!=Organism::Virus);foundingGenome=genome;
        initialBody=body;growthVacancies.assign(body.size(),false);lifeState=LifeState::Running;vitality=1;postEmbryonicAge=0;naturalTurnovers=growthSites=growthDivisions=releasedCells=0;nextCultureRelease=80;growthScale=1;nextGrowth=20;nextRenewal=90;growthCursor=0;criticalDuration=0;
        sexuality.configure(chromosomeSet,experimentalSeed.value_or(genome.seed));nextGameteTime=20;fertilizedFounder=static_cast<bool>(zygote);
        lifeCourse.reset(upright(kind)||kind==Organism::Mouse||kind==Organism::Cat||kind==Organism::Dolphin,fertilizedFounder);
        rng.seed(experimentalSeed.value_or(genome.seed)); nextId=2; time=0;age=EntityAge{};adultAge=0;established=false;births=deaths=mutationEvents=0;
        digestion=neuralSignal=contraction=circulation=respiration=skeletalSupport=0;
        environment=Environment{};
        if(kind==Organism::Loach || kind==Organism::Slug)environment.temperature=environment.targetTemperature=22;
        if(kind==Organism::Jellyfish)environment.temperature=environment.targetTemperature=20;
        if(kind==Organism::Bacterium)environment.temperature=environment.targetTemperature=30;
        particles.clear();hostsRemaining=4;viralCycle=0;hostAvailable=true;
        if(kind==Organism::Virus){cells.clear();ViralParticle p;p.id=1;p.genome=genome;particles.push_back(std::move(p));return;}
        cells.clear(); Cell c; c.id=1;c.chromosomes=chromosomeSet;c.genome=std::move(genome);c.traits=c.baseTraits=traits;c.geneState=regulation.initial(transcripts);c.actin=.7f+.6f*traits.growth;c.microtubules=.7f+.6f*traits.movement;c.intermediate=.7f+.6f*traits.efficiency;c.adhesions=.5f+traits.adhesion;if(kind==Organism::Bacterium){c.tissue=Tissue::Microbial;c.potency=Potency::Differentiated;c.actin=c.microtubules=c.intermediate=0;} cells.push_back(std::move(c));
    }
    void startZygote(const Zygote& zygote){
        if(!zygote.genome)throw std::invalid_argument("Zygote sans genome.");
        auto reference=proteinReferenceFile;proteinReferenceFile.clear(); // Offspring can differ from parental peptide references.
        try{reset(zygote.genome->haplotype(),zygote.genome);}catch(...){proteinReferenceFile=std::move(reference);throw;}
    }
    Cell daughter(const Cell& parent) {
        Cell d=parent; d.parent=parent.id;d.id=nextId++;++d.generation;d.cycle=0;d.tissue=Tissue::Stem;d.age=0;d.damage=0;d.vesicles=0;d.potency=parent.potency==Potency::Multipotent?Potency::Multipotent:Potency::Pluripotent;
        if(mutation<=0)return d;
        std::string sequence=d.genome.dna();
        for(char& base:sequence) if(random()<mutation) {
            const std::string alphabet="ATCG";
            const size_t old=alphabet.find(base);
            base=alphabet[(old+1+static_cast<size_t>(random()*3))%4];
            ++d.mutations; ++mutationEvents;
        }
        if(sequence!=d.genome.dna()){const bool rna=d.genome.rna;d.genome=decode(sequence);d.genome.rna=rna;d.geneState.transcripts=regulation.splice(d.genome,amino,false);
            if(parent.chromosomes){auto changed=std::make_shared<DiploidGenome>(*parent.chromosomes);auto storage=std::shared_ptr<const std::string>(d.genome.sequence,&d.genome.dna());size_t offset=0;
                for(auto& pair:changed->pairs){size_t n=pair.maternal.length();pair.maternal.segments={{storage,offset,offset+n}};offset+=n;}d.chromosomes=changed;
                auto alternate=decode(changed->haplotype(true));d.geneState.transcripts=regulation.spliceAlleles(d.genome,alternate,amino,false);
                for(size_t i=0;i<8;++i)d.genome.features[i]=(d.genome.features[i]+alternate.features[i])*.5f;
                for(size_t i=0;i<64;++i){d.genome.codons[i]=(d.genome.codons[i]+alternate.codons[i])*.5f;d.genome.positionFeatures[i]=(d.genome.positionFeatures[i]+alternate.positionFeatures[i])*.5f;}
                d.genome.additionalCodingCandidate=alternate.hasCodingCandidate();
            }
            d.traits=d.baseTraits=expression(d.genome);
        }
        return d;
    }
    void step(float dt) {
        if(!(dt>0 && dt<=.1f)) throw std::invalid_argument("Pas de temps hors limites.");
        if(!running())return;
        age.advance(dt,lifeCourse.config.ageSecondsPerSimulationSecond,lifeCourse.born);
        time+=dt;environment.step(dt,cells.size());
        if(kind==Organism::Virus){stepVirus(dt);return;}
        if(kind==Organism::Bacterium){stepBacteria(dt);updateVitalSigns(dt);if(lifeState==LifeState::VitalFailure)reasoner.observe(time,cells,body,true);return;}
        if(cells.size()==body.size())adultAge+=dt;else adultAge=0;
        bool gametes=physiology.reproduction.sperm>0||physiology.reproduction.secondaryOocytes>0;
        lifeCourse.step(dt,time,cells.size(),static_cast<float>(cells.size())/std::max(size_t(1),initialBody.size()),physiology.health,respiration,gametes);
        if(adultAge>=15 && (!lifeCourse.active||lifeCourse.born))established=true;
        updateLifecycle(dt);
        std::array<float,proteinRoleCount> proteinSources{};
        for(const auto& cell:cells)for(size_t i=0;i<regulation.rules.size()&&i<cell.geneState.genes.size();++i){auto role=regulation.rules[i].productRole;
            if(role!=ProteinRole::None)proteinSources[static_cast<size_t>(role)]+=.002f*static_cast<float>(cell.geneState.genes[i].protein/(1+cell.geneState.genes[i].protein));}
        physiology.step(dt,cells,environment,static_cast<float>(cells.size())/std::max(size_t(1),body.size()),morphology,postEmbryonicAge,proteinSources,regulation.rules.empty());
        if((!lifeCourse.active||lifeCourse.canReproduce)&&postEmbryonicAge>=nextGameteTime&&physiology.reproduction.maturity>0){const auto& r=physiology.reproduction;
            if(r.sperm>0||r.secondaryOocytes>0){if(r.sperm>0)sexuality.produce(true);if(r.secondaryOocytes>0)sexuality.produce(false);nextGameteTime=postEmbryonicAge+20;}}
        mechanics.step(dt,cells,body,morphology,physiology.availableOxygen(),physiology.hormone(HormoneId::Morphogen));
        size_t gut=0,nerves=0,muscles=0;
        for(const auto& c:cells){gut+=c.tissue==Tissue::Digestive;nerves+=c.tissue==Tissue::Neural;muscles+=c.tissue==Tissue::Muscle;}
        const auto expectedGut=std::count_if(body.begin(),body.end(),[](const Site& s){return s.tissue==Tissue::Digestive;});
        digestion=std::min(1.f,static_cast<float>(gut)/std::max(1,static_cast<int>(expectedGut)));
        auto completion=[&](Tissue tissue) {
            auto total=std::count_if(body.begin(),body.end(),[=](const Site& s){return s.tissue==tissue;});
            auto active=std::count_if(cells.begin(),cells.end(),[=](const Cell& c){return c.tissue==tissue && c.energy>.3f;});
            return std::min(1.f,static_cast<float>(active)/std::max(1,static_cast<int>(total)));
        };
        circulation=std::min(completion(Tissue::Cardiac),completion(Tissue::Vascular));
        respiration=completion(kind==Organism::Loach?Tissue::Gill:Tissue::Pulmonary);skeletalSupport=completion(Tissue::Bone);
        neuralSignal=physiology.neuralDrive;
        contraction=cells.empty()?0:.08f*neuralSignal*static_cast<float>(muscles)/cells.size()*physiology.assembly.muscleCapacity();
        std::vector<std::array<float,3>> force(cells.size(),{0,0,0});
        for(auto& c:cells)c.neighbours=0;
        for(size_t i=0;i<cells.size();++i)for(size_t j=i+1;j<cells.size();++j) {
            float dx=cells[i].x-cells[j].x,dy=cells[i].y-cells[j].y,dz=cells[i].z-cells[j].z;
            float dist=std::sqrt(dx*dx+dy*dy+dz*dz);
            if(dist<25){++cells[i].neighbours;++cells[j].neighbours;}
            if(dist>45)continue;
            if(dist<.001f){dx=.01f;dy=0;dist=.01f;}
            float contact=cellRadius(cells[i])+cellRadius(cells[j]);
            float stiffness=.5f*(cells[i].intermediate+cells[j].intermediate);
            float adhesion=.5f*(cells[i].adhesions+cells[j].adhesions);
            float f=dist<contact ? (contact-dist)*2.f*stiffness : -adhesion*.4f;
            if(cells[i].tissue==cells[j].tissue && dist<30 && cells[i].potency==Potency::Differentiated && cells[j].potency==Potency::Differentiated){
                const auto& a=body[cells[i].slot];const auto& b=body[cells[j].slot];float rx=a.x-b.x,ry=a.y-b.y,rz=a.z-b.z;
                float rest=std::sqrt(rx*rx+ry*ry+rz*rz)*(1+.03f*morphology.length);
                float elasticity=.5f*(cells[i].elastin+cells[j].elastin),collagen=.5f*(cells[i].collagen+cells[j].collagen);
                f+=std::clamp((rest-dist)*(.2f+.15f*elasticity+.2f*collagen),-10.f,10.f);
            }
            force[i][0]+=dx/dist*f;force[i][1]+=dy/dist*f;force[i][2]+=dz/dist*f;
            force[j][0]-=dx/dist*f;force[j][1]-=dy/dist*f;force[j][2]-=dz/dist*f;
        }
        std::vector<bool> occupied(body.size(),false);
        for(const auto& c:cells)occupied.at(c.slot)=true;
        std::vector<Cell> next;next.reserve(body.size());
        for(size_t i=0;i<cells.size();++i) {
            Cell c=cells[i];
            const auto& e=environment;
            const float heat=std::clamp(1-std::abs(e.temperature-e.targetTemperature)/15,0.f,1.f);
            const float hydration=std::clamp(e.water,0.f,1.f);
            // Light sets a common circadian signal; these animal-like cells do not photosynthesise.
            const float daylight=.9f+.1f*std::clamp(e.light,0.f,1.f);
            const float delivery=physiology.delivery();
            const float nutrient=lifeCourse.supply()*std::min(e.food,e.nutrients)*hydration*heat*(.85f+.05f*digestion+.05f*circulation+.05f*respiration)*delivery;
            c.age+=dt;c.oxygen=physiology.availableOxygen()*lifeCourse.oxygenFactor();regulate(c,dt);
            c.actin=std::clamp(c.actin+dt*(.02f*c.energy*(.5f+c.traits.growth)-.01f*c.actin-.04f*c.damage),.1f,1.5f);
            c.microtubules=std::clamp(c.microtubules+dt*(.02f*c.energy*(.5f+c.traits.movement)-.015f*c.microtubules-.05f*c.damage),.1f,1.5f);
            c.intermediate=std::clamp(c.intermediate+dt*(.02f*c.energy*(.5f+c.traits.adhesion)-.012f*c.intermediate-.04f*c.damage),.1f,1.5f);
            c.collagen=.5f+c.traits.adhesion;c.elastin=.5f+c.traits.efficiency;
            c.adhesions=std::clamp((.5f+c.traits.adhesion)*c.intermediate,.1f,2.f);
            const float uptake=std::min(dt*.08f*nutrient*std::min(1.f,c.microtubules),std::max(0.f,1-c.vesicles));
            c.endocytosis=uptake/dt;c.vesicles+=uptake;
            const float release=std::min(c.vesicles,dt*.06f*std::min(1.f,c.actin));c.vesicles-=release;c.exocytosis=release/dt;c.energy=std::max(0.f,c.energy-.2f*uptake-.1f*release);
            physiology.endocytosed+=uptake;physiology.exocytosed+=release;
            c.waste=std::clamp(c.waste+dt*(.008f-.02f*physiology.clearance()),0.f,1.f);
            c.damage=std::clamp(c.damage+dt*(std::max(0.f,.25f-c.oxygen)*.15f+c.waste*.005f)-dt*.01f*physiology.immunity()*lifeCourse.reserve,0.f,1.f);
            c.energy=std::clamp(c.energy+dt*(nutrient*(.8f+c.traits.efficiency)-.55f),0.f,1.5f);
            if(c.energy<=0 || c.damage>=.99f){occupied[c.slot]=false;++deaths;++physiology.apoptoses;continue;}
            float tx=0,ty=0,tz=0;
            if(cells.size()>=16 && cells.size()<32) {
                float angle=6.2831853f*static_cast<float>(c.slot)/cells.size();
                tx=std::cos(angle)*40;ty=std::sin(angle)*40;
            } else if(cells.size()>=32) {
                float blend=std::min(1.f,static_cast<float>(cells.size()-32)/32);
                const auto& site=body.at(c.slot);float localContraction=contraction*(c.tissue==Tissue::Muscle?c.actin:.25f*c.adhesions);tx=site.x*blend*(1+localContraction);ty=site.y*blend*(1-localContraction);tz=site.z*blend;
                auto deformation=mechanics.offset(c.slot);tx+=deformation.x*blend;ty+=deformation.y*blend;tz+=deformation.z*blend;
                if(reasoner.enabled&&reasoner.neuralRanking){auto predicted=reasoner.anatomy.architectures.steering(site.organ);tx+=predicted.x*blend;ty-=predicted.y*blend;tz+=predicted.z*blend;}
                if(blend>.5f){c.tissue=site.tissue;c.organ=site.organ;c.lineage=site.lineage;
                    c.potency=site.tissue==Tissue::Stem?Potency::Multipotent:Potency::Differentiated;}
            }
            c.mechanicalStrain=std::sqrt((tx-c.x)*(tx-c.x)+(ty-c.y)*(ty-c.y)+(tz-c.z)*(tz-c.z))/40;
            const float morph=(cells.size()>=16?2.f:.4f)*(.5f+c.traits.movement)*mechanics.stiffness(c.organ)*(c.tissue==Tissue::Bone?1.8f:c.tissue==Tissue::Connective?1.3f:1.f);
            c.x=std::clamp(c.x+dt*(force[i][0]+(tx-c.x)*morph),-325.f,325.f);
            c.y=std::clamp(c.y+dt*(force[i][1]+(ty-c.y)*morph),-240.f,240.f);
            c.z=std::clamp(c.z+dt*(force[i][2]+(tz-c.z)*morph),-100.f,100.f);
            auto free=occupied.end();
            for(size_t slot=0;slot<occupied.size();++slot)if(!occupied[slot] && (!established || c.lineage==Lineage::Any || c.lineage==body[slot].lineage)){free=occupied.begin()+static_cast<std::ptrdiff_t>(slot);break;}
            const bool eligible=!established || c.potency==Potency::Multipotent || c.potency==Potency::Pluripotent;
            const bool canDivide=lifeCourse.permitsDivision(cells.size()) && eligible && free!=occupied.end() && c.hasCodingPotential() && c.actin>.25f && c.microtubules>.25f;
            if(c.cycle<.72f){
                float orientation=6.2831853f*(.6f*c.traits.movement+.4f*c.traits.adhesion);
                c.polarityX=std::cos(orientation);c.polarityY=std::sin(orientation);c.polarityZ=.3f;
                // Local anatomical tangent, weighted by expressed adhesion/motility.
                // No sequence hash is used as a substitute for fibre organisation.
                BioPoint tangent{};float weight=0;
                const auto& origin=body[c.slot];
                for(const auto& site:body)if(site.organ==origin.organ && site.tissue==origin.tissue){
                    BioPoint d{site.x-origin.x,site.y-origin.y,site.z-origin.z};float length=bioLength(d);
                    if(length>1 && length<55){
                        if(d.x*(upright(kind)?0.f:1.f)+d.y*(upright(kind)?1.f:0.f)<0)d=d*-1.f;
                        float w=1/(length*length);tangent=tangent+d*w;weight+=w;
                    }
                }
                if(weight>0 && bioLength(tangent)>1e-5f){
                    tangent=tangent*(1/bioLength(tangent));
                    float alignment=std::clamp(.35f+.4f*c.traits.adhesion+.2f*c.traits.movement,0.f,1.f);
                    BioPoint axis{(1-alignment)*c.polarityX+alignment*tangent.x,(1-alignment)*c.polarityY+alignment*tangent.y,(1-alignment)*c.polarityZ+alignment*tangent.z};
                    axis=axis*(1/std::max(1e-5f,bioLength(axis)));c.polarityX=axis.x;c.polarityY=axis.y;c.polarityZ=axis.z;
                }
            }
            if(canDivide && c.energy>.3f && nutrient>.2f)
                c.cycle=std::min(1.f,c.cycle+dt*(.045f+.08f*c.traits.growth)*daylight*physiology.growthFactor()*lifeCourse.reserve);
            if(c.cycle>=1 && canDivide) {
                AssemblyChoice choice;
                if(reasoner.enabled){choice=reasoner.choose(c,body,occupied,cells,physiology,established,{lifeCourse.supply(),lifeCourse.reserve,lifeCourse.active&&!lifeCourse.born});
                    if(!choice.divide){next.push_back(std::move(c));continue;}
                    free=occupied.begin()+static_cast<std::ptrdiff_t>(choice.slot);
                    c.polarityX=choice.x;c.polarityY=choice.y;c.polarityZ=choice.z;
                }
                // The mother is replaced by two daughters; it is not an extra surviving cell.
                Cell left=daughter(c),right=daughter(c);
                right.slot=static_cast<size_t>(free-occupied.begin());occupied[right.slot]=true;
                left.polarityX=right.polarityX=c.polarityX;left.polarityY=right.polarityY=c.polarityY;left.polarityZ=right.polarityZ=c.polarityZ;
                left.x-=c.polarityX*6;left.y-=c.polarityY*6;left.z-=c.polarityZ*6;
                right.x+=c.polarityX*6;right.y+=c.polarityY*6;right.z+=c.polarityZ*6;
                left.energy=right.energy=c.energy*.65f;
                if(reasoner.enabled)reasoner.commit(choice,c.id,left.id,right.id,time);
                const auto destination=right.slot;
                next.push_back(std::move(left));next.push_back(std::move(right));++births;
                if(established){if(growthVacancies[destination]){growthVacancies[destination]=false;++growthDivisions;}else ++physiology.repairDivisions;}
            }else next.push_back(std::move(c));
        }
        cells=std::move(next);reasoner.anatomy.update(*this,reasoner.enabled&&reasoner.neuralRanking,reasoner.enabled&&reasoner.learningEnabled&&reasoner.neuralRanking);reasoner.observe(time,cells,body);updateVitalSigns(dt);if(lifeState==LifeState::VitalFailure)reasoner.observe(time,cells,body,true);
    }
};
} // namespace evolution
