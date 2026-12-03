#pragma once
#include "include/json.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cctype>
#include <deque>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace evolution {
struct DNASegment {std::shared_ptr<const std::string> dna;size_t begin=0,end=0;};
struct Chromosome {
    std::string id;std::vector<DNASegment> segments;
    size_t length() const {size_t n=0;for(const auto& part:segments)n+=part.end-part.begin;return n;}
    std::string sequence() const {std::string result;result.reserve(length());for(const auto& part:segments)result.append(*part.dna,part.begin,part.end-part.begin);return result;}
    Chromosome slice(size_t begin,size_t end) const {
        Chromosome result;result.id=id;size_t offset=0;
        for(const auto& part:segments){size_t n=part.end-part.begin,lo=std::max(begin,offset),hi=std::min(end,offset+n);
            if(lo<hi)result.segments.push_back({part.dna,part.begin+lo-offset,part.begin+hi-offset});
            offset+=n;}
        return result;
    }
};
struct ChromosomePair {Chromosome maternal,paternal;};
struct DiploidGenome {
    std::vector<ChromosomePair> pairs;bool assumedHomologues=false;std::string species;
    std::string haplotype(bool paternal=false) const {std::string result;for(const auto& pair:pairs)result+=(paternal?pair.paternal:pair.maternal).sequence();return result;}
    size_t chromosomeCount() const{return pairs.size()*2;}
    static std::shared_ptr<const DiploidGenome> fromSequence(std::shared_ptr<const std::string> dna,const nlohmann::json& config,const std::string& species){
        auto result=std::make_shared<DiploidGenome>();result->species=species;
        auto specs=config;
        if(specs.empty()){specs=nlohmann::json::array({{{"id","segment_1"},{"begin",0},{"end",dna->size()}}});result->assumedHomologues=true;}
        if(!specs.is_array())throw std::invalid_argument("chromosomes doit etre une liste.");
        size_t previous=0;std::set<std::string> ids;
        auto coordinate=[](const nlohmann::json& value){if(!value.is_number_integer()||(!value.is_number_unsigned()&&value.get<int64_t>()<0))throw std::invalid_argument("Coordonnee chromosomique invalide.");return value.get<size_t>();};
        for(const auto& item:specs){auto id=item.at("id").get<std::string>();size_t begin=coordinate(item.at("begin")),end=coordinate(item.at("end"));
            if(id.empty()||!ids.insert(id).second||begin!=previous||end<=begin||end>dna->size())throw std::invalid_argument("Les chromosomes doivent couvrir toute la sequence, sans trou ni chevauchement, avec des identifiants uniques.");
            Chromosome first{id,{{dna,begin,end}}},second=first;
            if(item.contains("homologue")){auto alternative=item.at("homologue").get<std::string>();
                for(char& base:alternative)base=static_cast<char>(std::toupper(static_cast<unsigned char>(base)));
                if(alternative.size()!=end-begin||alternative.find_first_not_of("ATCG")!=std::string::npos)throw std::invalid_argument("Homologue : sequence ATCG de meme longueur attendue.");
                auto storage=std::make_shared<const std::string>(std::move(alternative));second.segments={{storage,0,storage->size()}};
            }else result->assumedHomologues=true;
            result->pairs.push_back({first,second});previous=end;
        }
        if(previous!=dna->size())throw std::invalid_argument("Decoupage chromosomique incomplet.");
        return result;
    }
};
enum class GameteKind { Sperm, SecondaryOocyte, PolarBody };
struct Gamete {
    uint64_t id=0,parent=0;GameteKind kind=GameteKind::Sperm;std::string species;
    std::vector<Chromosome> chromosomes,sisterChromatids;
    bool consumed=false;
};
struct Zygote {
    std::shared_ptr<const DiploidGenome> genome;uint64_t mother=0,father=0;
    bool polyspermyBlocked=true;unsigned cleavageCells=1;
    std::vector<Chromosome> secondPolarBody;
};
class SexualReproduction {
    inline static std::atomic<uint64_t> nextParent{1};
    std::mt19937 random;
    uint64_t nextGamete=1;
public:
    uint64_t parentId=0,meioticEvents=0,crossovers=0,fertilizations=0;
    std::shared_ptr<const DiploidGenome> genome;
    std::deque<std::shared_ptr<Gamete>> gametes;
    std::deque<Zygote> zygotes;
    void reseed(uint32_t seed){random.seed(seed^0x735ab19u);}
    void configure(std::shared_ptr<const DiploidGenome> input,uint32_t seed){genome=std::move(input);random.seed(seed^0x735ab19u);parentId=nextParent++;nextGamete=1;meioticEvents=crossovers=fertilizations=0;gametes.clear();zygotes.clear();}
    std::array<std::vector<Chromosome>,4> meiosis(){
        if(!genome||genome->pairs.empty())throw std::invalid_argument("Meiose : genome diploide requis.");
        std::array<std::vector<Chromosome>,4> result;
        for(const auto& pair:genome->pairs){
            std::array<Chromosome,4> chromatids={pair.maternal,pair.maternal,pair.paternal,pair.paternal};size_t n=pair.maternal.length();
            if(pair.paternal.id!=pair.maternal.id||pair.paternal.length()!=n)throw std::invalid_argument("Homologues incompatibles pour la recombinaison.");
            if(n>1){size_t cut=1+static_cast<size_t>(random())%(n-1);
                auto a=chromatids[1].slice(0,cut),b=chromatids[2].slice(0,cut);
                auto aTail=chromatids[1].slice(cut,n),bTail=chromatids[2].slice(cut,n);
                a.segments.insert(a.segments.end(),bTail.segments.begin(),bTail.segments.end());b.segments.insert(b.segments.end(),aTail.segments.begin(),aTail.segments.end());
                chromatids[1]=std::move(a);chromatids[2]=std::move(b);++crossovers;}
            if(random()&1)std::swap(chromatids[0],chromatids[1]);
            if(random()&1)std::swap(chromatids[2],chromatids[3]);
            if(random()&1){std::swap(chromatids[0],chromatids[2]);std::swap(chromatids[1],chromatids[3]);}
            for(size_t i=0;i<4;++i)result[i].push_back(std::move(chromatids[i]));
        }
        ++meioticEvents;return result;
    }
    void produce(bool sperm){
        auto products=meiosis();
        auto add=[&](GameteKind kind,size_t product){auto g=std::make_shared<Gamete>();g->id=nextGamete++;g->parent=parentId;g->kind=kind;g->species=genome->species;g->chromosomes=std::move(products[product]);gametes.push_back(g);return g;};
        if(sperm)for(size_t i=0;i<4;++i)add(GameteKind::Sperm,i);
        else{auto oocyte=add(GameteKind::SecondaryOocyte,0);oocyte->sisterChromatids=std::move(products[1]);auto polar=add(GameteKind::PolarBody,2);polar->sisterChromatids=std::move(products[3]);}
        while(gametes.size()>32)gametes.pop_front();
    }
    static Zygote fertilize(Gamete& oocyte,Gamete& sperm){
        if(oocyte.consumed||sperm.consumed)throw std::invalid_argument("Gamete deja utilise : blocage de la polyspermie.");
        if(oocyte.kind!=GameteKind::SecondaryOocyte||sperm.kind!=GameteKind::Sperm)throw std::invalid_argument("Fecondation : ovocyte II et spermatozoide requis.");
        if(oocyte.parent==sperm.parent)throw std::invalid_argument("Deux parents distincts requis dans ce modele.");
        if(oocyte.species!=sperm.species||oocyte.chromosomes.size()!=sperm.chromosomes.size()||oocyte.chromosomes.empty())throw std::invalid_argument("Jeux chromosomiques parentaux incompatibles.");
        auto child=std::make_shared<DiploidGenome>();child->species=oocyte.species;
        for(size_t i=0;i<oocyte.chromosomes.size();++i){const auto& a=oocyte.chromosomes[i];const auto& b=sperm.chromosomes[i];
            if(a.id!=b.id||a.length()!=b.length())throw std::invalid_argument("Identifiants ou longueurs chromosomiques incompatibles.");
            child->pairs.push_back({a,b});}
        oocyte.consumed=sperm.consumed=true;
        return {child,oocyte.parent,sperm.parent,true,1,std::move(oocyte.sisterChromatids)}; // Meiosis II completes on activation.
    }
    Zygote mateWith(SexualReproduction& partner){
        for(auto& a:gametes)if(!a->consumed&&a->kind!=GameteKind::PolarBody)for(auto& b:partner.gametes)if(!b->consumed&&b->kind!=GameteKind::PolarBody&&a->kind!=b->kind){
            auto z=a->kind==GameteKind::SecondaryOocyte?fertilize(*a,*b):fertilize(*b,*a);
            zygotes.push_back(z);if(zygotes.size()>8)zygotes.pop_front();++fertilizations;return z;}
        throw std::invalid_argument("Fecondation : aucun couple de gametes matures disponible.");
    }
};
} // namespace evolution
