#pragma once
#include "include/json.hpp"
#include "genetic_code.hpp"
#include "biology_types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
#include <cctype>

namespace evolution {
// Annotation-driven mechanisms. No splice sites, methylation marks or measured
// kinetic constants are inferred from an unannotated DNA sequence.
struct ExonInterval {size_t begin=0,end=0;};
struct RegulatoryBinding {std::string source;double kd=1,hill=1;bool repress=false;};
struct TranscriptRule {
    std::string id,evidence,proteinAccession;
    bool reverse=false,canonical=false;
    std::vector<ExonInterval> exons;
    size_t cdsBegin=0,cdsEnd=0;
    int geneticCode=1;
    ProteinRole productRole=ProteinRole::None;
    double transcription=1,rnaDecay=.1,translation=1,proteinDecay=.1;
    double methylation=0,accessibility=1,methylate=0,demethylate=0;
    std::vector<RegulatoryBinding> bindings;
    std::array<double,4> traitEffects{};
};
struct SplicedTranscript {std::string id,mrna,peptide;int geneticCode=1;bool translatable=false,junctionsCompatible=true;float functionalAlleles=2;std::string alternatePeptide;};
struct GeneState {double methylation=0,accessibility=1,rna=0,protein=0;};
struct CellGeneState {
    std::vector<GeneState> genes;
    std::shared_ptr<const std::vector<SplicedTranscript>> transcripts;
};
class GeneRegulation {
    static double scalar(const nlohmann::json& item,const char* key,double fallback,bool unit=false) {
        double value=item.value(key,fallback);
        if(!std::isfinite(value)||value<0||(unit&&value>1))throw std::invalid_argument(std::string("Parametre genetique invalide : ")+key);
        return value;
    }
    static size_t coordinate(const nlohmann::json& value) {
        if(!value.is_number_integer() || (value.is_number_integer()&&!value.is_number_unsigned()&&value.get<int64_t>()<0))
            throw std::invalid_argument("Coordonnee genetique : entier positif attendu.");
        return value.get<size_t>();
    }
public:
    std::vector<TranscriptRule> rules;
    std::string provenance;
    std::string reproductiveProfile="game",speciesTag;
    nlohmann::json chromosomeAnnotations=nlohmann::json::array();
    static GeneRegulation load(const std::string& path) {
        std::ifstream input(path);if(!input)throw std::runtime_error("Annotations genetiques illisibles : "+path);
        nlohmann::json root;input>>root;
        return fromJson(root);
    }
    static GeneRegulation fromJson(const nlohmann::json& root) {
        if(root.at("schema_version")!=1)throw std::invalid_argument("Version des annotations genetiques inconnue.");
        GeneRegulation result;result.provenance=root.at("provenance").get<std::string>();
        result.chromosomeAnnotations=root.value("chromosomes",nlohmann::json::array());
        if(!result.chromosomeAnnotations.is_array())throw std::invalid_argument("chromosomes : liste attendue.");
        result.speciesTag=root.value("species_tag",std::string());
        result.reproductiveProfile=root.value("reproductive_profile",std::string("game"));
        if(result.reproductiveProfile!="game"&&result.reproductiveProfile!="undifferentiated"&&result.reproductiveProfile!="ovarian"&&result.reproductiveProfile!="testicular")throw std::invalid_argument("Profil reproducteur inconnu.");
        if(result.provenance.empty())throw std::invalid_argument("Provenance des annotations obligatoire.");
        std::set<std::string> ids;
        for(const auto& item:root.at("transcripts")) {
            TranscriptRule rule;rule.id=item.at("id").get<std::string>();
            if(rule.id.empty()||!ids.insert(rule.id).second)throw std::invalid_argument("Identifiant de transcrit vide ou duplique.");
            rule.evidence=item.at("evidence").get<std::string>();
            rule.proteinAccession=item.value("protein_accession",nlohmann::json()).is_null()?"":item.at("protein_accession").get<std::string>();
            if(rule.evidence.empty())throw std::invalid_argument("Evidence du transcrit obligatoire.");
            auto strand=item.at("strand").get<std::string>();
            if(strand!="+"&&strand!="-")throw std::invalid_argument("Brin attendu : + ou -.");
            rule.reverse=strand=="-";rule.canonical=item.value("require_gt_ag",false);
            rule.productRole=proteinRole(item.value("product_role",std::string("none")));
            rule.geneticCode=item.value("genetic_code",1);
            if(!supportedGeneticCode(rule.geneticCode))throw std::invalid_argument("Code genetique non pris en charge : "+std::to_string(rule.geneticCode));
            for(const auto& exon:item.at("exons")) {
                if(!exon.is_array()||exon.size()!=2)throw std::invalid_argument("Exon attendu : [debut,fin).");
                ExonInterval interval{coordinate(exon[0]),coordinate(exon[1])};
                if(interval.begin>=interval.end||(!rule.exons.empty()&&interval.begin<rule.exons.back().end))
                    throw std::invalid_argument("Exons vides, chevauchants ou non tries.");
                rule.exons.push_back(interval);
            }
            if(rule.exons.empty())throw std::invalid_argument("Transcrit sans exon.");
            const auto& cds=item.at("cds");if(!cds.is_array()||cds.size()!=2)throw std::invalid_argument("CDS attendu : [debut,fin) dans le transcrit episse.");
            rule.cdsBegin=coordinate(cds[0]);rule.cdsEnd=coordinate(cds[1]);
            if(rule.cdsBegin>=rule.cdsEnd||(rule.cdsEnd-rule.cdsBegin)%3)throw std::invalid_argument("CDS vide ou hors cadre.");
            rule.transcription=scalar(item,"transcription",1);rule.rnaDecay=scalar(item,"rna_decay",.1);
            rule.translation=scalar(item,"translation",1);rule.proteinDecay=scalar(item,"protein_decay",.1);
            rule.methylation=scalar(item,"methylation",0,true);rule.accessibility=scalar(item,"accessibility",1,true);
            rule.methylate=scalar(item,"methylate_rate",0);rule.demethylate=scalar(item,"demethylate_rate",0);
            for(const auto& binding:item.value("bindings",nlohmann::json::array())) {
                RegulatoryBinding b;b.source=binding.at("source").get<std::string>();
                b.kd=scalar(binding,"kd",1);b.hill=scalar(binding,"hill",1);
                if(b.kd==0||b.hill==0)throw std::invalid_argument("Kd et coefficient de Hill doivent etre positifs.");
                auto mode=binding.at("mode").get<std::string>();
                if(mode!="activate"&&mode!="repress")throw std::invalid_argument("Regulation attendue : activate ou repress.");
                b.repress=mode=="repress";rule.bindings.push_back(b);
            }
            auto effects=item.value("trait_effects",std::array<double,4>{});
            for(double effect:effects)if(!std::isfinite(effect)||std::abs(effect)>1)throw std::invalid_argument("Effet de trait hors [-1,1].");
            rule.traitEffects=effects;result.rules.push_back(std::move(rule));
        }
        for(const auto& rule:result.rules)for(const auto& binding:rule.bindings)
            if(binding.source!="signal:morphogen"&&binding.source!="signal:oxygen"&&binding.source!="signal:stress"&&!ids.count(binding.source))
                throw std::invalid_argument("Source regulatrice inconnue : "+binding.source);
        return result;
    }
    nlohmann::json toJson() const {
        nlohmann::json result={{"schema_version",1},{"provenance",provenance.empty()?"Exploratory study: unannotated sequence and uncalibrated model":provenance},{"reproductive_profile",reproductiveProfile},{"species_tag",speciesTag},{"chromosomes",chromosomeAnnotations},{"transcripts",nlohmann::json::array()}};
        for(const auto& rule:rules){nlohmann::json item={{"id",rule.id},{"evidence",rule.evidence},{"strand",rule.reverse?"-":"+"},{"exons",nlohmann::json::array()},{"cds",{rule.cdsBegin,rule.cdsEnd}},{"genetic_code",rule.geneticCode},{"product_role",proteinRoleName(rule.productRole)},{"require_gt_ag",rule.canonical},{"transcription",rule.transcription},{"rna_decay",rule.rnaDecay},{"translation",rule.translation},{"protein_decay",rule.proteinDecay},{"methylation",rule.methylation},{"accessibility",rule.accessibility},{"methylate_rate",rule.methylate},{"demethylate_rate",rule.demethylate},{"trait_effects",rule.traitEffects},{"bindings",nlohmann::json::array()}};
            if(!rule.proteinAccession.empty())item["protein_accession"]=rule.proteinAccession;
            for(const auto& exon:rule.exons)item["exons"].push_back({exon.begin,exon.end});
            for(const auto& binding:rule.bindings)item["bindings"].push_back({{"source",binding.source},{"kd",binding.kd},{"hill",binding.hill},{"mode",binding.repress?"repress":"activate"}});
            result["transcripts"].push_back(std::move(item));}
        return result;
    }
    template<class GenomeType,class Translator>
    std::shared_ptr<const std::vector<SplicedTranscript>> splice(const GenomeType& genome,Translator amino,bool strictJunctions=true) const {
        auto output=std::make_shared<std::vector<SplicedTranscript>>();
        const auto& dna=genome.dna();
        for(const auto& rule:rules) {
            SplicedTranscript transcript;transcript.id=rule.id;transcript.geneticCode=rule.geneticCode;
            for(const auto& exon:rule.exons){if(exon.end>dna.size())throw std::invalid_argument("Exon hors de la sequence : "+rule.id);
                transcript.mrna.append(dna,exon.begin,exon.end-exon.begin);}
            if(rule.reverse){std::reverse(transcript.mrna.begin(),transcript.mrna.end());
                for(char& base:transcript.mrna)base=base=='A'?'T':base=='T'?'A':base=='C'?'G':'C';}
            if(rule.canonical)for(size_t i=1;i<rule.exons.size();++i){size_t begin=rule.exons[i-1].end,end=rule.exons[i].begin;
                if(end-begin<4||dna.substr(begin,2)!=(rule.reverse?"CT":"GT")||dna.substr(end-2,2)!=(rule.reverse?"AC":"AG"))
                    {transcript.junctionsCompatible=false;if(strictJunctions)throw std::invalid_argument("Jonction GT-AG annotee incompatible : "+rule.id);}}
            if(rule.cdsEnd>transcript.mrna.size())throw std::invalid_argument("CDS hors du transcrit : "+rule.id);
            bool start=initiationCodon(transcript.mrna.substr(rule.cdsBegin,3),rule.geneticCode),stop=false,internalStop=false;
            for(size_t i=rule.cdsBegin;i<rule.cdsEnd;i+=3){char aa=rule.geneticCode==1?amino(transcript.mrna.substr(i,3)):translateCodon(transcript.mrna.substr(i,3),rule.geneticCode);
                if(i==rule.cdsBegin&&start)aa='M';
                if(aa=='*'){stop=true;internalStop=i+3!=rule.cdsEnd;break;}transcript.peptide+=aa;}
            transcript.translatable=start&&stop&&!internalStop&&transcript.junctionsCompatible;
            transcript.functionalAlleles=transcript.translatable?2.f:0.f;
            for(char& base:transcript.mrna)if(base=='T')base='U';
            output->push_back(std::move(transcript));
        }
        return output;
    }
    template<class GenomeType,class Translator>
    std::shared_ptr<const std::vector<SplicedTranscript>> spliceAlleles(const GenomeType& first,const GenomeType& second,Translator amino,bool strict=true) const {
        auto merged=std::make_shared<std::vector<SplicedTranscript>>(*splice(first,amino,strict));auto other=splice(second,amino,false);
        for(size_t i=0;i<merged->size();++i){auto& transcript=(*merged)[i];const auto& alternative=(*other)[i];
            transcript.alternatePeptide=alternative.peptide;transcript.functionalAlleles=(transcript.translatable?1.f:0.f)+(alternative.translatable?1.f:0.f);transcript.translatable=transcript.functionalAlleles>0;}
        return merged;
    }
    static std::unordered_map<std::string,std::string> readProteinReference(const std::string& path) {
        std::ifstream input(path);if(!input)throw std::runtime_error("FASTA proteique illisible : "+path);
        std::unordered_map<std::string,std::string> proteins;std::string line,id;
        while(std::getline(input,line)) {
            if(!line.empty()&&line[0]=='>') {
                auto end=line.find_first_of(" \t\r",1);id=line.substr(1,end==std::string::npos?end:end-1);
                if(id.empty()||!proteins.emplace(id,"").second)throw std::invalid_argument("Accession proteique vide ou dupliquee : "+id);
            } else for(unsigned char c:line)if(!std::isspace(c)) {
                if(id.empty())throw std::invalid_argument("FASTA proteique : en-tete manquant.");
                char residue=static_cast<char>(std::toupper(c));
                if(std::string("ACDEFGHIKLMNPQRSTVWYBXZJUO*").find(residue)==std::string::npos)throw std::invalid_argument("Residu proteique invalide.");
                proteins[id]+=residue;
            }
        }
        if(input.bad())throw std::runtime_error("Erreur de lecture du FASTA proteique.");
        for(auto& entry:proteins)if(!entry.second.empty()&&entry.second.back()=='*')entry.second.pop_back();
        return proteins;
    }
    nlohmann::json verifyProteins(const std::vector<SplicedTranscript>& transcripts,const std::unordered_map<std::string,std::string>& reference) const {
        if(transcripts.size()!=rules.size()||rules.empty())throw std::invalid_argument("--proteins : annotations de transcrits requises via --genetic-config.");
        nlohmann::json result={{"performed",true},{"records",nlohmann::json::array()}};
        for(size_t i=0;i<rules.size();++i){const auto& rule=rules[i];
            const auto& accession=rule.proteinAccession.empty()?rule.id:rule.proteinAccession;
            auto found=reference.find(accession);
            if(found==reference.end())throw std::invalid_argument("--proteins : reference absente pour "+rule.id+" (accession "+accession+"). Renseigner protein_accession dans les annotations.");
            if(!transcripts[i].translatable||transcripts[i].functionalAlleles<2||transcripts[i].peptide!=found->second||(!transcripts[i].alternatePeptide.empty()&&transcripts[i].alternatePeptide!=found->second))throw std::invalid_argument("--proteins : traduction differente de la reference pour "+rule.id+" ("+accession+").");
            result["records"].push_back({{"id",rule.id},{"protein_accession",accession},{"status","match"},{"length",found->second.size()}});
        }
        return result;
    }
    CellGeneState initial(std::shared_ptr<const std::vector<SplicedTranscript>> transcripts) const {
        CellGeneState state;state.transcripts=std::move(transcripts);
        for(const auto& rule:rules)state.genes.push_back({rule.methylation,rule.accessibility,0,0});
        return state;
    }
    // Promoter methylation gate + accessibility; Hill occupancy; production/decay.
    // Constants and cell-trait coupling are supplied by the annotation, not measured here.
    std::array<float,4> step(CellGeneState& state,double dt,double morphogen,double oxygen,double stress) const {
        if(!std::isfinite(dt)||dt<=0||dt>.1)throw std::invalid_argument("Pas de regulation invalide.");
        if(state.genes.size()!=rules.size()||!state.transcripts||state.transcripts->size()!=rules.size())
            throw std::invalid_argument("Etat de regulation incompatible.");
        auto previous=state.genes;std::array<float,4> effects{};
        auto integrate=[&](double value,double production,double decay){
            return decay>0?value*std::exp(-decay*dt)+production*(-std::expm1(-decay*dt))/decay:value+production*dt;};
        for(size_t i=0;i<rules.size();++i){const auto& rule=rules[i];auto& gene=state.genes[i];double occupancy=1;
            for(const auto& binding:rule.bindings){double signal=0;
                if(binding.source=="signal:morphogen")signal=morphogen;
                else if(binding.source=="signal:oxygen")signal=oxygen;
                else if(binding.source=="signal:stress")signal=stress;
                else for(size_t j=0;j<rules.size();++j)if(rules[j].id==binding.source){signal=previous[j].protein;break;}
                if(!std::isfinite(signal)||signal<0)throw std::invalid_argument("Signal genetique invalide.");
                double ratio=signal==0?0:std::exp(std::clamp(binding.hill*std::log(signal/binding.kd),-700.,700.));
                occupancy*=binding.repress?1/(1+ratio):ratio/(1+ratio);
            }
            double sum=rule.methylate+rule.demethylate;
            if(sum>0)gene.methylation=rule.methylate/sum+(gene.methylation-rule.methylate/sum)*std::exp(-sum*dt);
            double production=rule.transcription*gene.accessibility*(1-gene.methylation)*occupancy;
            gene.rna=integrate(gene.rna,production,rule.rnaDecay);
            gene.protein=integrate(gene.protein,(*state.transcripts)[i].translatable?rule.translation*previous[i].rna*(*state.transcripts)[i].functionalAlleles/2:0,rule.proteinDecay);
            if(!std::isfinite(gene.rna)||!std::isfinite(gene.protein))throw std::runtime_error("Regulation non finie : verifier les constantes.");
            for(size_t k=0;k<4;++k)effects[k]+=static_cast<float>(rule.traitEffects[k]*(gene.protein/(1+gene.protein)));
        }
        return effects;
    }
};
} // namespace evolution
