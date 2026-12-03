#pragma once
#include "simulation.hpp"
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <map>
namespace evolution {
struct PrimaryStudy {
    std::string egg=defaultDNA,sperm=defaultDNA;
    GeneRegulation eggProgram,spermProgram;
    bool uterineSurface=true,allowRnaProjection=false;
    float temperature=37,oxygen=1,water=1,mutation=0;
    double duration=60,dt=.025,sampleInterval=1;
    uint32_t seed=4817;
    size_t replicates=1;
    nlohmann::json events=nlohmann::json::array();
    std::string name="Etude des premieres mitoses";
    static nlohmann::json readJson(const std::filesystem::path& path){std::ifstream input(path);if(!input)throw std::runtime_error("Etude illisible : "+path.string());nlohmann::json data;input>>data;return data;}
    static PrimaryStudy fromJson(const nlohmann::json& data){
        if(data.at("schema_version")!=1)throw std::invalid_argument("Version de protocole inconnue.");
        const std::unordered_set<std::string> known={"schema_version","name","egg","sperm","egg_config","sperm_config","uterine_surface","allow_rna_projection","temperature","oxygen","water","mutation","duration","dt","sample_interval","seed","replicates","scope","events"};
        for(auto it=data.begin();it!=data.end();++it)if(!known.count(it.key()))throw std::invalid_argument("Champ de protocole inconnu : "+it.key());
        PrimaryStudy p;p.name=data.value("name",p.name);p.egg=data.at("egg").get<std::string>();p.sperm=data.at("sperm").get<std::string>();
        if(data.contains("egg_config"))p.eggProgram=GeneRegulation::fromJson(data["egg_config"]);
        if(data.contains("sperm_config"))p.spermProgram=GeneRegulation::fromJson(data["sperm_config"]);
        p.uterineSurface=data.value("uterine_surface",true);p.allowRnaProjection=data.value("allow_rna_projection",false);
        p.temperature=data.value("temperature",37.f);p.oxygen=data.value("oxygen",1.f);p.water=data.value("water",1.f);p.mutation=data.value("mutation",0.f);
        p.duration=data.value("duration",60.);p.dt=data.value("dt",.025);p.sampleInterval=data.value("sample_interval",1.);
        auto integer=[&](const char* key,uint64_t fallback){if(!data.contains(key))return fallback;const auto& value=data.at(key);if(!value.is_number_integer()||(!value.is_number_unsigned()&&value.get<int64_t>()<0))throw std::invalid_argument(std::string("Entier positif attendu : ")+key);return value.get<uint64_t>();};
        auto seed=integer("seed",4817);if(seed>UINT32_MAX)throw std::invalid_argument("Graine hors uint32.");p.seed=static_cast<uint32_t>(seed);p.replicates=integer("replicates",1);
        p.events=data.value("events",nlohmann::json::array());p.validate();return p;
    }
    void validate() const {
        if(!std::isfinite(temperature)||temperature<0||temperature>60||!std::isfinite(oxygen)||oxygen<0||oxygen>1||!std::isfinite(water)||water<0||water>1||!std::isfinite(mutation)||mutation<0||mutation>1)throw std::invalid_argument("Conditions de culture hors des limites du modele.");
        if(!std::isfinite(duration)||duration<0||!std::isfinite(dt)||dt<=0||dt>.1||!std::isfinite(sampleInterval)||sampleInterval<dt||replicates==0)throw std::invalid_argument("Duree, pas, echantillonnage ou repetitions invalides.");
        for(double value:{duration/dt,sampleInterval/dt})if(value>1.e12||std::abs(value-std::round(value))>1.e-6)throw std::invalid_argument("Duree et echantillonnage doivent etre des multiples du pas.");
        if(!events.is_array())throw std::invalid_argument("events doit etre une liste.");
        double previous=-1;
        for(const auto& event:events){double at=event.at("at").get<double>();auto type=event.at("type").get<std::string>();double value=event.at("value").get<double>();
            if(!std::isfinite(at)||at<previous||at<0||at>duration||std::abs(at/dt-std::round(at/dt))>1.e-6||!std::isfinite(value)||value<0||value>1)throw std::invalid_argument("Intervention mal ordonnee, hors grille ou hors limites.");
            if(type!="mutation"&&type!="organ_damage"&&type!="cell_damage")throw std::invalid_argument("Intervention inconnue : "+type);
            if(type!="mutation"){const auto& target=event.at("target");if(!target.is_number_integer()||(!target.is_number_unsigned()&&target.get<int64_t>()<0))throw std::invalid_argument("Cible d'intervention invalide.");}
            if(type=="organ_damage"&&event.at("target").get<size_t>()>=organCount)throw std::invalid_argument("Organe d'intervention inconnu.");previous=at;
        }
        auto a=decode(egg),b=decode(sperm);if((a.rna||b.rna)&&!allowRnaProjection)throw std::invalid_argument("Les chromosomes des gametes sont en ADN. Fournir l'ADN ou activer explicitement l'hypothese de projection ARN vers ADN.");
    }
    nlohmann::json toJson() const {return {{"schema_version",1},{"scope","exploratory_partial_uncalibrated_model_not_biological_validation"},{"name",name},{"egg",egg},{"sperm",sperm},{"egg_config",eggProgram.toJson()},{"sperm_config",spermProgram.toJson()},{"uterine_surface",uterineSurface},{"allow_rna_projection",allowRnaProjection},{"temperature",temperature},{"oxygen",oxygen},{"water",water},{"mutation",mutation},{"duration",duration},{"dt",dt},{"sample_interval",sampleInterval},{"seed",seed},{"replicates",replicates},{"events",events}};}
    GeneRegulation embryoProgram() const {
        auto data=eggProgram.toJson();std::map<std::string,nlohmann::json> transcripts;
        for(const auto* program:{&eggProgram,&spermProgram}){auto source=program->toJson();for(const auto& item:source.at("transcripts")){
            auto id=item.at("id").get<std::string>();auto found=transcripts.find(id);
            if(found!=transcripts.end()&&found->second!=item)throw std::invalid_argument("Annotations parentales incompatibles pour "+id+" ; une definition commune du transcrit est requise.");transcripts[id]=item;
        }}
        data["transcripts"]=nlohmann::json::array();for(const auto& entry:transcripts)data["transcripts"].push_back(entry.second);
        data["chromosomes"]=nlohmann::json::array();data["provenance"]="Primary gamete study: supplied parental sequences and annotations; no inferred species or viability";
        return GeneRegulation::fromJson(data);
    }
    Zygote zygote() const {
        validate();auto a=decode(egg),b=decode(sperm);
        auto gamete=[&](const Genome& genome,const GeneRegulation& config,GameteKind kind){
            for(const auto& chromosome:config.chromosomeAnnotations)if(chromosome.contains("homologue"))throw std::invalid_argument("Un gamete fournit une seule copie par chromosome. Retirer homologue ; saisir l'autre copie dans l'autre gamete.");
            auto dna=std::shared_ptr<const std::string>(genome.sequence,&genome.dna());auto chromosomes=DiploidGenome::fromSequence(dna,config.chromosomeAnnotations,"viviparous_study");
            SexualReproduction origin;origin.configure(chromosomes,seed);Gamete g;g.id=1;g.parent=origin.parentId;g.kind=kind;g.species="viviparous_study";
            for(const auto& pair:chromosomes->pairs)g.chromosomes.push_back(pair.maternal);
            if(kind==GameteKind::SecondaryOocyte)g.sisterChromatids=g.chromosomes;return g;
        };
        if(!eggProgram.speciesTag.empty()&&!spermProgram.speciesTag.empty()&&eggProgram.speciesTag!=spermProgram.speciesTag)throw std::invalid_argument("Etiquettes d'espece parentales differentes.");
        auto oocyte=gamete(a,eggProgram,GameteKind::SecondaryOocyte),spermatozoon=gamete(b,spermProgram,GameteKind::Sperm);
        return SexualReproduction::fertilize(oocyte,spermatozoon);
    }
    void initialize(World& world,uint32_t trialSeed) const {
        auto embryo=zygote();auto program=embryoProgram();world.regulation=std::move(program);world.setExperimentalSeed(trialSeed);world.startZygote(embryo);
        if(world.kind>Organism::Dolphin)throw std::invalid_argument("Le parcours primaire vivipare ne s'applique pas a ce profil de modele ; utiliser l'analyse d'une sequence unique.");
        world.environment.automatic=false;world.environment.temperature=temperature; // Normoxic nutrient supply is still renewed explicitly below.
        world.environment.oxygen=oxygen;world.environment.water=water;world.mutation=mutation;
        world.observationSurface.enabled=uterineSurface;
    }
    static void intervention(World& world,const nlohmann::json& event){auto type=event.at("type").get<std::string>();float value=event.at("value").get<float>();
        if(type=="mutation")world.mutation=value;
        else if(type=="organ_damage"){auto organ=world.physiology.find(static_cast<OrganId>(event.at("target").get<size_t>()));if(!organ)throw std::invalid_argument("Organe absent de ce modele.");organ->damage=value;}
        else if(type=="cell_damage"){auto id=event.at("target").get<uint64_t>();auto cell=std::find_if(world.cells.begin(),world.cells.end(),[&](const Cell& c){return c.id==id;});if(cell==world.cells.end())throw std::invalid_argument("Cellule cible absente.");cell->damage=value;}
        else throw std::invalid_argument("Type d'intervention inconnu.");
    }
    void applyEvents(World& world,double time,size_t& cursor) const {while(cursor<events.size()&&events[cursor].at("at").get<double>()<=time+1.e-8)intervention(world,events[cursor++]);}
    void supply(World& world) const {world.environment.temperature=temperature;world.environment.oxygen=oxygen;world.environment.water=water;world.environment.food=world.environment.nutrients=1;world.environment.light=.7f;}
};
struct StudySample {
    double time=0,worldTime=0;size_t cells=0,births=0,deaths=0,mutated=0,invalidChromosomes=0,duplicateIds=0,nonfinite=0;
    long long balance=0;double vitality=0,energy=0,contact=0,proteinMass=0;
    bool coherent() const{return balance==0&&invalidChromosomes==0&&duplicateIds==0&&nonfinite==0;}
    static StudySample measure(const World& world,double time){
        StudySample s;s.time=time;s.worldTime=world.time;s.cells=world.cells.size();s.births=world.births;s.deaths=world.deaths;s.vitality=world.vitality;s.proteinMass=world.physiology.assembly.proteinMass();
        s.balance=static_cast<long long>(s.cells)-1-static_cast<long long>(s.births)+static_cast<long long>(s.deaths);
        std::unordered_set<uint64_t> ids;
        auto same=[](const Chromosome& a,const Chromosome& b){if(a.id!=b.id||a.segments.size()!=b.segments.size())return false;for(size_t i=0;i<a.segments.size();++i)if(a.segments[i].dna!=b.segments[i].dna||a.segments[i].begin!=b.segments[i].begin||a.segments[i].end!=b.segments[i].end)return false;return true;};
        double surface=55;for(const auto& cell:world.cells)surface=std::max(surface,static_cast<double>(cell.y)+cellRadius(cell)*.6);
        for(const auto& cell:world.cells){s.mutated+=cell.mutations>0;s.duplicateIds+=!ids.insert(cell.id).second;
            s.nonfinite+=!std::isfinite(cell.x+cell.y+cell.z+cell.energy+cell.cycle);s.energy+=cell.energy;
            if(world.observationSurface.enabled&&std::abs(cell.y+cellRadius(cell)*.6-surface)<cellRadius(cell)*.65)++s.contact;
            bool valid=cell.chromosomes&&world.sexuality.genome&&cell.chromosomes->pairs.size()==world.sexuality.genome->pairs.size();
            if(valid)for(size_t i=0;i<cell.chromosomes->pairs.size();++i){const auto& current=cell.chromosomes->pairs[i];const auto& founder=world.sexuality.genome->pairs[i];
                valid&=current.maternal.id==founder.maternal.id&&current.maternal.length()==founder.maternal.length()&&same(current.paternal,founder.paternal)&&(cell.mutations>0||same(current.maternal,founder.maternal));}
            s.invalidChromosomes+=!valid;
        }
        if(s.cells){s.energy/=s.cells;s.contact/=s.cells;}return s;
    }
    static const char* header(){return "time,world_time,cells,births,deaths,activity_index,mean_energy,protein_mass,mutated_cells,invalid_chromosome_cells,duplicate_ids,nonfinite_cells,cell_balance_residual,support_contact_fraction\n";}
    void csv(std::ostream& out) const {out<<std::setprecision(10)<<time<<','<<worldTime<<','<<cells<<','<<births<<','<<deaths<<','<<vitality<<','<<energy<<','<<proteinMass<<','<<mutated<<','<<invalidChromosomes<<','<<duplicateIds<<','<<nonfinite<<','<<balance<<','<<contact<<'\n';}
    nlohmann::json json() const{return {{"time",time},{"world_time",worldTime},{"cells",cells},{"births",births},{"deaths",deaths},{"activity_index",vitality},{"mean_energy",energy},{"protein_mass",proteinMass},{"mutated_cells",mutated},{"invalid_chromosome_cells",invalidChromosomes},{"duplicate_ids",duplicateIds},{"nonfinite_cells",nonfinite},{"cell_balance_residual",balance},{"support_contact_fraction",contact},{"software_invariants_passed",coherent()}};}
};
inline std::filesystem::path newStudyDirectory(const std::filesystem::path& root){
    std::filesystem::create_directories(root);
    for(unsigned attempt=0;attempt<100;++attempt){auto path=root/("study-"+std::to_string(std::chrono::system_clock::now().time_since_epoch().count())+"-"+std::to_string(attempt));if(std::filesystem::create_directory(path))return path;}
    throw std::runtime_error("Impossible de creer un dossier d'etude unique.");
}
class StudyRecorder {
    std::ofstream stream;
    uint64_t observedParent=0;
    double lastSample=-1;
public:
    std::deque<StudySample> history;
    std::filesystem::path directory;
    size_t samples=0,violations=0;
    PrimaryStudy protocol;
    bool active=false,replayEquivalent=true;
    double requestedDuration=0;
    void begin(const std::filesystem::path& root,const PrimaryStudy& input,const World& world,bool replay=true){
        if(active)finish(world,"new_initialization");history.clear();samples=violations=0;lastSample=-1;protocol=input;requestedDuration=input.duration;replayEquivalent=replay;observedParent=world.sexuality.parentId;
        directory=newStudyDirectory(root);stream.open(directory/"measurements.csv");if(!stream)throw std::runtime_error("Mesures non inscriptibles.");stream<<StudySample::header();
        std::ofstream manifest(directory/"protocol.json");manifest<<protocol.toJson().dump(2)<<'\n';if(!manifest)throw std::runtime_error("Protocole non inscriptible.");active=true;record(world,0,true);
    }
    void record(const World& world,double time,bool force=false){
        if(!active)return;if(!force&&time-lastSample<protocol.sampleInterval-1.e-6)return;
        auto sample=StudySample::measure(world,time);if(lastSample>=0&&std::abs(time-lastSample)<1.e-9)return;
        sample.csv(stream);stream.flush();if(!stream)throw std::runtime_error("Erreur d'ecriture des mesures.");
        history.push_back(sample);if(history.size()>512)history.pop_front();++samples;violations+=!sample.coherent();lastSample=time;
    }
    void finish(const World& world,const std::string& reason,double elapsed=-1){
        if(!active)return;double time=elapsed>=0?elapsed:std::max(lastSample,static_cast<double>(world.time));record(world,time,true);
        protocol.duration=time;std::ofstream manifest(directory/"protocol.json");manifest<<protocol.toJson().dump(2)<<'\n';if(!manifest)throw std::runtime_error("Protocole final non inscriptible.");
        auto final=StudySample::measure(world,time);std::ofstream report(directory/"summary.json");
        report<<nlohmann::json({{"schema_version",1},{"scope","software_coherence_only_not_biological_viability"},{"termination",reason},{"samples",samples},{"samples_with_invariant_failure",violations},{"final",final.json()},{"units","normalized_model_units_and_simulated_seconds"},{"morphology","fictional_sequence_grammar_not_species_inference"},{"framework","native_Mimir"},{"compiler",__VERSION__},{"restart_checkpoint",false},{"protocol_replay_equivalent",replayEquivalent},{"requested_duration",requestedDuration},{"morphology_and_rates_experimentally_validated",false}}).dump(2)<<'\n';if(!report)throw std::runtime_error("Bilan non inscriptible.");stream.close();active=false;
    }
};
inline nlohmann::json runPrimaryStudy(const PrimaryStudy& protocol,const std::filesystem::path& root){
    protocol.validate();auto batch=newStudyDirectory(root);std::vector<double> cells; nlohmann::json trials=nlohmann::json::array();
    const uint64_t steps=static_cast<uint64_t>(std::llround(protocol.duration/protocol.dt));
    for(size_t replicate=0;replicate<protocol.replicates;++replicate){World world;uint32_t seed=protocol.seed+static_cast<uint32_t>(replicate);protocol.initialize(world,seed);StudyRecorder record;auto trialProtocol=protocol;trialProtocol.seed=seed;size_t cursor=0;protocol.applyEvents(world,0,cursor);record.begin(batch,trialProtocol,world,true);uint64_t completed=0;
        for(uint64_t tick=0;tick<steps&&world.running();++tick){protocol.applyEvents(world,tick*protocol.dt,cursor);protocol.supply(world);world.step(static_cast<float>(protocol.dt));completed=tick+1;record.record(world,completed*protocol.dt);}
        protocol.applyEvents(world,completed*protocol.dt,cursor);
        record.finish(world,world.lifeState==LifeState::VitalFailure?"model_vital_failure":"planned_duration",completed*protocol.dt);cells.push_back(world.cells.size());trials.push_back({{"replicate",replicate},{"seed",seed},{"directory",record.directory.filename().string()},{"final",StudySample::measure(world,world.time).json()}});
    }
    double mean=0;for(double value:cells)mean+=value;mean/=cells.size();double variance=0;for(double value:cells)variance+=(value-mean)*(value-mean);
    nlohmann::json report={{"schema_version",1},{"trials",trials},{"replicates",cells.size()},{"final_cells_mean",mean},{"replicate_spread_is_not_biological_uncertainty",true},{"stochastic_source","mutation; mutation=0 normally yields identical repetitions"},{"directory",batch.string()}};
    report["final_cells_sample_sd"]=cells.size()>1?nlohmann::json(std::sqrt(variance/(cells.size()-1))):nlohmann::json();std::ofstream output(batch/"comparison.json");output<<report.dump(2)<<'\n';if(!output)throw std::runtime_error("Comparaison non inscriptible.");return report;
}
} // namespace evolution
