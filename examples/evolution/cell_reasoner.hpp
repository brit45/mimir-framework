#pragma once
#include "biology_types.hpp"
#include "anatomy_reflection.hpp"
#include "Models/MLP/BasicMLPModel.hpp"
#include "Serialization/Serialization.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <limits>
#include <random>
#include <cstring>
#include <array>
#include <string>

namespace evolution {
struct AssemblyContext {float resourceSupply=1,functionalReserve=1;bool prenatal=false;};
struct DecisionCalibration {
    uint64_t count=0;double absoluteError=0,priorAbsoluteError=0,brier=0;
    float errorEMA=0,priorErrorEMA=0;
    void observe(float error,float priorError,float risk,bool survived){
        ++count;absoluteError+=error;priorAbsoluteError+=priorError;
        float failure=survived?0.f:1.f;brier+=(risk-failure)*(risk-failure);
        if(count==1){errorEMA=error;priorErrorEMA=priorError;}else{errorEMA=.95f*errorEMA+.05f*error;priorErrorEMA=.95f*priorErrorEMA+.05f*priorError;}
    }
    nlohmann::json json() const{return {{"count",count},{"prequential_mae",count?absoluteError/count:0},{"prior_prequential_mae",count?priorAbsoluteError/count:0},{"failure_brier",count?brier/count:0},{"error_ema",errorEMA},{"prior_error_ema",priorErrorEMA}};}
};
struct AssemblyPrediction {float cost=0,energy=0,strain=0;};
struct AssemblyChoice {
    bool divide=false;size_t slot=0;float x=1,y=0,z=0,score=0,baselineCost=0;
    AssemblyPrediction prediction,longPrediction;float risk=.5f,longRisk=.5f,novelty=0,confidence=0;bool usedFallback=true,neuralForecast=false;std::string rationale,target;size_t alternatives=0;
    std::vector<float> input,criticInput,longInput,longCriticInput;
};
struct ReflectionEpisode {
    uint64_t decision=0,parent=0,left=0,right=0;size_t slot=0,alternatives=0;
    float time=0,predictedCost=0,observedCost=0,predictedEnergy=0,observedEnergy=0,predictedStrain=0,observedStrain=0,error=0,risk=0;
    bool reflected=false,survived=false,longReflected=false,longSurvived=false,terminal=false,longTerminal=false;float observedAt=0,longObservedAt=0;
    float longPredictedCost=0,longObservedCost=0,longError=0,novelty=0,confidence=0,longRisk=.5f,longPredictedEnergy=0,longPredictedStrain=0,longObservedEnergy=0,longObservedStrain=0,score=0,priorBestCost=0;std::vector<float> input;bool usedFallback=true,neuralForecast=false;std::string rationale,target,verdict;
};
class CellAssemblyReasoner {
public:
    static constexpr int inputDim=27,criticInputDim=31,transitionOutputDim=6;
    static constexpr const char* priorId="assembly_energy_strain_v1";
    static constexpr const char* objectiveId="bounded_strain_energy_lineage_v1";
private:
    static constexpr int inputs=inputDim,criticInputs=criticInputDim;
    struct Baseline {
        BasicMLPModel model;
        Baseline() {
            build(model,inputs,24,transitionOutputDim,4817);
            // Identity to the declared prior at startup: learn only observed residuals.
            auto& output=model.getMutableLayers().back();
            std::fill(output.getWeights(),output.getWeights()+output.getWeightsSize(),0.f);
        }
    };
    static void build(BasicMLPModel& model,int in,int hidden,int out,unsigned seed) {
        BasicMLPModel::Config cfg;cfg.input_dim=in;cfg.hidden_dim=hidden;cfg.output_dim=out;cfg.hidden_layers=1;
        model.buildFromConfig(cfg);model.allocateParams();model.initializeWeights("xavier",seed);
    }
    static Baseline& baseline(){static Baseline base;return base;}
    static float clamp(float x){return std::clamp(x,0.f,1.f);}
    static AssemblyPrediction analytical(const std::vector<float>& x) {
        // A declared simulator prior, now using the same cost definition as observation.
        float horizon=x.back();
        float energy=clamp(.72f*x[4]+.22f*x[5]-.08f*x[9]-.08f*x[7]-.2f*x[6]
                           -.1f*horizon*(1-x[22])-.08f*horizon*(1-x[23]));
        float strain=clamp(.4f*x[7]+.35f*x[9]*(1-.5f*x[13])+.15f*(1-x[13])-.1f*x[10]);
        bool viable=x[5]>=.2f&&x[6]<.8f&&x[22]>=.2f&&x[23]>=.15f;
        return {outcomeCost(energy,strain,viable),energy,strain};
    }
    static bool vital(OrganId id){return id==OrganId::Heart || id==OrganId::Lungs || id==OrganId::Gills || id==OrganId::Vessels;}
    std::unique_ptr<BasicMLPModel> transition,reflection;
    Optimizer transitionOptimizer,reflectionOptimizer;
    struct Pending {uint64_t decision=0;float due=0;bool longTerm=false;ReflectionEpisode snapshot;
        std::vector<float> input,criticInput;std::vector<uint64_t> leftBranch,rightBranch;};
    struct Experience {std::vector<float> input,criticInput,target;float risk=0,priority=1;};
    std::deque<Pending> pending;
    std::deque<Experience> memory;
    size_t replayCursor=0;
    static bool finite(const std::vector<float>& values){return std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);});}
    float trust(const std::vector<float>& input,bool longTerm) const {
        const auto& c=longTerm?longCalibration:shortCalibration;
        if(!neuralRanking||c.count<8)return 0;
        float skill=clamp((c.priorErrorEMA-c.errorEMA)/std::max(.05f,c.priorErrorEMA));
        return .3f*static_cast<float>(c.count)/(c.count+24.f)*skill*(1-novelty(input));
    }

    float novelty(const std::vector<float>& input) const {
        float distance=1;
        for(const auto& sample:memory){float total=0;for(size_t i=0;i<input.size();++i)total+=std::abs(input[i]-sample.input[i]);distance=std::min(distance,total/input.size());}
        return distance;
    }
    void learn(Experience& sample) {
        if(!learningEnabled)return;
        auto prediction=transition->forwardPass(sample.input,false);float error=0;
        if(prediction.size()!=transitionOutputDim||!finite(prediction)){++rejectedUpdates;return;}
        const size_t offset=sample.input.back()>.5f?3:0;
        auto prior=analytical(sample.input);const std::vector<float> priorValues={prior.cost,prior.energy,prior.strain};
        for(size_t i=0;i<3;++i)error+=std::abs(clamp(priorValues[i]+prediction[offset+i])-sample.target[i])/3;
        auto failure=reflection->forwardPass(sample.criticInput,false);
        if(failure.size()!=1||!finite(failure)){++rejectedUpdates;return;}
        sample.priority=error+.35f*std::abs(clamp(failure[0])-sample.risk);
        std::vector<std::vector<float>> backup;
        for(auto* model:{transition.get(),reflection.get()})for(const auto& layer:model->getLayers()){if(layer.getWeightsSize())backup.emplace_back(layer.getWeights(),layer.getWeights()+layer.getWeightsSize());else backup.emplace_back();}
        auto residualTarget=prediction;for(size_t i=0;i<3;++i)residualTarget[offset+i]=sample.target[i]-priorValues[i];
        auto a=transition->trainStep(sample.input,residualTarget,transitionOptimizer,.012f);
        auto b=reflection->trainStep(sample.criticInput,{sample.risk},reflectionOptimizer,.012f);
        bool valid=std::isfinite(a.loss+a.grad_norm+b.loss+b.grad_norm);
        for(auto* model:{transition.get(),reflection.get()})for(const auto& layer:model->getLayers())for(size_t i=0;i<layer.getWeightsSize();++i)valid&=std::isfinite(layer.getWeights()[i]);
        if(!valid){size_t i=0;for(auto* model:{transition.get(),reflection.get()})for(auto& layer:model->getMutableLayers()){if(layer.getWeightsSize())std::copy(backup[i].begin(),backup[i].end(),layer.getWeights());++i;}++rejectedUpdates;return;}
        onlineUpdates+=2;
    }

public:
    AnatomyReflection anatomy;
    std::deque<ReflectionEpisode> episodes;
    uint64_t decisions=0,reflections=0,waits=0,onlineUpdates=0,longReflections=0,replays=0;
    size_t memorySize() const{return memory.size();}
    size_t pendingSize() const{return pending.size();}
    float errorEMA=0;
    uint64_t initialWeightsHash=0;
    bool enabled=true,neuralRanking=true,learningEnabled=true;
    DecisionCalibration shortCalibration,longCalibration;
    uint64_t rulesFallbacks=0,neuralUses=0,neuralEvaluations=0,rejectedUpdates=0;
    float lastConfidence=0;std::string lastRationale,loadedFrom;
    double observedCostSum=0;uint64_t observedSurvivals=0;
    static float outcomeCost(float energy,float strain,bool survived){return clamp(.5f*strain+.35f*(1-energy)+(survived?0.f:.5f));}
    static std::vector<std::string> featureNames(){return {"growth","adhesion","movement","efficiency","parent_energy","parent_oxygen","parent_damage","parent_strain","population_completion","target_distance","target_neighbours","organ_need","vital_organ","division_alignment","division_action","next_vacancy_distance","actin","microtubules","local_energy","local_oxygen","local_damage","local_tissue_match","resource_supply","functional_reserve","prenatal","tissue_completion","horizon_over_4_seconds"};}

    static std::vector<std::string> criticFeatureNames(){auto names=featureNames();for(const char* name:{"predicted_cost","predicted_energy","predicted_strain","past_error_ema"})names.emplace_back(name);return names;}

    uint64_t weightsFingerprint() const {
        return fingerprint(transition.get(),reflection.get());
    }
    static uint64_t fingerprint(const BasicMLPModel* a,const BasicMLPModel* b) {
        uint64_t hash=1469598103934665603ull;
        for(const auto* model:{a,b})if(model)for(const auto& layer:model->getLayers())for(size_t i=0;i<layer.getWeightsSize();++i){uint32_t bits=0;float value=layer.getWeights()[i];std::memcpy(&bits,&value,sizeof(bits));hash^=bits;hash*=1099511628211ull;}
        return hash;
    }
    std::vector<float> auditPrediction(){if(!transition)return {};return transition->forwardPass(std::vector<float>(inputs,.5f),false);}
    std::vector<float> auditReflectionPrediction(){if(!reflection)return {};return reflection->forwardPass(std::vector<float>(criticInputs,.5f),false);}

    void load(const std::filesystem::path& path) {
        if(!transition||!reflection||decisions||!pending.empty()||!memory.empty())throw std::runtime_error("Charger le raisonneur avant la premiere decision d'un nouveau sujet.");
        std::ifstream stream(path/"reasoning.json");if(!stream)throw std::runtime_error("Rapport du raisonneur introuvable.");json report;stream>>report;
        if(report.at("schema_version")!=5||report.at("input_dim")!=inputs||report.at("critic_input_dim")!=criticInputs||report.at("input_features")!=featureNames()||report.at("critic_input_features")!=criticFeatureNames()||report.at("prior_id")!=priorId||report.at("objective_id")!=objectiveId||report.at("critic_target")!="binary_lineage_failure"||report.at("transition_target")!="observed_outcome_minus_prior"||report.at("transition_output_dim")!=transitionOutputDim||report.at("transition_hidden_dim")!=24||report.at("critic_hidden_dim")!=12)throw std::invalid_argument("Raisonneur incompatible : architecture, entrees ou cible differente (version 5 requise).");
        auto a=std::make_unique<BasicMLPModel>(),b=std::make_unique<BasicMLPModel>();build(*a,inputs,24,transitionOutputDim,4817);build(*b,criticInputs,12,1,8911);
        auto signature=[](const BasicMLPModel& model){json result=json::array();for(const auto& l:model.getLayers())result.push_back({l.name,l.type,l.inputs,l.output,l.in_features,l.out_features,l.getWeightsSize()});return result;};
        auto expectedA=signature(*a),expectedB=signature(*b);
        Mimir::Serialization::LoadOptions options;options.format=Mimir::Serialization::CheckpointFormat::RawFolder;options.load_tokenizer=false;options.load_encoder=false;options.load_optimizer=false;std::string error;
        if(!Mimir::Serialization::load_checkpoint(*a,(path/"transition").string(),options,&error)||!Mimir::Serialization::load_checkpoint(*b,(path/"reflection").string(),options,&error))throw std::runtime_error("Chargement du raisonneur : "+error);
        if(signature(*a)!=expectedA||signature(*b)!=expectedB||fingerprint(a.get(),b.get())!=report.at("weights_fingerprint").get<uint64_t>())throw std::invalid_argument("Raisonneur : topologie ou poids incoherents avec le rapport.");
        for(const auto* model:{a.get(),b.get()})for(const auto& layer:model->getLayers())for(size_t i=0;i<layer.getWeightsSize();++i)if(!std::isfinite(layer.getWeights()[i]))throw std::invalid_argument("Poids de raisonneur non finis.");
        auto ya=a->forwardPass(std::vector<float>(inputs,.5f),false),yb=b->forwardPass(std::vector<float>(criticInputs,.5f),false);
        if(ya.size()!=transitionOutputDim||yb.size()!=1||!finite(ya)||!finite(yb))throw std::invalid_argument("Sorties du raisonneur incompatibles.");
        if(report.contains("anatomy_generator")){AnatomyReflection loaded;loaded.reset(true);loaded.load(path/"anatomy");anatomy=std::move(loaded);}
        transition=std::move(a);reflection=std::move(b);loadedFrom=path.string();initialWeightsHash=weightsFingerprint();
        // Only weights transfer. New trajectory: no old descendants, replay or confidence.
    }
    void reset(bool animalModel) {
        anatomy.reset(animalModel);
        observedCostSum=0;observedSurvivals=0;shortCalibration={};longCalibration={};rulesFallbacks=neuralUses=neuralEvaluations=rejectedUpdates=0;lastConfidence=0;lastRationale.clear();loadedFrom.clear();
        episodes.clear();pending.clear();memory.clear();replayCursor=0;decisions=reflections=waits=onlineUpdates=longReflections=replays=0;errorEMA=0;initialWeightsHash=0;transition.reset();reflection.reset();
        transitionOptimizer=Optimizer{};reflectionOptimizer=Optimizer{};
        transitionOptimizer.type=reflectionOptimizer.type=OptimizerType::SGD;
        transitionOptimizer.decay_strategy=reflectionOptimizer.decay_strategy=LRDecayStrategy::NONE;
        if(!animalModel)return;
        auto& base=baseline();
        transition=std::make_unique<BasicMLPModel>();build(*transition,inputs,24,transitionOutputDim,4817);
        for(size_t i=0;i<transition->getLayers().size();++i){auto& target=transition->getMutableLayers()[i];const auto& source=base.model.getLayers()[i];if(target.getWeightsSize())std::copy(source.getWeights(),source.getWeights()+source.getWeightsSize(),target.getWeights());}
        reflection=std::make_unique<BasicMLPModel>();build(*reflection,criticInputs,12,1,8911);
        auto& output=reflection->getMutableLayers().back();std::fill(output.getWeights(),output.getWeights()+output.getWeightsSize(),0.f);if(output.getWeightsSize())output.getWeights()[output.getWeightsSize()-1]=.5f;
        transition->setName("CellAssemblyReasoner/transition");reflection->setName("CellAssemblyReasoner/reflection");
        transition->modelConfig["training_scope"]="observed_simulation_outcome_residuals_over_declared_prior";
        reflection->modelConfig["training_scope"]="observed_binary_lineage_loss_not_prediction_error";
        transition->modelConfig["input_features"]=featureNames();transition->modelConfig["observation_horizons_seconds"]={.5f,4.f};initialWeightsHash=weightsFingerprint();
    }
    template<class Cell,class Sites,class Occupancy,class Cells,class Physiology>
    AssemblyChoice choose(const Cell& parent,const Sites& sites,const Occupancy& occupied,const Cells& cells,const Physiology& physiology,bool adult,AssemblyContext context={}) {
        AssemblyChoice best;best.score=std::numeric_limits<float>::infinity();lastConfidence=0;
        auto wait=[&](const char* why){++waits;lastRationale=why;best.rationale=why;return best;};
        if(!transition||!enabled)return wait("Raisonneur inactif");
        if(occupied.size()!=sites.size())throw std::invalid_argument("Occupation incompatible avec les sites.");
        if(!std::isfinite(context.resourceSupply+context.functionalReserve)||context.resourceSupply<0||context.resourceSupply>1||context.functionalReserve<0||context.functionalReserve>1)throw std::invalid_argument("Contexte de decision invalide.");
        if(pending.size()>=512)return wait("Attente : file d'observations pleine");
        if(!std::isfinite(parent.energy+parent.oxygen+parent.damage+parent.mechanicalStrain))return wait("Attente : etat cellulaire non fini");
        if(parent.energy<=.3f||parent.oxygen<.2f||parent.damage>=.8f||context.resourceSupply<.2f||context.functionalReserve<.15f||(parent.tissue!=Tissue::Microbial&&(parent.actin<.25f||parent.microtubules<.25f)))return wait("Attente : energie, oxygene ou reserve insuffisants");
        std::vector<std::pair<float,size_t>> slots;
        for(size_t i=0;i<sites.size();++i)if(!occupied[i]&&(!adult||parent.lineage==Lineage::Any||parent.lineage==sites[i].lineage)){
            float dx=sites[i].x-parent.x,dy=sites[i].y-parent.y,dz=sites[i].z-parent.z;float d=dx*dx+dy*dy+dz*dz;if(std::isfinite(d))slots.push_back({d,i});}
        if(slots.empty())return wait("Attente : aucun site compatible avec le lignage");
        std::sort(slots.begin(),slots.end());if(slots.size()>8)slots.resize(8);
        struct Candidate {size_t slot;float x,y,z;std::vector<float> input;AssemblyPrediction prior;};
        std::vector<Candidate> candidates;float baselineCost=1;
        for(auto entry:slots){size_t slot=entry.second;const auto& target=sites[slot];
            float distance=std::sqrt(entry.first),dx=target.x-parent.x,dy=target.y-parent.y,dz=target.z-parent.z,length=std::max(1.f,distance);
            float directions[3][3]={{parent.polarityX,parent.polarityY,parent.polarityZ},{dx/length,dy/length,dz/length},{-dy/length,dx/length,.2f}};
            float neighbours=0,nextDistance=1,localEnergy=0,localOxygen=0,localDamage=0,localMatch=0;size_t localCount=0,tissueCells=0,tissueSites=0;
            for(size_t j=0;j<sites.size();++j){tissueSites+=sites[j].tissue==target.tissue;if(j==slot)continue;
                float x=sites[j].x-target.x,y=sites[j].y-target.y,z=sites[j].z-target.z,d=std::sqrt(x*x+y*y+z*z);
                if(occupied[j]&&d<30)++neighbours;
                if(!occupied[j])nextDistance=std::min(nextDistance,d/160);}
            for(const auto& c:cells){tissueCells+=c.tissue==target.tissue;float x=c.x-target.x,y=c.y-target.y,z=c.z-target.z;
                if(x*x+y*y+z*z<=1600){++localCount;localEnergy+=clamp(c.energy/1.5f);localOxygen+=clamp(c.oxygen);localDamage+=clamp(c.damage);localMatch+=c.tissue==target.tissue;}}
            float n=static_cast<float>(std::max(size_t(1),localCount));
            for(auto& direction:directions){float norm=std::sqrt(direction[0]*direction[0]+direction[1]*direction[1]+direction[2]*direction[2]);if(!std::isfinite(norm))continue;if(norm<.01f){direction[0]=1;direction[1]=direction[2]=0;norm=1;}
                for(float& v:direction)v/=norm;
                float alignment=distance>1?clamp((direction[0]*dx+direction[1]*dy+direction[2]*dz)/distance):1;
                std::vector<float> input={parent.traits.growth,parent.traits.adhesion,parent.traits.movement,parent.traits.efficiency,clamp(parent.energy/1.5f),clamp(parent.oxygen),clamp(parent.damage),clamp(parent.mechanicalStrain),clamp(static_cast<float>(cells.size())/std::max(size_t(1),sites.size())),clamp(distance/160),clamp(neighbours/12),clamp(1-physiology.activity(target.organ)),vital(target.organ)?1.f:0.f,alignment,1,clamp(nextDistance),clamp(parent.actin/1.5f),clamp(parent.microtubules/1.5f),localEnergy/n,localOxygen/n,localDamage/n,localMatch/n,context.resourceSupply,context.functionalReserve,context.prenatal?1.f:0.f,clamp(static_cast<float>(tissueCells)/std::max(size_t(1),tissueSites)),.125f};
                if(!finite(input))continue;
                auto prior=analytical(input);baselineCost=std::min(baselineCost,prior.cost);candidates.push_back({slot,direction[0],direction[1],direction[2],std::move(input),prior});
            }
        }
        for(auto& candidate:candidates){if(candidate.prior.cost>baselineCost+.04f)continue;
            auto input=candidate.input,longInput=input;longInput.back()=1;
            auto priorLong=analytical(longInput);std::vector<float> prediction={candidate.prior.cost,candidate.prior.energy,candidate.prior.strain},longPrediction={priorLong.cost,priorLong.energy,priorLong.strain};
            bool valid=neuralRanking;
            if(neuralRanking){prediction=transition->forwardPass(input,false);longPrediction=transition->forwardPass(longInput,false);neuralEvaluations+=2;valid=prediction.size()==transitionOutputDim&&longPrediction.size()==transitionOutputDim&&finite(prediction)&&finite(longPrediction);if(valid){prediction={prediction[0],prediction[1],prediction[2]};longPrediction={longPrediction[3],longPrediction[4],longPrediction[5]};}}
            if(!valid){prediction={candidate.prior.cost,candidate.prior.energy,candidate.prior.strain};longPrediction={priorLong.cost,priorLong.energy,priorLong.strain};}else{
                prediction[0]+=candidate.prior.cost;prediction[1]+=candidate.prior.energy;prediction[2]+=candidate.prior.strain;
                longPrediction[0]+=priorLong.cost;longPrediction[1]+=priorLong.energy;longPrediction[2]+=priorLong.strain;
            }
            for(auto& v:prediction)v=clamp(v);
            for(auto& v:longPrediction)v=clamp(v);
            auto criticInput=input;criticInput.insert(criticInput.end(),prediction.begin(),prediction.end());criticInput.push_back(errorEMA);
            auto longCriticInput=longInput;longCriticInput.insert(longCriticInput.end(),longPrediction.begin(),longPrediction.end());longCriticInput.push_back(errorEMA);
            float risk=.5f,longRisk=.5f;
            if(valid){auto a=reflection->forwardPass(criticInput,false),b=reflection->forwardPass(longCriticInput,false);neuralEvaluations+=2;
                if(a.size()!=1||b.size()!=1||!finite(a)||!finite(b))valid=false;else{risk=clamp(a[0]);longRisk=clamp(b[0]);}}
            float shortTrust=valid?trust(input,false):0,longTrust=valid?trust(longInput,true):0;
            float confidence=.35f*shortTrust+.65f*longTrust;
            float priority=.03f*input[11]+.02f*input[12];
            float score=candidate.prior.cost-priority+shortTrust*.35f*(prediction[0]-candidate.prior.cost)+longTrust*.65f*(longPrediction[0]-priorLong.cost)+confidence*.15f*(.35f*risk+.65f*longRisk);
            if(score<best.score){best.divide=true;best.slot=candidate.slot;best.x=candidate.x;best.y=candidate.y;best.z=candidate.z;best.score=score;best.baselineCost=baselineCost;best.prediction={prediction[0],prediction[1],prediction[2]};best.longPrediction={longPrediction[0],longPrediction[1],longPrediction[2]};best.risk=risk;best.longRisk=longRisk;best.novelty=novelty(input);best.confidence=confidence;best.usedFallback=confidence<=0;best.neuralForecast=valid;best.target=organName(sites[candidate.slot].organ);
                best.rationale=!neuralRanking?"Regles seules : comparaison physiologique":!valid?"Repli : prediction non finie ou incompatible":confidence<=0?"Prudence : gain NN non etabli sur les bilans observes":"Classement NN borne par le gain observe et le contexte";
                best.input=std::move(input);best.longInput=std::move(longInput);best.criticInput=std::move(criticInput);best.longCriticInput=std::move(longCriticInput);}
        }
        best.alternatives=candidates.size();if(!best.divide)return wait("Attente : aucun candidat numeriquement valide");
        if(best.usedFallback)++rulesFallbacks;else ++neuralUses;lastConfidence=best.confidence;lastRationale=best.rationale;return best;
    }
    void commit(const AssemblyChoice& choice,uint64_t parent,uint64_t left,uint64_t right,float time) {
        if(!choice.divide||choice.input.size()!=inputs||choice.longInput.size()!=inputs||choice.criticInput.size()!=criticInputs||choice.longCriticInput.size()!=criticInputs)
            throw std::invalid_argument("Decision de reflexion incomplete.");
        // Replace a divided descendant by its daughters in every still-active branch.
        for(auto& event:pending)for(auto* branch:{&event.leftBranch,&event.rightBranch}){
            auto found=std::find(branch->begin(),branch->end(),parent);
            if(found!=branch->end()){branch->erase(found);branch->push_back(left);branch->push_back(right);}
        }
        ++decisions;ReflectionEpisode episode;episode.decision=decisions;episode.parent=parent;episode.left=left;episode.right=right;episode.slot=choice.slot;episode.alternatives=choice.alternatives;episode.time=time;
        episode.predictedCost=choice.prediction.cost;episode.predictedEnergy=choice.prediction.energy;episode.predictedStrain=choice.prediction.strain;episode.risk=choice.risk;
        episode.longRisk=choice.longRisk;episode.longPredictedEnergy=choice.longPrediction.energy;episode.longPredictedStrain=choice.longPrediction.strain;episode.input=choice.input;episode.score=choice.score;episode.priorBestCost=choice.baselineCost;episode.longPredictedCost=choice.longPrediction.cost;episode.novelty=choice.novelty;episode.confidence=choice.confidence;episode.usedFallback=choice.usedFallback;episode.rationale=choice.rationale;episode.neuralForecast=choice.neuralForecast;episode.target=choice.target;
        episode.verdict=choice.input[12]>.5f?"Former un organe vital incomplet":"Etendre un tissu compatible et continu";
        episodes.push_back(episode);
        for(bool longTerm:{false,true}){Pending event;event.decision=decisions;event.due=time+(longTerm?4.f:.5f);event.longTerm=longTerm;event.snapshot=episode;
            if(longTerm){event.snapshot.predictedCost=choice.longPrediction.cost;event.snapshot.predictedEnergy=choice.longPrediction.energy;event.snapshot.predictedStrain=choice.longPrediction.strain;event.snapshot.risk=choice.longRisk;}
            event.input=longTerm?choice.longInput:choice.input;event.criticInput=longTerm?choice.longCriticInput:choice.criticInput;
            event.leftBranch={left};event.rightBranch={right};pending.push_back(std::move(event));}
        while(episodes.size()>128)episodes.pop_front();
    }
    template<class Cells,class Sites> void observe(float time,const Cells& cells,const Sites& sites,bool terminal=false) {
        if(!transition||!reflection)return;
        while(!pending.empty()){
            auto ready=std::min_element(pending.begin(),pending.end(),[](const Pending& a,const Pending& b){return a.due<b.due;});
            if(ready->due>time&&!terminal)break;
            auto event=std::move(*ready);pending.erase(ready);auto measured=event.snapshot;
            size_t leftCount=0,rightCount=0,count=0;float energy=0,strain=0;
            for(const auto& cell:cells){if(terminal)break;bool left=std::find(event.leftBranch.begin(),event.leftBranch.end(),cell.id)!=event.leftBranch.end();
                bool right=std::find(event.rightBranch.begin(),event.rightBranch.end(),cell.id)!=event.rightBranch.end();
                if(!left&&!right)continue;
                leftCount+=left;rightCount+=right;++count;energy+=clamp(cell.energy/1.5f);
                if(left)strain+=clamp(cell.mechanicalStrain);
                else if(measured.slot<sites.size()){const auto& target=sites[measured.slot];float dx=cell.x-target.x,dy=cell.y-target.y,dz=cell.z-target.z;strain+=clamp(std::sqrt(dx*dx+dy*dy+dz*dz)/160);}
            }
            measured.survived=leftCount>0&&rightCount>0;
            if(count){energy/=count;strain/=count;}else strain=1;
            float cost=outcomeCost(energy,strain,measured.survived);
            float error=(std::abs(cost-measured.predictedCost)+std::abs(energy-measured.predictedEnergy)+std::abs(strain-measured.predictedStrain))/3;
            auto episode=std::find_if(episodes.begin(),episodes.end(),[&](const ReflectionEpisode& e){return e.decision==event.decision;});
            if(episode!=episodes.end()){
                if(event.longTerm){episode->longTerminal=terminal;episode->longObservedAt=time;episode->longReflected=true;episode->longSurvived=measured.survived;episode->longObservedCost=cost;episode->longObservedEnergy=energy;episode->longObservedStrain=strain;episode->longError=error;}
                else{episode->terminal=terminal;episode->observedAt=time;episode->reflected=true;episode->survived=measured.survived;episode->observedEnergy=energy;episode->observedStrain=strain;episode->observedCost=cost;episode->error=error;}
                episode->verdict=terminal?"Arret vital : fermeture de l'episode en etat absorbant":measured.survived?(error>.2f?"Ecart observe : prevision corrigee":"Descendance maintenue : prevision recalibree"):"Branche perdue : risque appris a partir de l'echec";
            }
            auto prior=analytical(event.input);
            float priorError=(std::abs(cost-prior.cost)+std::abs(energy-prior.energy)+std::abs(strain-prior.strain))/3;
            if(measured.neuralForecast){(event.longTerm?longCalibration:shortCalibration).observe(error,priorError,measured.risk,measured.survived);errorEMA=.9f*errorEMA+.1f*error;}
            observedCostSum+=cost;observedSurvivals+=measured.survived;
            Experience sample{event.input,event.criticInput,{cost,energy,strain},measured.survived?0.f:1.f,error};
            learn(sample);memory.push_back(std::move(sample));if(memory.size()>256)memory.pop_front();
            ++reflections;if(event.longTerm)++longReflections;
            // One cyclic review for coverage, then one high-error review for correction.
            if(!learningEnabled)continue;
            size_t cyclic=replayCursor++%memory.size();learn(memory[cyclic]);++replays;
            if(memory.size()>1){size_t priority=cyclic==0?1:0;
                for(size_t i=0;i<memory.size();++i)if(i!=cyclic&&memory[i].priority>memory[priority].priority)priority=i;
                learn(memory[priority]);++replays;}
        }
    }
    json metrics() const {
        return {{"anatomy_generator",anatomy.metrics()},{"schema_version",5},{"weights_fingerprint",weightsFingerprint()},{"observed_mean_cost",reflections?observedCostSum/reflections:0},{"observed_survival_fraction",reflections?static_cast<double>(observedSurvivals)/reflections:0},{"survival_metric_scope","descendant_branches_at_observed_horizons_not_subject_lifetime"},{"input_dim",inputs},{"critic_input_dim",criticInputs},{"time_unit","simulation_seconds"},{"prior_id",priorId},{"objective_id",objectiveId},{"input_features",featureNames()},{"critic_input_features",criticFeatureNames()},{"critic_target","binary_lineage_failure"},{"transition_target","observed_outcome_minus_prior"},{"initialization","zero_residual_no_synthetic_pretraining"},{"transition_output_dim",transitionOutputDim},{"transition_hidden_dim",24},{"critic_hidden_dim",12},{"short_calibration",shortCalibration.json()},{"long_calibration",longCalibration.json()},{"rules_fallbacks",rulesFallbacks},{"neural_uses",neuralUses},{"neural_forward_calls",neuralEvaluations},{"rejected_updates",rejectedUpdates},{"neural_ranking",neuralRanking},{"learning_enabled",learningEnabled},{"loaded_from",loadedFrom},{"last_influence",lastConfidence},{"observation_horizons_seconds",{.5f,4.f}},{"memory_size",memory.size()},{"pending_observations",pending.size()},{"long_reflections",longReflections},{"replays",replays},{"scope","observed_simulation_feedback_with_declared_prior_not_biological_validation"},{"decisions",decisions},{"reflections",reflections},{"online_updates",onlineUpdates},{"error_ema",errorEMA}};
    }
    void save(const std::filesystem::path& path) {
        if(!transition || !reflection)throw std::runtime_error("Le raisonneur n'est pas initialise pour ce cycle.");
        std::filesystem::create_directories(path);anatomy.save(path/"anatomy");
        Mimir::Serialization::SaveOptions options;options.format=Mimir::Serialization::CheckpointFormat::RawFolder;options.save_tokenizer=false;options.save_encoder=false;options.save_optimizer=true;options.include_git_info=false;
        transition->setSerializedOptimizer(transitionOptimizer);reflection->setSerializedOptimizer(reflectionOptimizer);std::string error;
        if(!Mimir::Serialization::save_checkpoint(*transition,(path/"transition").string(),options,&error) || !Mimir::Serialization::save_checkpoint(*reflection,(path/"reflection").string(),options,&error))throw std::runtime_error("Export raisonneur : "+error);
        json report=metrics();report["episodes"]=json::array();
        auto measured=[](bool known,float value){return known?json(value):json(nullptr);};
        for(const auto& e:episodes)report["episodes"].push_back({{"id",e.decision},{"parent",e.parent},{"time",e.time},{"input",e.input},{"score",e.score},{"best_prior_cost",e.priorBestCost},{"predicted_failure_probability",e.risk},{"long_predicted_failure_probability",e.longRisk},{"target",e.target},{"slot",e.slot},{"alternatives",e.alternatives},{"predicted_cost",e.predictedCost},{"observed_cost",measured(e.reflected,e.observedCost)},{"predicted_strain",e.predictedStrain},{"observed_strain",measured(e.reflected,e.observedStrain)},{"long_predicted_energy",e.longPredictedEnergy},{"long_predicted_strain",e.longPredictedStrain},{"long_observed_energy",measured(e.longReflected,e.longObservedEnergy)},{"long_observed_strain",measured(e.longReflected,e.longObservedStrain)},{"predicted_energy",e.predictedEnergy},{"observed_energy",measured(e.reflected,e.observedEnergy)},{"terminal",e.terminal},{"long_terminal",e.longTerminal},{"observed_at",measured(e.reflected,e.observedAt)},{"long_observed_at",measured(e.longReflected,e.longObservedAt)},{"reflected",e.reflected},{"survived",e.survived},{"prediction_error",measured(e.reflected,e.error)},{"long_reflected",e.longReflected},{"long_survived",e.longSurvived},{"long_predicted_cost",e.longPredictedCost},{"long_observed_cost",measured(e.longReflected,e.longObservedCost)},{"long_prediction_error",measured(e.longReflected,e.longError)},{"novelty",e.novelty},{"confidence",e.confidence},{"used_rules_fallback",e.usedFallback},{"neural_forecast",e.neuralForecast},{"decision_rationale",e.rationale},{"verdict",e.verdict}});
        std::ofstream stream(path/"reasoning.json");stream<<report.dump(2);if(!stream)throw std::runtime_error("Rapport du raisonneur illisible en sortie.");
    }
};
} // namespace evolution
