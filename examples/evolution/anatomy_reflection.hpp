#pragma once
#include "anatomy_plan.hpp"
#include "anatomy_architectures.hpp"
#include "Models/MLP/BasicMLPModel.hpp"
#include "Serialization/Serialization.hpp"
#include <memory>
#include <filesystem>
#include <fstream>
#include <cstring>

namespace evolution {
class AnatomyReflection {
    std::unique_ptr<BasicMLPModel> proposer;
    Optimizer optimizer;
    float nextTime=0;
    static bool finite(const std::vector<float>& y){return std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);});}
    static std::unique_ptr<BasicMLPModel> build(){
        auto model=std::make_unique<BasicMLPModel>();BasicMLPModel::Config cfg;cfg.input_dim=inputDim;cfg.hidden_dim=32;cfg.hidden_layers=1;cfg.output_dim=8;
        model->buildFromConfig(cfg);model->allocateParams();model->initializeWeights("xavier",70921);
        auto& output=model->getMutableLayers().back();std::fill(output.getWeights(),output.getWeights()+output.getWeightsSize(),0.f);
        for(size_t i=output.getWeightsSize()-8;i<output.getWeightsSize();++i)output.getWeights()[i]=.5f;
        model->setName("AnatomyReflection/sequence_conditioned_proposer");
        model->modelConfig["training_scope"]="imitate_best_measured_geometric_search_candidate_not_biological_ground_truth";
        return model;
    }
public:
    static constexpr int inputDim=32+organismCount;
    static std::vector<std::string> featureNames(){
        std::vector<std::string> names;
        for(int i=0;i<8;++i)names.push_back("genome_feature_"+std::to_string(i));
        for(int i=0;i<16;++i)names.push_back("gc_position_bin_"+std::to_string(i));
        for(const auto* name:{"expressed_growth","expressed_adhesion","expressed_movement","expressed_efficiency","mean_energy","mean_oxygen","mean_damage","population_completion"})names.emplace_back(name);
        for(size_t i=0;i<organismCount;++i)names.push_back(std::string("reference_species_")+organismKey(static_cast<Organism>(i)));
        return names;
    }
    AnatomyArchitectures architectures;
    DetailedAnatomyPlan plan;
    uint64_t searches=0,evaluations=0,updates=0,neuralProposals=0,neuralSelections=0;
    float beforeCost=0,afterCost=0,lastLoss=0,measuredGain=0;std::string loadedFrom;
    nlohmann::json history=nlohmann::json::array();
    void reset(bool applicable){proposer.reset();plan={};nextTime=0;searches=evaluations=updates=neuralProposals=neuralSelections=0;beforeCost=afterCost=lastLoss=measuredGain=0;history=nlohmann::json::array();loadedFrom.clear();
        optimizer=Optimizer{};optimizer.type=OptimizerType::SGD;optimizer.decay_strategy=LRDecayStrategy::NONE;architectures=AnatomyArchitectures{};if(applicable){proposer=build();architectures.reset(inputDim);}}
    uint64_t fingerprint() const {
        uint64_t hash=1469598103934665603ull;if(!proposer)return 0;
        for(const auto& layer:proposer->getLayers())for(size_t i=0;i<layer.getWeightsSize();++i){uint32_t bits=0;float v=layer.getWeights()[i];std::memcpy(&bits,&v,sizeof(v));hash^=bits;hash*=1099511628211ull;}
        return hash;
    }
    template<class World> static std::vector<float> features(const World& world){
        std::vector<float> x(world.foundingGenome.features.begin(),world.foundingGenome.features.end());
        for(size_t i=0;i<16;++i)x.push_back(world.foundingGenome.positionFeatures[i*4+1]+world.foundingGenome.positionFeatures[i*4+2]);
        std::array<float,4> traits{};float energy=0,oxygen=0,damage=0;
        for(const auto& c:world.cells){traits[0]+=c.traits.growth;traits[1]+=c.traits.adhesion;traits[2]+=c.traits.movement;traits[3]+=c.traits.efficiency;energy+=c.energy/1.5f;oxygen+=c.oxygen;damage+=c.damage;}
        float n=std::max(size_t(1),world.cells.size());for(float t:traits)x.push_back(t/n);
        x.push_back(energy/n);x.push_back(oxygen/n);x.push_back(damage/n);x.push_back(static_cast<float>(world.cells.size())/std::max(size_t(1),world.body.size()));
        for(size_t i=0;i<organismCount;++i)x.push_back(i==static_cast<size_t>(world.kind)?1.f:0.f);
        return x;
    }
    template<class World> void update(const World& world,bool neural,bool learning){
        if(!proposer||!animal(world.kind)||world.cells.size()<32)return;
        architectures.observe(world,plan.parameters,neural,learning);
        if(world.time<nextTime)return;
        nextTime=world.time+8;auto x=features(world);if(x.size()!=inputDim||!finite(x))throw std::runtime_error("Entrees anatomiques invalides.");
        AnatomyParameters baseline=plan.parameters;auto best=generateAnatomyPlan(world,baseline);beforeCost=best.cost;
        bool selectedNeural=false;
        auto score=[&](const DetailedAnatomyPlan& candidate){return candidate.cost+(neural?.04f*architectures.forecastRisk(candidate.parameters):0.f)+(neural&&(architectures.mask&4)?.03f*candidate.neuralUncoveredFraction+.002f*candidate.neuralWiringCost:0.f);};
        float bestScore=score(best);
        auto refine=[&](const AnatomyParameters& seed,bool fromNeural){
            auto local=generateAnatomyPlan(world,seed);++evaluations;
            for(size_t i=0;i<8;++i)for(float delta:{-.18f,.18f}){
                auto candidate=local.parameters;candidate.values[i]=std::clamp(candidate.values[i]+delta,.05f,.95f);
                auto result=generateAnatomyPlan(world,candidate);++evaluations;
                if(std::isfinite(result.cost)&&result.cost<=beforeCost&&score(result)<score(local))local=std::move(result);
            }
            float resultCost=local.cost,resultScore=score(local);
            if(std::isfinite(resultCost)&&resultCost<=beforeCost&&(resultScore<bestScore||(fromNeural&&resultScore==bestScore))){best=std::move(local);bestScore=resultScore;selectedNeural=fromNeural;}
            return resultScore;
        };
        refine(baseline,false);
        if(neural){auto y=proposer->forwardPass(x,false);if(y.size()==8&&finite(y)){
            AnatomyParameters candidate;for(size_t i=0;i<8;++i)candidate.values[i]=std::clamp(y[i],.05f,.95f);
            // Repair/refine the neural seed too: an initially imperfect proposal
            // can discover a better feasible programme instead of being discarded.
            refine(candidate,true);++neuralProposals;
        }}
        std::array<float,3> expertCosts{};bool expertLearning=false;
        if(neural&&(architectures.mask&4)){
            auto proposals=architectures.mixture.propose(x,baseline);
            for(size_t i=0;i<proposals.size();++i){float cost=refine(proposals[i],true);if(i<3)expertCosts[i]=cost;}
            expertLearning=learning;
        }
        plan=std::move(best);afterCost=plan.cost;measuredGain+=std::max(0.f,beforeCost-afterCost);++searches;neuralSelections+=selectedNeural;
        history.push_back({{"time",world.time},{"cost_before",beforeCost},{"cost_after",afterCost},{"neural_seed",selectedNeural},{"parameters",plan.parameters.values}});if(history.size()>64)history.erase(history.begin());
        if(expertLearning)architectures.mixture.learn(x,plan.parameters,expertCosts);
        if(neural&&learning){
            auto trained=proposer->trainStep(x,std::vector<float>(plan.parameters.values.begin(),plan.parameters.values.end()),optimizer,.015f);
            if(!std::isfinite(trained.loss+trained.grad_norm))throw std::runtime_error("Apprentissage anatomique non fini.");
            lastLoss=trained.loss;++updates;
        }
    }
    nlohmann::json metrics() const{return {{"architectures",architectures.metrics()},{"selection_objective","geometric_cost_plus_calibrated_forecast_and_neural_coverage_v1"},{"schema_version",2},{"input_features",featureNames()},{"input_dim",inputDim},{"hidden_dim",32},{"output_dim",8},{"parameter_names",AnatomyParameters::names()},{"objective","measured_terminal_coverage_wiring_material_and_sequence_regularization_v1"},{"searches",searches},{"candidate_evaluations",evaluations},{"online_updates",updates},{"neural_proposals",neuralProposals},{"neural_selections",neuralSelections},{"cost_before",beforeCost},{"cost_after",afterCost},{"last_loss",lastLoss},{"cumulative_measured_geometric_gain",measuredGain},{"history",history},{"weights_fingerprint",fingerprint()},{"loaded_from",loadedFrom},{"plan",plan.json()},{"scientifically_validated_genome_to_anatomy",false}};}
    void save(const std::filesystem::path& path){
        if(!proposer)return;
        std::filesystem::create_directories(path);architectures.save(path/"architectures");
        Mimir::Serialization::SaveOptions options;options.format=Mimir::Serialization::CheckpointFormat::RawFolder;options.save_tokenizer=false;options.save_encoder=false;options.save_optimizer=true;options.include_git_info=false;
        proposer->setSerializedOptimizer(optimizer);std::string error;
        if(!Mimir::Serialization::save_checkpoint(*proposer,(path/"proposer").string(),options,&error))throw std::runtime_error("Checkpoint anatomique : "+error);
        std::ofstream output(path/"anatomy.json");output<<metrics().dump(2)<<'\n';if(!output)throw std::runtime_error("Rapport anatomique non ecrit.");
    }
    void load(const std::filesystem::path& path){
        std::ifstream input(path/"anatomy.json");if(!input)throw std::runtime_error("Checkpoint anatomique manquant.");nlohmann::json metadata;input>>metadata;
        if(metadata.at("schema_version")!=2||metadata.at("input_features")!=featureNames()||metadata.at("input_dim")!=inputDim||metadata.at("hidden_dim")!=32||metadata.at("output_dim")!=8||metadata.at("parameter_names")!=AnatomyParameters::names()||metadata.at("objective")!=metrics()["objective"])throw std::runtime_error("Checkpoint anatomique incompatible.");
        if(metadata.contains("architectures")){AnatomyArchitectures loaded;loaded.reset(inputDim);loaded.load(path/"architectures");architectures=std::move(loaded);}
        auto model=build();Mimir::Serialization::LoadOptions options;options.format=Mimir::Serialization::CheckpointFormat::RawFolder;options.load_encoder=false;options.load_tokenizer=false;options.load_optimizer=false;std::string error;
        if(!Mimir::Serialization::load_checkpoint(*model,(path/"proposer").string(),options,&error))throw std::runtime_error("Chargement anatomique : "+error);
        auto y=model->forwardPass(std::vector<float>(inputDim,.5f),false);if(y.size()!=8||!finite(y))throw std::runtime_error("Sortie anatomique incompatible.");
        proposer=std::move(model);if(fingerprint()!=metadata.at("weights_fingerprint").get<uint64_t>())throw std::runtime_error("Poids anatomiques incoherents.");loadedFrom=path.string();
    }
};
}
