#pragma once
#include "anatomy_plan.hpp"
#include "Model.hpp"
#include "Serialization/Serialization.hpp"
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <cstring>

namespace evolution {
// Native graphs plus explicit, differentiable graph aggregation. No external ML runtime.
struct AnatomyNetwork {
    std::unique_ptr<Model> model;
    Optimizer optimizer;
    uint64_t updates=0,forwards=0;
    float loss=0;
    static bool finite(const std::vector<float>& x){return std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);});}
    void initialize(const std::string& name,int input,int hidden,int output,unsigned seed,bool gru=false,bool gate=false,float bias=0){
        model=std::make_unique<Model>();model->setName(name);updates=forwards=0;loss=0;
        if(gru){model->push(name+"/gru","GRU",3*hidden*(input+hidden)+6*hidden);auto& layer=model->getMutableLayers().back();
            layer.inputs={"__input__"};layer.output="hidden";layer.in_features=input;layer.out_features=hidden;layer.seq_len=4;layer.use_bias=true;}
        else{model->push(name+"/encoder","Linear",input*hidden+hidden);auto& layer=model->getMutableLayers().back();
            layer.inputs={"__input__"};layer.output="preactivation";layer.in_features=input;layer.out_features=hidden;layer.use_bias=true;
            model->push(name+"/tanh","Tanh",0);auto& activation=model->getMutableLayers().back();activation.inputs={"preactivation"};activation.output="hidden";}
        model->push(name+"/head","Linear",hidden*output+output);auto& head=model->getMutableLayers().back();head.inputs={"hidden"};head.output=gate?"logits":"x";head.in_features=hidden;head.out_features=output;head.use_bias=true;
        if(gate){model->push(name+"/gate","Softmax",0);auto& layer=model->getMutableLayers().back();layer.inputs={"logits"};layer.output="x";layer.axis=-1;}
        model->allocateParams();model->initializeWeights("xavier",seed);
        // Head starts at the declared prior. Encoders are learned through subsequent gradients.
        auto* last=model->getLayerByName(name+"/head");std::fill(last->getWeights(),last->getWeights()+last->getWeightsSize(),0.f);
        for(int i=0;i<output;++i)last->getWeights()[hidden*output+i]=bias;
        optimizer=Optimizer{};optimizer.type=OptimizerType::SGD;optimizer.decay_strategy=LRDecayStrategy::NONE;
        model->modelConfig["anatomy_architecture"]=name;
    }
    std::vector<float> forward(const std::vector<float>& x,bool training=false){++forwards;auto result=model->forwardPass(x,training);if(!finite(result))throw std::runtime_error("Prediction anatomique non finie.");return result;}
    void learn(const std::vector<float>& input,const std::vector<float>& target,float rate=.01f){
        model->zeroGradients();auto y=forward(input,true);if(y.size()!=target.size())throw std::runtime_error("Cible anatomique incompatible.");
        loss=model->computeLoss(y,target,"mse");std::vector<float> gradient;model->computeLossGradientInto(y,target,gradient,"mse");
        model->backwardPass(gradient);apply(rate);
    }
    void apply(float rate=.01f){
        if(!std::isfinite(loss))throw std::runtime_error("Perte anatomique non finie.");
        for(const auto& layer:model->getLayers())for(float g:layer.grad_weights)if(!std::isfinite(g))throw std::runtime_error("Gradient anatomique non fini.");
        model->optimizerStep(optimizer,rate);++updates;
    }
    uint64_t fingerprint() const{uint64_t h=1469598103934665603ull;if(!model)return 0;for(const auto& l:model->getLayers())for(size_t i=0;i<l.getWeightsSize();++i){uint32_t b;float f=l.getWeights()[i];std::memcpy(&b,&f,4);h^=b;h*=1099511628211ull;}return h;}
    nlohmann::json signature() const{nlohmann::json a=nlohmann::json::array();if(!model)return a;for(const auto& l:model->getLayers())a.push_back({l.name,l.type,l.inputs,l.output,l.in_features,l.out_features,l.seq_len,l.use_bias,l.axis,l.getWeightsSize()});return a;}
    nlohmann::json metrics() const{return {{"updates",updates},{"forward_calls",forwards},{"loss",loss},{"weights_fingerprint",fingerprint()},{"layers",signature()}};}
    void save(const std::filesystem::path& path){Mimir::Serialization::SaveOptions o;o.format=Mimir::Serialization::CheckpointFormat::RawFolder;o.save_encoder=o.save_tokenizer=false;o.save_optimizer=true;o.include_git_info=false;model->setSerializedOptimizer(optimizer);std::string error;if(!Mimir::Serialization::save_checkpoint(*model,path.string(),o,&error))throw std::runtime_error(error);}
    void load(const std::filesystem::path& path,const nlohmann::json& metadata){
        auto expected=signature();Mimir::Serialization::LoadOptions o;o.format=Mimir::Serialization::CheckpointFormat::RawFolder;o.load_encoder=o.load_tokenizer=o.load_optimizer=false;std::string error;
        if(!Mimir::Serialization::load_checkpoint(*model,path.string(),o,&error))throw std::runtime_error(error);
        if(signature()!=expected||signature()!=metadata.at("layers")||fingerprint()!=metadata.at("weights_fingerprint").get<uint64_t>())throw std::runtime_error("Architecture anatomique ou poids incompatibles.");
        for(const auto& l:model->getLayers())for(size_t i=0;i<l.getWeightsSize();++i)if(!std::isfinite(l.getWeights()[i]))throw std::runtime_error("Poids anatomique non fini.");
    }
};
struct AnatomyForecastCalibration {
    uint64_t count=0;float error=0,priorError=0;
    void observe(float measured,float baseline){if(!std::isfinite(measured+baseline))throw std::runtime_error("Bilan de prediction non fini.");++count;float a=count==1?1.f:.15f;error+=(measured-error)*a;priorError+=(baseline-priorError)*a;}
    float trust() const{return count<4?0:std::clamp((priorError-error)/std::max(.005f,priorError),0.f,.5f);}
    nlohmann::json json() const{return {{"observations",count},{"prequential_mae",count?nlohmann::json(error):nlohmann::json(nullptr)},{"persistence_mae",count?nlohmann::json(priorError):nlohmann::json(nullptr)},{"influence",trust()}};}
};
struct AnatomyOrganNode {OrganId id;std::array<float,16> features{};Vec3 center,extent;};
struct AnatomyOrganGraph {std::vector<AnatomyOrganNode> nodes;std::vector<std::vector<size_t>> neighbours;};
// GraphSAGE: h0=encoder(x); h1=update1([h0,mean(N(h0))]); h2=update2(...); y=head(h2).
class AnatomyGraphSage {
    AnatomyNetwork encoder,update1,update2,head;
    static std::vector<float> aggregate(const std::vector<float>& values,const AnatomyOrganGraph& graph){
        std::vector<float> x(graph.nodes.size()*24);
        for(size_t i=0;i<graph.nodes.size();++i)for(size_t k=0;k<12;++k){x[i*24+k]=values[i*12+k];for(auto j:graph.neighbours[i])x[i*24+12+k]+=values[j*12+k]/std::max(size_t(1),graph.neighbours[i].size());}
        return x;
    }
    static std::vector<float> scatter(const std::vector<float>& gradient,const AnatomyOrganGraph& graph){
        if(gradient.size()!=graph.nodes.size()*24)throw std::runtime_error("Gradient GraphSAGE incompatible.");
        std::vector<float> result(graph.nodes.size()*12);
        for(size_t i=0;i<graph.nodes.size();++i)for(size_t k=0;k<12;++k){result[i*12+k]+=gradient[i*24+k];for(auto j:graph.neighbours[i])result[j*12+k]+=gradient[i*24+12+k]/std::max(size_t(1),graph.neighbours[i].size());}
        return result;
    }
public:
    std::array<std::array<float,6>,organCount> predictions{};
    std::array<AnatomyForecastCalibration,organCount> calibration;
    AnatomyOrganGraph previous;std::vector<float> previousPrediction;
    uint64_t observations=0;
    void reset(){encoder.initialize("graphsage/encoder",16,12,12,901);update1.initialize("graphsage/message1",24,16,12,902);update2.initialize("graphsage/message2",24,16,12,903);head.initialize("graphsage/prediction",12,12,6,904);
        // Hidden representations must not be identically zero before message passing.
        for(auto* network:{&encoder,&update1,&update2}){auto* l=network->model->getLayerByName(network==&encoder?"graphsage/encoder/head":network==&update1?"graphsage/message1/head":"graphsage/message2/head");
            for(size_t i=0;i<l->getWeightsSize();++i)l->getWeights()[i]=.08f*std::sin(static_cast<float>(i+1));}
        predictions={};calibration={};previous={};previousPrediction.clear();observations=0;
    }
    std::vector<float> forward(const AnatomyOrganGraph& graph,bool training=false){
        if(graph.nodes.empty())return {};
        std::vector<float> x;for(const auto& n:graph.nodes)x.insert(x.end(),n.features.begin(),n.features.end());
        auto a=encoder.forward(x,training),b=update1.forward(aggregate(a,graph),training),c=update2.forward(aggregate(b,graph),training);auto result=head.forward(c,training);if(result.size()!=graph.nodes.size()*6)throw std::runtime_error("Sortie GraphSAGE incompatible.");return result;
    }
    void learn(const AnatomyOrganGraph& graph,const std::vector<float>& target,const std::vector<bool>& valid){
        for(auto* n:{&encoder,&update1,&update2,&head})n->model->zeroGradients();
        auto y=forward(graph,true);std::vector<float> gradient(y.size(),0);float loss=0;size_t count=std::count(valid.begin(),valid.end(),true);if(!count)return;
        for(size_t i=0;i<y.size();++i)if(valid[i/6]){float d=y[i]-target[i];gradient[i]=2*d/(count*6);loss+=d*d/(count*6);}
        head.model->backwardPass(gradient);
        update2.model->backwardPass(head.model->getLastInputGradient());
        update1.model->backwardPass(scatter(update2.model->getLastInputGradient(),graph));
        encoder.model->backwardPass(scatter(update1.model->getLastInputGradient(),graph));
        for(auto* n:{&encoder,&update1,&update2,&head}){n->loss=loss;n->apply(.012f);}
    }
    void observe(const AnatomyOrganGraph& graph,bool learning){
        if(!previous.nodes.empty()){
            std::vector<float> target(previous.nodes.size()*6,0);std::vector<bool> valid(previous.nodes.size(),false);
            for(size_t i=0;i<previous.nodes.size();++i){const auto& old=previous.nodes[i];auto it=std::find_if(graph.nodes.begin(),graph.nodes.end(),[&](const auto& n){return n.id==old.id;});if(it==graph.nodes.end())continue;
                valid[i]=true;auto d=(it->center-old.center)*.05f,e=(it->extent-old.extent)*.1f;float values[]={d.x,d.y,d.z,e.x,e.y,e.z};float error=0,prior=0;
                for(size_t k=0;k<6;++k){target[i*6+k]=std::clamp(values[k],-.5f,.5f);error+=std::abs(previousPrediction[i*6+k]-target[i*6+k])/6;prior+=std::abs(target[i*6+k])/6;}
                calibration[static_cast<size_t>(old.id)].observe(error,prior);
            }
            if(learning)learn(previous,target,valid);
            ++observations;
        }
        auto y=forward(graph);predictions={};for(size_t i=0;i<graph.nodes.size();++i)for(size_t k=0;k<6;++k)predictions[static_cast<size_t>(graph.nodes[i].id)][k]=std::clamp(y[i*6+k],-.5f,.5f);
        previous=graph;for(auto& v:y)v=std::clamp(v,-.5f,.5f);previousPrediction=std::move(y);
    }
    Vec3 offset(OrganId id) const{auto i=static_cast<size_t>(id);float t=calibration[i].trust();return {std::clamp(predictions[i][0]*t,-.025f,.025f),std::clamp(predictions[i][1]*t,-.025f,.025f),std::clamp(predictions[i][2]*t,-.025f,.025f)};}
    Vec3 scale(OrganId id) const{auto i=static_cast<size_t>(id);float t=calibration[i].trust();return {1+std::clamp(predictions[i][3]*t,-.02f,.02f),1+std::clamp(predictions[i][4]*t,-.02f,.02f),1+std::clamp(predictions[i][5]*t,-.02f,.02f)};}
    nlohmann::json metrics() const{nlohmann::json c=nlohmann::json::object();for(size_t i=0;i<organCount;++i)if(calibration[i].count)c[organName(static_cast<OrganId>(i))]=calibration[i].json();return {{"type","GraphSAGE_two_message_passes"},{"node_features",{"x","y","z","extent_x","extent_y","extent_z","energy","oxygen","damage","strain","formation","activity","growth","adhesion","genome_gc","microtubules"}},{"target","observed_next_center_and_extent_deltas"},{"observations",observations},{"calibration",c},{"encoder",encoder.metrics()},{"message1",update1.metrics()},{"message2",update2.metrics()},{"head",head.metrics()}};}
    std::vector<std::pair<std::string,AnatomyNetwork*>> networks(){return {{"graph_encoder",&encoder},{"graph_message1",&update1},{"graph_message2",&update2},{"graph_head",&head}};}
};
class AnatomyTemporalGRU {
    AnatomyNetwork network;
    std::deque<std::vector<float>> frames;
    std::vector<float> pending,prediction,lastState;
public:
    AnatomyForecastCalibration calibration;
    void reset(){network.initialize("temporal_gru",16,12,3,1003,true);frames.clear();pending.clear();prediction.clear();lastState.clear();calibration={};}
    void observe(const std::vector<float>& state,const AnatomyParameters& action,bool learning){
        if(state.size()!=8)throw std::runtime_error("Etat temporel incompatible.");
        // Score the saved prediction BEFORE training on its future observation.
        if(!pending.empty()){
            float error=0,prior=0;for(size_t k=0;k<3;++k){error+=std::abs(prediction[k]-state[k])/3;prior+=std::abs(lastState[k]-state[k])/3;}
            calibration.observe(error,prior);
            if(learning){auto target=network.forward(pending);for(size_t k=0;k<3;++k)target[9+k]=state[k]-lastState[k];network.learn(pending,target);}
        }
        auto frame=state;frame.insert(frame.end(),action.values.begin(),action.values.end());frames.push_back(std::move(frame));while(frames.size()>4)frames.pop_front();
        pending.clear();for(size_t i=frames.size();i<4;++i)pending.insert(pending.end(),frames.front().begin(),frames.front().end());for(const auto& x:frames)pending.insert(pending.end(),x.begin(),x.end());
        auto y=network.forward(pending);prediction.resize(3);for(size_t k=0;k<3;++k)prediction[k]=std::clamp(state[k]+y[9+k],0.f,1.f);lastState=state;
    }
    float risk(const AnatomyParameters& action){if(pending.empty()||calibration.trust()==0)return 0;
        auto x=pending;std::copy(action.values.begin(),action.values.end(),x.end()-8);auto y=network.forward(x);
        float energy=std::clamp(lastState[0]+y[9],0.f,1.f),oxygen=std::clamp(lastState[1]+y[10],0.f,1.f),strain=std::clamp(lastState[2]+y[11],0.f,1.f);
        return calibration.trust()*(.4f*(1-energy)+.4f*(1-oxygen)+.2f*strain);
    }
    nlohmann::json metrics() const{return {{"type","GRU"},{"steps",4},{"step_seconds",2},{"input_features",{"energy","oxygen","strain","damage","completion","neural_drive","blood_flow","reserve","muscle_volume","arterial_reach","vascular_branching","neural_arborization","skin_thickness","hair_density","mucosal_folding","gland_lobulation"}},{"target","next_observed_energy_oxygen_strain_residual_over_persistence"},{"prediction",prediction},{"calibration",calibration.json()},{"network",network.metrics()}};}
    AnatomyNetwork* weights(){return &network;}
};
class AnatomyMixtureExperts {
    std::array<AnatomyNetwork,3> experts;
    AnatomyNetwork gate;
public:
    uint64_t proposals=0,observations=0;
    std::array<float,3> probabilities{1.f/3,1.f/3,1.f/3};
    static bool owns(size_t expert,size_t parameter){return expert==0?(parameter==0||parameter==4||parameter==6||parameter==7):expert==1?(parameter==1||parameter==2):(parameter==3||parameter==5);}
    void reset(int input){for(size_t i=0;i<3;++i)experts[i].initialize("expert_"+std::to_string(i),input,24,8,1100+i,false,false,.5f);gate.initialize("expert_gate",input,12,3,1104,false,true);proposals=observations=0;probabilities={1.f/3,1.f/3,1.f/3};}
    std::vector<AnatomyParameters> propose(const std::vector<float>& x,const AnatomyParameters& baseline){
        auto g=gate.forward(x);if(g.size()!=3)throw std::runtime_error("Porte MoE incompatible.");std::copy(g.begin(),g.end(),probabilities.begin());
        std::vector<AnatomyParameters> result(4,baseline);
        for(size_t i=0;i<3;++i){auto y=experts[i].forward(x);for(size_t k=0;k<8;++k)if(owns(i,k))result[i].values[k]=std::clamp(y[k],.05f,.95f);}
        for(size_t k=0;k<8;++k){result[3].values[k]=0;for(size_t i=0;i<3;++i)result[3].values[k]+=probabilities[i]*result[i].values[k];}proposals+=4;return result;
    }
    void learn(const std::vector<float>& x,const AnatomyParameters& winner,const std::array<float,3>& costs){
        for(size_t i=0;i<3;++i){auto target=experts[i].forward(x);for(size_t k=0;k<8;++k)if(owns(i,k))target[k]=winner.values[k];experts[i].learn(x,target);}
        float minimum=*std::min_element(costs.begin(),costs.end()),total=0;std::vector<float> target;
        for(float c:costs){float p=std::exp(-std::clamp((c-minimum)*12,0.f,30.f));target.push_back(p);total+=p;}for(auto& p:target)p/=total;gate.learn(x,target);++observations;
    }
    nlohmann::json metrics() const{return {{"type","specialist_mixture_with_softmax_gate"},{"specialists",{"musculoskeletal_surface","vascular","neural_appendages"}},{"gate_probabilities",probabilities},{"proposals",proposals},{"observations",observations},{"gate",gate.metrics()},{"experts",{experts[0].metrics(),experts[1].metrics(),experts[2].metrics()}}};}
    std::vector<std::pair<std::string,AnatomyNetwork*>> networks(){return {{"expert0",&experts[0]},{"expert1",&experts[1]},{"expert2",&experts[2]},{"expert_gate",&gate}};}
};
class AnatomyArchitectures {
    float nextObservation=0;
public:
    inline static unsigned defaultMask=7;
    unsigned mask=7;
    uint64_t steeringApplications=0;
    AnatomyGraphSage graph;
    AnatomyTemporalGRU temporal;
    AnatomyMixtureExperts mixture;
    void reset(int input){mask=defaultMask;steeringApplications=0;graph.reset();temporal.reset();mixture.reset(input);nextObservation=0;}
    template<class World> static AnatomyOrganGraph organGraph(const World& world){
        AnatomyOrganGraph graph;
        for(const auto& organ:world.physiology.organs){AnatomyOrganNode node;node.id=organ.id;size_t n=0;Vec3 lo{},hi{};float energy=0,oxygen=0,damage=0,strain=0,growth=0,adhesion=0,micro=0;
            for(const auto& c:world.cells)if(c.organ==organ.id){Vec3 p{c.x,-c.y,c.z};if(!n)lo=hi=p;else{lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};}
                ++n;node.center=node.center+p;energy+=c.energy/1.5f;oxygen+=c.oxygen;damage+=c.damage;strain+=c.mechanicalStrain;growth+=c.traits.growth;adhesion+=c.traits.adhesion;micro+=c.microtubules;}
            if(!n)continue;
            node.center=node.center*(1.f/n);node.extent=(hi-lo)*.5f;
            node.features={node.center.x/200,node.center.y/200,node.center.z/100,node.extent.x/50,node.extent.y/50,node.extent.z/50,energy/n,oxygen/n,damage/n,strain/n,organ.formation,organ.activity,growth/n,adhesion/n,world.foundingGenome.features[6],micro/n};graph.nodes.push_back(node);
        }
        graph.neighbours.resize(graph.nodes.size());for(size_t i=0;i<graph.nodes.size();++i)for(size_t j=i+1;j<graph.nodes.size();++j){auto d=graph.nodes[i].center-graph.nodes[j].center;bool adjacent=dot(d,d)<70*70;
            for(const auto& vessel:world.physiology.vessels){auto a=world.physiology.organs[vessel.from].id,b=world.physiology.organs[vessel.to].id;adjacent|=(a==graph.nodes[i].id&&b==graph.nodes[j].id)||(b==graph.nodes[i].id&&a==graph.nodes[j].id);}
            if(adjacent){graph.neighbours[i].push_back(j);graph.neighbours[j].push_back(i);}}
        return graph;
    }
    template<class World> void observe(const World& world,const AnatomyParameters& parameters,bool neural,bool learning){
        if(!neural||!mask||world.cells.size()<32||world.time<nextObservation)return;
        nextObservation=world.time+2;
        if(mask&1)graph.observe(organGraph(world),learning);
        if(mask&2){std::vector<float> state(8,0);for(const auto& c:world.cells){state[0]+=c.energy/1.5f;state[1]+=c.oxygen;state[2]+=c.mechanicalStrain;state[3]+=c.damage;}for(size_t i=0;i<4;++i)state[i]=std::clamp(state[i]/world.cells.size(),0.f,1.f);state[4]=static_cast<float>(world.cells.size())/std::max(size_t(1),world.body.size());state[5]=world.physiology.neuralDrive;state[6]=world.physiology.bloodFlow;state[7]=world.lifeCourse.reserve;temporal.observe(state,parameters,learning);}
    }
    Vec3 offset(OrganId id) const{return mask&1?graph.offset(id):Vec3{};}
    Vec3 steering(OrganId id){auto d=offset(id)*20.f;if(dot(d,d)>1.e-12f)++steeringApplications;return d;}
    Vec3 shape(OrganId id) const{return mask&1?graph.scale(id):Vec3{1,1,1};}
    float forecastRisk(const AnatomyParameters& p){return mask&2?temporal.risk(p):0;}
    nlohmann::json metrics() const{return {{"schema_version",1},{"enabled_mask",mask},{"steered_cell_targets",steeringApplications},{"graph",graph.metrics()},{"temporal",temporal.metrics()},{"mixture",mixture.metrics()},{"scope","online_simulator_observations_not_clinical_prediction"}};}
    std::vector<std::pair<std::string,AnatomyNetwork*>> networks(){auto result=graph.networks();result.push_back({"temporal",temporal.weights()});auto e=mixture.networks();result.insert(result.end(),e.begin(),e.end());return result;}
    nlohmann::json interfaces() const{return {{"graph_features",graph.metrics()["node_features"]},{"graph_target",graph.metrics()["target"]},{"adjacency","undirected_distance_70_or_physiological_vessel"},{"aggregation","two_learned_mean_message_passes_empty_neighbours_zero"},{"temporal_features",temporal.metrics()["input_features"]},{"temporal_target",temporal.metrics()["target"]},{"parameters",AnatomyParameters::names()},{"expert_ownership","0:0,4,6,7;1:1,2;2:3,5"}};}
    void save(const std::filesystem::path& path){std::filesystem::create_directories(path);nlohmann::json metadata={{"schema_version",1},{"interfaces",interfaces()},{"contract","graph_16x12_two_hops_6_gru_4x16x12x3_moe_v1"},{"networks",nlohmann::json::object()}};for(auto [name,network]:networks()){network->save(path/name);metadata["networks"][name]=network->metrics();}std::ofstream output(path/"architectures.json");output<<metadata.dump(2)<<'\n';if(!output)throw std::runtime_error("Contrat des architectures non ecrit.");}
    void load(const std::filesystem::path& path){std::ifstream input(path/"architectures.json");nlohmann::json metadata;if(!input)throw std::runtime_error("Architectures anatomiques manquantes.");input>>metadata;if(metadata.at("schema_version")!=1||metadata.at("interfaces")!=interfaces()||metadata.at("contract")!="graph_16x12_two_hops_6_gru_4x16x12x3_moe_v1")throw std::runtime_error("Contrat des architectures anatomiques incompatible.");for(auto [name,network]:networks())network->load(path/name,metadata.at("networks").at(name));}
};
}
