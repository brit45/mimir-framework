#include "../anatomy_architectures.hpp"
#include <iostream>
#include <filesystem>
#include <chrono>

using namespace evolution;
static void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main(){try{
    AnatomyArchitectures suite;suite.reset(42);
    AnatomyOrganGraph graph;
    for(size_t i=0;i<3;++i){AnatomyOrganNode n;n.id=static_cast<OrganId>(i+1);n.center={float(i)*12,0,0};n.extent={3,4,5};n.features[0]=float(i)*.4f;n.features[6]=.5f;n.features[7]=1;graph.nodes.push_back(n);}
    graph.neighbours={{1},{0,2},{1}};
    auto before=suite.graph.metrics();auto initial=suite.graph.forward(graph);
    check(initial.size()==18,"batched GraphSAGE output");
    std::vector<float> targets(18,.04f);std::vector<bool> valid(3,true);
    for(int step=0;step<64;++step)suite.graph.learn(graph,targets,valid);
    auto after=suite.graph.metrics();
    for(const auto* name:{"encoder","message1","message2","head"})
        check(before[name]["weights_fingerprint"]!=after[name]["weights_fingerprint"],"gradient reaches every learned graph message stage");
    auto result=suite.graph.forward(graph);auto perturbed=graph;perturbed.nodes[1].features[0]+=1;
    auto neighbours=suite.graph.forward(perturbed);
    check(std::abs(result[0]-neighbours[0])>1.e-10f,"neighbour features affect own prediction");
    // Permutation equivariance: reindex nodes AND edges, predictions follow the same permutation.
    auto permutation=graph;std::swap(permutation.nodes[0],permutation.nodes[2]);
    auto permuted=suite.graph.forward(permutation);
    for(size_t k=0;k<6;++k)check(std::abs(permuted[k]-result[12+k])<1.e-5f,"graph permutation equivariance");
    auto id=graph.nodes[0].id;auto index=static_cast<size_t>(id);
    suite.graph.calibration[index].count=10;suite.graph.calibration[index].priorError=1;suite.graph.calibration[index].error=0;
    suite.graph.predictions[index]={100,-100,100,100,-100,100};
    auto bounded=suite.steering(id),scale=suite.shape(id);
    check(std::abs(bounded.x)<=.5f&&std::abs(bounded.y)<=.5f&&std::abs(bounded.z)<=.5f,"bounded physical steering");
    check(scale.x<=1.02f&&scale.y>=.98f&&scale.z<=1.02f,"bounded anatomical deformation");
    check(suite.steeringApplications==1,"physical steering telemetry");
    AnatomyParameters action;
    for(int step=0;step<32;++step){float a=.5f+.15f*std::sin(step*.2f);suite.temporal.observe({a,.9f,.05f,0,.8f,.2f,1,1},action,true);}
    auto temporal=suite.temporal.metrics();
    check(temporal["network"]["updates"].get<size_t>()==31&&temporal["prediction"].size()==3,"GRU learns only after future observations");
    check(temporal["network"]["layers"][0][1]=="GRU","actual native GRU operator");
    auto fp=temporal["network"]["weights_fingerprint"];suite.temporal.observe({.5f,.9f,.05f,0,.8f,.2f,1,1},action,false);
    check(suite.temporal.metrics()["network"]["weights_fingerprint"]==fp,"frozen recurrent weights");
    auto expertBefore=suite.mixture.metrics();std::vector<float> x(42,.4f);auto candidates=suite.mixture.propose(x,action);check(candidates.size()==4,"three specialist seeds plus learned mixture");
    AnatomyParameters target;target.values={.8f,.7f,.6f,.2f,.8f,.2f,.6f,.7f};
    for(int step=0;step<16;++step)suite.mixture.learn(x,target,{.1f,.6f,.9f});
    auto mixed=suite.mixture.propose(x,action);auto experts=suite.mixture.metrics();
    check(experts["gate"]["weights_fingerprint"]!=expertBefore["gate"]["weights_fingerprint"],"learned softmax gate");
    float sum=0;for(float p:suite.mixture.probabilities)sum+=p;check(std::abs(sum-1)<1.e-5f,"normalized expert probabilities");
    check(mixed[0].values[1]==action.values[1]&&mixed[1].values[0]==action.values[0],"specialist parameter ownership");
    auto path=std::filesystem::temp_directory_path()/("mimir-architectures-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    suite.save(path);AnatomyArchitectures restored;restored.reset(42);restored.load(path);
    auto a=suite.networks(),b=restored.networks();for(size_t i=0;i<a.size();++i)check(a[i].second->fingerprint()==b[i].second->fingerprint(),"all native model weights round-trip");
    auto restoredResult=restored.graph.forward(graph);for(size_t i=0;i<result.size();++i)check(std::abs(restoredResult[i]-result[i])<1.e-6f,"graph checkpoint prediction parity");
    std::filesystem::remove_all(path);
    std::cout<<"ANATOMY_ARCHITECTURES_OK graphsage_gradients_neighbours_permutation gru_future_feedback moe_gate native_checkpoints\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
