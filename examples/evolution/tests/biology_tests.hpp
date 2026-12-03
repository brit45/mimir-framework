#pragma once
#include "../simulation.hpp"
#include <iostream>
#include <chrono>

namespace evolution {
inline void biologyTests() {
    auto check=[](bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);};
    // U/T normalization must preserve the expressed material and anatomy plan.
    World dna,rna,noncoding;auto sequence=exampleSequence(Organism::Cat);
    dna.reset(sequence);std::replace(sequence.begin(),sequence.end(),'T','U');rna.reset(sequence);
    check(dna.foundingGenome.features==rna.foundingGenome.features && dna.body.size()==rna.body.size(),"DNA/RNA material interpretation parity");
    dna.reasoner.enabled=rna.reasoner.enabled=false;
    for(int i=0;i<40;++i){dna.step(.05f);rna.step(.05f);}
    check(dna.births==rna.births && dna.cells[0].actin==rna.cells[0].actin && dna.cells[0].collagen==rna.cells[0].collagen,"DNA/RNA mitosis and fibre parity");
    noncoding.reset("CCCCCCCCCCCC");noncoding.reasoner.enabled=false;
    for(int i=0;i<100;++i)noncoding.step(.05f);
    check(noncoding.births==0 && noncoding.physiology.assembly.proteinSupplied==0,"noncoding sequence cannot supply synthetic proteins or mitosis");
    World world;world.reset(exampleSequence(Organism::Cat));
    for(int i=0;i<4800 && !world.mature();++i)world.step(.05f);
    check(world.mature() && world.deaths==0,"physiological development");
    auto& p=world.physiology;
    for(auto id:{OrganId::Brain,OrganId::SpinalCord,OrganId::Heart,OrganId::Lungs,OrganId::Liver,OrganId::Pancreas,OrganId::Stomach,OrganId::Intestine,OrganId::Kidneys,OrganId::Bladder,OrganId::Pituitary,OrganId::Thyroid,OrganId::Adrenals,OrganId::Gonads,OrganId::Marrow,OrganId::Eyes,OrganId::Ears,OrganId::Spleen}) {
        auto* organ=p.find(id);check(organ && organ->formation>.99f && organ->activity>.9f,std::string("missing mature functional organ: ")+organName(id)+(organ?" formation="+std::to_string(organ->formation)+" activity="+std::to_string(organ->activity):" absent"));
    }
    size_t stemCount=0;std::array<bool,4> lineages{};
    for(const auto& c:world.cells){
        if(c.potency==Potency::Multipotent){++stemCount;lineages[static_cast<size_t>(c.lineage)]=true;}
        check(std::isfinite(c.energy+c.damage+c.oxygen+c.vesicles) && c.vesicles>=0 && c.vesicles<=1,"cellular finite balances");
    }
    check(stemCount>=3 && lineages[1] && lineages[2] && lineages[3],"three adult stem lineages");
    check(p.endocytosed>0 && p.exocytosed>0,"active vesicle transport");
    check(p.nodes.size()>3 && p.synapses.size()>p.nodes.size() && p.spikes>0,"propagating nerve network");
    for(const auto& edge:p.synapses)check(edge.from<p.nodes.size() && edge.to<p.nodes.size(),"valid synapse topology");
    const auto healthy=p;
    auto blocked=healthy;blocked.nervesEnabled=false;auto originalSpikes=blocked.spikes;
    for(int i=0;i<100;++i)blocked.step(.05f,world.cells,world.environment,1,world.morphology);
    check(blocked.spikes==originalSpikes && blocked.neuralDrive<.01f,"nerve blockade stops activity");
    auto highSugar=healthy;highSugar.fluid(FluidId::Blood).glucose=1.45f;
    const float baselineInsulin=highSugar.hormone(HormoneId::Insulin);
    for(int i=0;i<100;++i)highSugar.step(.05f,world.cells,world.environment,1,world.morphology);
    check(highSugar.hormone(HormoneId::Insulin)>baselineInsulin && highSugar.fluid(FluidId::Blood).glucose<1.45f,"insulin glucose negative feedback");
    auto lowADH=healthy,highADH=healthy;
    lowADH.hormones[static_cast<size_t>(HormoneId::ADH)].level=0;
    highADH.hormones[static_cast<size_t>(HormoneId::ADH)].level=1;
    lowADH.fluid(FluidId::Urine).volume=highADH.fluid(FluidId::Urine).volume=0;
    lowADH.step(.05f,world.cells,world.environment,1,world.morphology);highADH.step(.05f,world.cells,world.environment,1,world.morphology);
    check(highADH.fluid(FluidId::Urine).volume<lowADH.fluid(FluidId::Urine).volume,"ADH water retention");
    auto heartFailure=healthy;heartFailure.find(OrganId::Heart)->damage=1;
    heartFailure.step(.05f,world.cells,world.environment,1,world.morphology);
    check(heartFailure.bloodFlow==0 && heartFailure.delivery()<healthy.delivery()*.5f,"heart controls actual delivery");
    auto filtered=healthy,renalFailure=healthy;
    filtered.fluid(FluidId::Blood).waste=renalFailure.fluid(FluidId::Blood).waste=.8f;
    renalFailure.find(OrganId::Kidneys)->damage=1;
    filtered.step(.05f,world.cells,world.environment,1,world.morphology);renalFailure.step(.05f,world.cells,world.environment,1,world.morphology);
    check(filtered.fluid(FluidId::Blood).waste<renalFailure.fluid(FluidId::Blood).waste,"kidney waste filtration");
    auto victim=std::find_if(world.cells.begin(),world.cells.end(),[](const Cell& c){return c.tissue==Tissue::Skin;});
    auto source=std::find_if(world.cells.begin(),world.cells.end(),[](const Cell& c){return c.potency==Potency::Multipotent && c.lineage==Lineage::Ectoderm;});
    check(victim!=world.cells.end() && source!=world.cells.end(),"repair source and target");
    const auto population=world.cells.size(),slot=victim->slot;const auto sourceId=source->id;
    victim->damage=1;source->actin=.05f;source->microtubules=.05f;source->cycle=.999f;
    for(int i=0;i<4;++i)world.step(.05f);
    check(world.cells.size()==population-1 && p.apoptoses>0,"apoptosis and cytoskeletal division gate");
    source=std::find_if(world.cells.begin(),world.cells.end(),[&](const Cell& c){return c.id==sourceId;});
    check(source!=world.cells.end(),"stem persists before repair");source->actin=source->microtubules=1;
    for(int i=0;i<100;++i)world.step(.05f);
    auto repaired=std::find_if(world.cells.begin(),world.cells.end(),[&](const Cell& c){return c.slot==slot;});
    check(world.cells.size()==population && p.repairDivisions>0 && repaired!=world.cells.end(),"stem repair restores tissue");
    check(repaired->lineage==Lineage::Ectoderm && repaired->tissue==Tissue::Skin && repaired->parent==sourceId && repaired->genome.dna()==world.foundingGenome.dna(),"lineage-correct inherited repair");
    auto& ai=HypothesisPolicy::shared();
    check(std::isfinite(ai.finalLoss) && ai.finalLoss<ai.initialLoss,"native learned mechanical surrogate");
    auto safe=ai.choose(.4f,.6f,1,1,1),hypoxic=ai.choose(.4f,.6f,.1f,1,1);
    check(safe.amplitude>=0 && safe.amplitude<=.9f && safe.stiffness>=.6f && safe.stiffness<=1.5f,"AI material bounds");
    check(safe.measuredCost<=HypothesisPolicy::cost(.4f,1,0,1,1)+.0051f && hypoxic.amplitude==0,"objective and oxygen safety bounds");
    auto start=spline({{0,0,0},{1,2,3},{4,5,6}},0),end=spline({{0,0,0},{1,2,3},{4,5,6}},1);
    check(bioLength(start)<1e-5f && bioLength(end-BioPoint{4,5,6})<1e-5f,"continuous tissue interpolation endpoints");
    World mouse;mouse.reset(exampleSequence(Organism::Mouse));
    for(const auto& sheet:mouse.mechanics.sheets)if(sheet.organ==OrganId::Brain)check(sheet.mechanism==FoldMechanism::Smooth,"known smooth mouse cortex constraint");
    World jelly;jelly.reset(exampleSequence(Organism::Jellyfish));
    check(!jelly.physiology.find(OrganId::Heart) && !jelly.physiology.find(OrganId::Lungs) && !jelly.physiology.find(OrganId::Thyroid),"no vertebrate organs invented in jellyfish");
    for(auto kind:{Organism::Bacterium,Organism::Virus}){World micro;micro.reset(exampleSequence(kind));check(micro.physiology.organs.empty() && micro.physiology.nodes.empty() && micro.mechanics.sheets.empty(),"no animal systems in microbes");}
    auto& reasoner=world.reasoner;
    check(reasoner.decisions>0 && reasoner.reflections>0 && reasoner.onlineUpdates==2*(reasoner.reflections+reasoner.replays) && reasoner.longReflections>0 && reasoner.replays>0,"reasoning reflection feedback loop");
    check(reasoner.weightsFingerprint()!=reasoner.initialWeightsHash,"observations actually update native weights");
    check(reasoner.shortCalibration.count>0&&reasoner.longCalibration.count>0,"neural forecasts evaluated before their own outcome training");
    check(std::any_of(reasoner.episodes.begin(),reasoner.episodes.end(),[](const ReflectionEpisode& e){return e.reflected && e.survived && e.alternatives>=3;}),"auditable comparison and observed outcome");
    for(const auto& e:reasoner.episodes)if(e.reflected)check(std::isfinite(e.error) && e.error>=0 && e.error<=1,"bounded reflection error");
    std::vector<bool> occupied(world.body.size(),true);size_t ectoSlot=0,mesoSlot=0;
    for(size_t i=0;i<world.body.size();++i){if(world.body[i].tissue==Tissue::Skin)ectoSlot=i;if(world.body[i].lineage==Lineage::Mesoderm)mesoSlot=i;}
    occupied[ectoSlot]=occupied[mesoSlot]=false;
    source=std::find_if(world.cells.begin(),world.cells.end(),[](const Cell& c){return c.potency==Potency::Multipotent && c.lineage==Lineage::Ectoderm;});
    check(source!=world.cells.end(),"ectoderm reserve after repair");auto parent=*source;
    auto choice=reasoner.choose(parent,world.body,occupied,world.cells,world.physiology,true);
    check(choice.divide && choice.slot==ectoSlot,"reasoner respects lineage constraint");
    parent.oxygen=.05f;auto wait=reasoner.choose(parent,world.body,occupied,world.cells,world.physiology,true);check(!wait.divide,"reasoner waits under hypoxia");
    auto folder=std::filesystem::temp_directory_path()/("mimir-reasoner-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto expected=reasoner.auditPrediction();reasoner.save(folder);
    BasicMLPModel reloaded;BasicMLPModel::Config cfg;cfg.input_dim=CellAssemblyReasoner::inputDim;cfg.hidden_dim=24;cfg.hidden_layers=1;cfg.output_dim=CellAssemblyReasoner::transitionOutputDim;reloaded.buildFromConfig(cfg);reloaded.allocateParams();
    Mimir::Serialization::LoadOptions load;load.format=Mimir::Serialization::CheckpointFormat::RawFolder;load.load_encoder=false;load.load_tokenizer=false;std::string error;
    const bool loaded=Mimir::Serialization::load_checkpoint(reloaded,(folder/"transition").string(),load,&error);check(loaded,"native reasoning checkpoint reload: "+error);
    auto actual=reloaded.forwardPass(std::vector<float>(CellAssemblyReasoner::inputDim,.5f),false);check(actual.size()==expected.size(),"checkpoint output shape");
    for(size_t i=0;i<actual.size();++i)check(std::abs(actual[i]-expected[i])<1e-6f,"native trained checkpoint parity");
    const auto expectedCritic=reasoner.auditReflectionPrediction();
    BasicMLPModel reloadedCritic;cfg.input_dim=CellAssemblyReasoner::criticInputDim;cfg.hidden_dim=12;cfg.output_dim=1;reloadedCritic.buildFromConfig(cfg);reloadedCritic.allocateParams();
    check(Mimir::Serialization::load_checkpoint(reloadedCritic,(folder/"reflection").string(),load,&error),"native critic checkpoint reload: "+error);
    auto actualCritic=reloadedCritic.forwardPass(std::vector<float>(CellAssemblyReasoner::criticInputDim,.5f),false);
    check(actualCritic.size()==1&&std::abs(actualCritic[0]-expectedCritic[0])<1e-6f,"native trained critic checkpoint parity");
    World warm;warm.reset(defaultDNA);warm.reasoner.load(folder);
    check(warm.reasoner.auditPrediction()==expected&&warm.reasoner.auditReflectionPrediction()==expectedCritic,"whole reasoner warm start restores both native networks");
    check(warm.reasoner.memorySize()==0&&warm.reasoner.pendingSize()==0&&warm.reasoner.shortCalibration.count==0&&warm.reasoner.longCalibration.count==0,"warm start never imports old lineage or confidence");
    auto warmHash=warm.reasoner.weightsFingerprint();
    auto metadataPath=folder/"reasoning.json";json metadata;{std::ifstream in(metadataPath);in>>metadata;}
    metadata["input_features"][0]="incompatible_semantics";{std::ofstream out(metadataPath);out<<metadata.dump(2);}
    bool rejected=false;try{warm.reasoner.load(folder);}catch(const std::invalid_argument&){rejected=true;}
    check(rejected&&warm.reasoner.weightsFingerprint()==warmHash,"incompatible checkpoints are rejected without mutating live weights");
    std::filesystem::remove_all(folder);
    std::cout<<"BIOLOGY_OK organs="<<p.organs.size()<<" nodes="<<p.nodes.size()<<" spikes="<<p.spikes<<" repair="<<p.repairDivisions<<" surrogate_mse="<<ai.initialLoss<<"->"<<ai.finalLoss<<" amplitude="<<safe.amplitude<<" reasonings="<<reasoner.decisions<<" reflections="<<reasoner.reflections<<" forecast_mae="<<reasoner.shortCalibration.errorEMA<<" prior_mae="<<reasoner.shortCalibration.priorErrorEMA<<"\n";
}
} // namespace evolution
