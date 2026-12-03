#pragma once
#include "../simulation.hpp"
namespace evolution {
inline void reflectionTests() {
    auto check=[](bool ok,const char* why){if(!ok)throw std::runtime_error(why);};
    World world;world.reset(defaultDNA);auto& reasoner=world.reasoner;
    std::vector<Site> sites={{0,0,0,Tissue::Stem},{12,0,0,Tissue::Skin}};
    std::vector<bool> occupied={true,false};auto parent=world.cells.front();
    auto choice=reasoner.choose(parent,sites,occupied,world.cells,world.physiology,false);
    check(choice.divide&&choice.input.size()==CellAssemblyReasoner::inputDim,"multi-horizon choice");
    check(choice.input.back()==.125f&&choice.longInput.back()==1,"horizon-conditioned native model");
    check(std::isfinite(choice.score+choice.novelty)&&choice.novelty>=0&&choice.novelty<=1,"bounded novelty assessment");
    reasoner.commit(choice,1,2,3,0);
    Cell left=parent,right=parent;left.id=2;right.id=3;right.x=12;left.energy=right.energy=1.2f;
    std::vector<Cell> descendants={left,right};reasoner.observe(.6f,descendants,sites);
    check(reasoner.reflections==1&&reasoner.episodes.front().survived,"immediate observation");
    // A later division replaces a daughter, without making its original lineage die.
    reasoner.commit(choice,2,4,5,1);
    left.id=4;Cell sibling=left;sibling.id=5;descendants={left,sibling,right};
    reasoner.observe(1.6f,descendants,sites);
    check(reasoner.reflections==2,"later immediate observation is not blocked by earlier 4s deadline");
    reasoner.observe(4.1f,descendants,sites);
    check(reasoner.episodes.front().longReflected&&reasoner.episodes.front().longSurvived,"descendants count as surviving branches");
    check(reasoner.longReflections==1&&reasoner.replays>0&&reasoner.memorySize()>0,"delayed reflection and replay");
    check(reasoner.onlineUpdates==2*(reasoner.reflections+reasoner.replays),"native replay updates accounted");
    reasoner.commit(choice,3,6,7,5);left.id=6;descendants={left};reasoner.observe(5.6f,descendants,sites);
    check(reasoner.episodes.back().reflected&&!reasoner.episodes.back().survived,"missing branch is a measured failure");
    check(reasoner.memorySize()<=256&&reasoner.pendingSize()<=512,"bounded reflection memory");
    check(reasoner.shortCalibration.count==reasoner.reflections-reasoner.longReflections && reasoner.longCalibration.count==reasoner.longReflections,"prequential calibration excludes replay samples");
    check(std::isfinite(reasoner.shortCalibration.json().at("failure_brier").get<double>()),"finite separate failure calibration");
    auto reduced=reasoner.choose(parent,sites,occupied,world.cells,world.physiology,false,{.1f,1,true});
    check(!reduced.divide&&!reduced.rationale.empty(),"maternal resource failure blocks a neural proposal");
    auto contextual=reasoner.choose(parent,sites,occupied,world.cells,world.physiology,false,{.8f,.6f,true});
    check(contextual.divide&&contextual.input[22]==.8f&&contextual.input[23]==.6f&&contextual.input[24]==1,"actual lifecycle context reaches native input");
    check(contextual.confidence>=0&&contextual.confidence<=.3f,"bounded learned correction");
    check(CellAssemblyReasoner::featureNames().size()==CellAssemblyReasoner::inputDim,"serialized feature order matches topology");
    check(CellAssemblyReasoner::outcomeCost(.8f,.2f,true)<CellAssemblyReasoner::outcomeCost(.8f,.2f,false),"failed branch has a higher observed cost");
    World frozen;frozen.reset(defaultDNA);auto& policy=frozen.reasoner;policy.learningEnabled=false;
    auto weights=policy.weightsFingerprint();auto proposal=policy.choose(parent,sites,occupied,world.cells,world.physiology,false);
    check(proposal.usedFallback&&proposal.confidence==0,"new trajectory starts without learned trust");
    policy.commit(proposal,1,2,3,0);policy.observe(.6f,descendants,sites);
    check(policy.onlineUpdates==0&&policy.replays==0&&policy.weightsFingerprint()==weights,"frozen policy observes without modifying native weights");
    World rules;rules.reset(defaultDNA);rules.reasoner.neuralRanking=false;rules.reasoner.learningEnabled=false;
    auto deterministic=rules.reasoner.choose(parent,sites,occupied,world.cells,world.physiology,false);
    check(deterministic.divide&&deterministic.usedFallback&&rules.reasoner.neuralEvaluations==0,"rules reference mode performs no neural inference");
    World terminalWorld;terminalWorld.reset(defaultDNA);auto& terminalReasoner=terminalWorld.reasoner;
    auto terminalChoice=terminalReasoner.choose(parent,sites,occupied,world.cells,world.physiology,false);
    terminalReasoner.commit(terminalChoice,1,2,3,0);terminalReasoner.observe(.2f,descendants,sites,true);
    check(terminalReasoner.pendingSize()==0&&terminalReasoner.reflections==2,"terminal model state closes pending horizons without waiting or advancing time");
    const auto& terminalEpisode=terminalReasoner.episodes.back();
    check(terminalEpisode.terminal&&terminalEpisode.longTerminal&&!terminalEpisode.survived&&!terminalEpisode.longSurvived&&terminalEpisode.observedAt==.2f&&terminalEpisode.longObservedAt==.2f,"terminal outcomes are marked, dated and distinct from ordinary observations");
    std::vector<Site> priorities={{0,0,0,Tissue::Stem},{12,0,0,Tissue::Skin},{-12,0,0,Tissue::Cardiac}};
    priorities[2].organ=OrganId::Heart;std::vector<bool> vacancies={true,false,false};
    auto urgent=rules.reasoner.choose(parent,priorities,vacancies,world.cells,world.physiology,false);
    check(urgent.divide&&urgent.slot==2,"comparable safe candidates prioritize the incomplete vital organ");
    auto hash=reasoner.initialWeightsHash;reasoner.reset(true);
    check(reasoner.memorySize()==0&&reasoner.pendingSize()==0&&reasoner.replays==0&&reasoner.initialWeightsHash==hash&&reasoner.weightsFingerprint()==hash,"independent deterministic reflection reset");
    std::cout<<"REFLECTION_OK horizons descendants chronological_feedback failure_learning replay context calibration frozen rules reset\n";
}
} // namespace evolution
