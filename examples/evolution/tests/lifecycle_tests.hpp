#pragma once
#include "../simulation.hpp"
#include <iostream>
namespace evolution {
inline void lifecycleTests() {
    auto check=[](bool ok,const char* message){if(!ok)throw std::runtime_error(message);};
    LifeCourse course;course.config.maturityAge=1;course.config.agingOnset=2;course.config.agingRate=.2f;course.reset(true,true);
    float clock=0;
    for(int i=0;i<600&&!course.born;++i){clock+=.05f;course.step(.05f,clock,64,1,1,1,true);}
    check(course.implanted&&course.placenta>.9f&&course.born,"executable implantation, placenta and birth");
    const float detachedSupply=course.supply();course.config.maternalPerfusion=0;
    check(course.supply()==detachedSupply,"birth detaches maternal perfusion dependency");
    for(int i=0;i<800;++i){clock+=.05f;course.step(.05f,clock,64,1,1,1,true);}
    check(course.phase==LifePhase::Aging&&course.reserve<.1f&&!course.canReproduce,"aging reduces functional and reproductive reserves");
    course.die(clock);auto deadEvents=course.events.size();course.step(.1f,clock+1,64,1,1,1,true);
    check(course.phase==LifePhase::Dead&&course.events.size()==deadEvents,"course terminal state cannot resurrect");
    LifeCourse maternalLoss;maternalLoss.reset(true,true);maternalLoss.implanted=true;maternalLoss.placenta=1;maternalLoss.maternalSupport=0;
    check(maternalLoss.supply()==0 && maternalLoss.oxygenFactor()==0,"loss of maternal perfusion interrupts prenatal resources");
    maternalLoss.born=true;check(maternalLoss.supply()==1,"postnatal supply is independent of the maternal subject");
    LifeCourse blocked;blocked.config.receptivity=0;blocked.reset(true,true);
    for(int i=0;i<400;++i)blocked.step(.05f,i*.05f,32,1,1,1,true);
    check(!blocked.implanted&&!blocked.born&&!blocked.permitsDivision(32),"nonreceptive endometrium blocks implantation and development");
    LifeCourse strict;strict.config.requireFertilization=true;strict.reset(true,false);
    check(!strict.permitsDivision(1),"strict gametic start requires fertilization");
    LifeCourse neonatal;neonatal.reset(true,true);neonatal.born=true;neonatal.phase=LifePhase::Neonate;neonatal.neonatal=.35f;
    for(int i=0;i<100;++i)neonatal.step(.05f,i*.05f,64,1,1,0,false);
    check(neonatal.oxygenFactor()<.04f,"failed lung adaptation causes low oxygen delivery");
    World aged;aged.lifeCourse.config.agingOnset=1;aged.lifeCourse.config.agingRate=.2f;
    aged.reset(exampleSequence(Organism::Cat));aged.reasoner.enabled=false;
    for(int i=0;i<8000&&aged.running();++i)aged.step(.05f);
    check(aged.lifeCourse.born&&aged.lifeCourse.damageLoad>0&&aged.lifeState==LifeState::VitalFailure,"aging drives physiological failure instead of an age timer");
    check(aged.lifeCourse.phase==LifePhase::Dead,"vital failure records terminal course event");
    float terminalTime=aged.time;aged.environment.automatic=true;aged.step(.05f);
    check(aged.time==terminalTime,"system resources do not resurrect an aged subject");
    std::cout<<"GESTATION_OK implantation placenta birth neonatal_failure aging_terminal_failure\n";
    World world;world.reset(exampleSequence(Organism::Cat));
    for(int i=0;i<6000 && !world.mature();++i)world.step(.05f);
    check(world.mature() && world.running(),"initial maturation");
    const auto initialSites=world.body.size();const auto firstBirths=world.births;const float initialTime=world.time;
    for(int i=0;i<4800;++i)world.step(.05f);
    check(world.time>initialTime+239 && world.running() && world.hasVitalSigns(),"live simulation must continue after embryonic stage");
    check(world.body.size()>initialSites && world.growthSites>0 && world.sizeScale()>1.1f,"post-embryonic growth");
    check(world.births>firstBirths && world.naturalTurnovers>0,"ongoing adult cell generation and renewal");
    check(world.body.size()<=maxLiveCells && world.cells.size()<=world.body.size(),"bounded cell representation");
    world.cellBudget=world.body.size();const auto cappedSites=world.body.size();const auto cappedBirths=world.births;
    for(int i=0;i<2400;++i)world.step(.05f);
    check(world.running() && world.body.size()==cappedSites && world.births>cappedBirths,"budget must not stop adult renewal");
    const float stoppedTime=world.time;const auto stoppedBirths=world.births;const auto stoppedSpikes=world.physiology.spikes;
    world.stopGeneration();for(int i=0;i<100;++i)world.step(.05f);
    check(world.lifeState==LifeState::UserStopped && world.time==stoppedTime && world.births==stoppedBirths && world.physiology.spikes==stoppedSpikes,"explicit user stop freezes generation");
    World cold;cold.reset(defaultDNA);cold.environment.automatic=false;cold.environment.temperature=0;
    for(int i=0;i<300;++i)cold.step(.05f);
    check(cold.lifeState==LifeState::VitalFailure && !cold.hasVitalSigns(),"vital failure stops the simulation");
    const float deathTime=cold.time;cold.environment.automatic=true;
    for(int i=0;i<100;++i)cold.step(.05f);
    check(cold.time==deathTime && cold.cells.empty(),"no automatic resurrection after vital stop");
    cold.reset(defaultDNA);check(cold.running() && cold.cells.size()==1,"generate restarts a stopped world");
    World bacteria;bacteria.reset(exampleSequence(Organism::Bacterium));
    for(int i=0;i<3600;++i)bacteria.step(.05f);
    check(bacteria.running() && bacteria.births>63 && bacteria.releasedCells>0 && bacteria.cells.size()<=64,"continuous colony generation at its display cap");
    std::cout<<"LIFECYCLE_OK age="<<world.postEmbryonicAge<<" sites="<<world.body.size()<<" births="<<world.births<<" turnover="<<world.naturalTurnovers<<" scale="<<world.sizeScale()<<" colony_births="<<bacteria.births<<"\n";
}
}
