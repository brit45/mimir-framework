#pragma once
#include "include/json.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace evolution {
// Executable coarse model. Times are simulation seconds, coefficients are hypotheses,
// not fitted human gestational ages, lifespan estimates or clinical viability tests.
struct LifeCourseConfig {
    double ageSecondsPerSimulationSecond=1;
    bool enabled=true,requireFertilization=false;
    float receptivity=1,maternalPerfusion=1,placentalEfficiency=1,uterineContractility=1;
    float implantationRate=.25f,placentalRate=.15f,fetalMaturation=5,birthRate=.5f,neonatalRate=.4f;
    float maturityAge=120,agingOnset=1800,agingRate=.0004f;
    void validate() const {
        if(!std::isfinite(ageSecondsPerSimulationSecond)||ageSecondsPerSimulationSecond<=0||ageSecondsPerSimulationSecond>1.e9)throw std::invalid_argument("Echelle de l'age relatif hors ]0, 1e9].");
        for(float x:{receptivity,maternalPerfusion,placentalEfficiency,uterineContractility})if(!std::isfinite(x)||x<0||x>1)throw std::invalid_argument("Cycle de vie : condition normalisee hors [0,1].");
        for(float x:{implantationRate,placentalRate,birthRate,neonatalRate,agingRate})if(!std::isfinite(x)||x<0||x>10)throw std::invalid_argument("Cycle de vie : vitesse hors [0,10].");
        for(float x:{fetalMaturation,maturityAge,agingOnset})if(!std::isfinite(x)||x<0)throw std::invalid_argument("Cycle de vie : temps invalide.");
    }
    nlohmann::json json() const {return {{"age_seconds_per_simulation_second",ageSecondsPerSimulationSecond},{"enabled",enabled},{"require_fertilization",requireFertilization},{"receptivity",receptivity},{"maternal_perfusion",maternalPerfusion},{"placental_efficiency",placentalEfficiency},{"uterine_contractility",uterineContractility},{"implantation_rate",implantationRate},{"placental_rate",placentalRate},{"fetal_maturation",fetalMaturation},{"birth_rate",birthRate},{"neonatal_rate",neonatalRate},{"maturity_age",maturityAge},{"aging_onset",agingOnset},{"aging_rate",agingRate}};}
    static LifeCourseConfig fromJson(const nlohmann::json& j){
        LifeCourseConfig c;auto allowed=c.json();if(!j.is_object())throw std::invalid_argument("Cycle de vie : objet de configuration requis.");
        for(auto it=j.begin();it!=j.end();++it)if(!allowed.contains(it.key()))throw std::invalid_argument("Cycle de vie : cle inconnue "+it.key());
        c.enabled=j.value("enabled",c.enabled);c.requireFertilization=j.value("require_fertilization",c.requireFertilization);
        c.ageSecondsPerSimulationSecond=j.value("age_seconds_per_simulation_second",c.ageSecondsPerSimulationSecond);
#define LIFE_VALUE(field,key) c.field=j.value(key,c.field)
        LIFE_VALUE(receptivity,"receptivity");LIFE_VALUE(maternalPerfusion,"maternal_perfusion");LIFE_VALUE(placentalEfficiency,"placental_efficiency");LIFE_VALUE(uterineContractility,"uterine_contractility");LIFE_VALUE(implantationRate,"implantation_rate");LIFE_VALUE(placentalRate,"placental_rate");LIFE_VALUE(fetalMaturation,"fetal_maturation");LIFE_VALUE(birthRate,"birth_rate");LIFE_VALUE(neonatalRate,"neonatal_rate");LIFE_VALUE(maturityAge,"maturity_age");LIFE_VALUE(agingOnset,"aging_onset");LIFE_VALUE(agingRate,"aging_rate");
#undef LIFE_VALUE
        c.validate();return c;
    }
};
enum class LifePhase { Ovule,Zygote,Cleavage,Morula,Blastocyst,Implantation,Embryo,Fetus,Birth,Neonate,Growing,Mature,Aging,Dead };
inline const char* lifePhaseName(LifePhase p){
    switch(p){case LifePhase::Ovule:return "Ovule : activation autonome hypothetique";case LifePhase::Zygote:return "Zygote : contributions parentales";case LifePhase::Cleavage:return "Segmentation mitotique";case LifePhase::Morula:return "Morula simplifiee";case LifePhase::Blastocyst:return "Blastocyste : attente de receptivite";case LifePhase::Implantation:return "Nidation : adhesion / invasion reduites";case LifePhase::Embryo:return "Embryon : support placentaire";case LifePhase::Fetus:return "Foetus : maturation fonctionnelle";case LifePhase::Birth:return "Naissance : parturition reduite";case LifePhase::Neonate:return "Nouveau-ne : adaptation respiratoire";case LifePhase::Growing:return "Croissance postnatale";case LifePhase::Mature:return "Maturite somatique / fonction reproductive suivie";case LifePhase::Aging:return "Vieillissement : perte de reserve";default:return "Mort : defaillance vitale du modele";}
}
struct LifeCourse {
    LifeCourseConfig config;
    bool active=false,fertilized=false,implanted=false,born=false,canReproduce=false;
    LifePhase phase=LifePhase::Ovule;
    float implantation=0,placenta=0,delivery=0,neonatal=0,reserve=1,damageLoad=0,preimplantReserve=1,postnatalAge=0,phaseTime=0,maternalSupport=1;
    nlohmann::json events=nlohmann::json::array();
    void enter(LifePhase next,float time){if(next==phase)return;phase=next;phaseTime=0;events.push_back({{"phase",static_cast<int>(next)},{"label",lifePhaseName(next)},{"time",time}});}
    void reset(bool applicable,bool zygote){config.validate();auto c=config;*this=LifeCourse{};config=c;active=applicable&&config.enabled;fertilized=zygote;phase=zygote?LifePhase::Zygote:LifePhase::Ovule;events.push_back({{"phase",static_cast<int>(phase)},{"label",lifePhaseName(phase)},{"time",0}});}
    bool permitsDivision(size_t cells) const {return !active||((!config.requireFertilization||fertilized)&&(cells<32||implanted));}
    float maternalFlow() const {return config.maternalPerfusion*std::clamp(maternalSupport,0.f,1.f);}
    float supply() const {
        if(!active)return 1;
        if(born)return reserve;
        float early=preimplantReserve;
        float maternal=maternalFlow()*config.placentalEfficiency*(.55f+.45f*placenta);
        return implanted?maternal:early;
    }
    float oxygenFactor() const {if(!active)return 1;if(!born)return supply();return reserve*(phase==LifePhase::Neonate?std::max(.02f,neonatal):1.f);}
    float mediumPresence() const {return !active?1:born?1-neonatal:1;}
    void step(float dt,float time,size_t cells,float completion,float organHealth,float lungCapacity,bool functionalGametes){
        if(!active||phase==LifePhase::Dead)return;
        phaseTime+=dt;
        if(born){
            postnatalAge+=dt;
            if(neonatal>=.99f&&postnatalAge>config.agingOnset){damageLoad+=dt*config.agingRate;reserve=std::exp(-damageLoad);enter(LifePhase::Aging,time);}
            canReproduce=postnatalAge>=config.maturityAge&&functionalGametes&&reserve>.25f&&organHealth>.2f;
            if(phase==LifePhase::Neonate){neonatal=std::clamp(neonatal+dt*(lungCapacity<.1f?-.12f:config.neonatalRate*lungCapacity),0.f,1.f);if(neonatal>=.99f)enter(LifePhase::Growing,time);}
            if(phase==LifePhase::Growing&&postnatalAge>=config.maturityAge)enter(LifePhase::Mature,time);
            return;
        }
        if(cells<=1)return;
        if(cells<8){enter(LifePhase::Cleavage,time);return;}
        if(cells<16){enter(LifePhase::Morula,time);return;}
        if(!implanted){
            preimplantReserve=std::max(0.f,preimplantReserve-dt*.003f);
            if(cells<32){enter(LifePhase::Blastocyst,time);return;}
            if(config.receptivity<=0||maternalFlow()<=0){enter(LifePhase::Blastocyst,time);return;}
            enter(LifePhase::Implantation,time);
            implantation=std::clamp(implantation+dt*config.implantationRate*config.receptivity*maternalFlow(),0.f,1.f);
            if(implantation>=.99f){implanted=true;enter(LifePhase::Embryo,time);}else return;
        }
        placenta=std::clamp(placenta+dt*config.placentalRate*maternalFlow()*config.placentalEfficiency,0.f,1.f);
        if(phase==LifePhase::Embryo&&completion>.75f&&placenta>.75f&&organHealth>.2f)enter(LifePhase::Fetus,time);
        if(phase==LifePhase::Fetus&&phaseTime>=config.fetalMaturation&&completion>.97f&&placenta>.9f&&organHealth>.2f&&maternalFlow()>.1f)enter(LifePhase::Birth,time);
        if(phase==LifePhase::Birth){delivery=std::clamp(delivery+dt*config.birthRate*config.uterineContractility*std::clamp(maternalSupport,0.f,1.f),0.f,1.f);if(delivery>=.99f){born=true;neonatal=.35f;enter(LifePhase::Neonate,time);}}
    }
    void die(float time){if(active)enter(LifePhase::Dead,time);canReproduce=false;}
    nlohmann::json json() const{return {{"schema_version",1},{"scope","executable_reduced_hypothesis_not_calibrated_biology"},{"time_unit","simulation_seconds"},{"active",active},{"phase",lifePhaseName(phase)},{"fertilized",fertilized},{"implanted",implanted},{"born",born},{"fertile",canReproduce},{"implantation",implantation},{"placenta",placenta},{"delivery",delivery},{"neonatal_adaptation",neonatal},{"postnatal_age",postnatalAge},{"reserve",reserve},{"damage_load",damageLoad},{"supply",supply()},{"maternal_flow",maternalFlow()},{"config",config.json()},{"events",events}};}
};
}
