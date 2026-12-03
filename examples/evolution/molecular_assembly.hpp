#pragma once
#include "biology_types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
namespace evolution {
// Coarse normalized material units; explicitly supplied sources, no protein folding inference.
struct MolecularAssembly {
    std::array<double,proteinRoleCount> free{};
    double actinFilaments=0,myosinFilaments=0,sarcomeres=0,mucinDimers=0,mucinGel=0;
    double hemoglobin=0,boundHemoglobin=0,fibrin=0;
    double redCells=0,whiteCells=0,megakaryocytes=0,platelets=0,activatedPlatelets=0,plateletPlug=0;
    double secretedSaliva=0,bloodLost=0,proteinSupplied=0,proteinDegraded=0;
    bool bloodEnabled=false,mammalianPlatelets=false;
    double amount(ProteinRole role) const{return free[static_cast<size_t>(role)];}
    double& amount(ProteinRole role){return free[static_cast<size_t>(role)];}
    double proteinMass() const {
        double sum=0;for(auto value:free)sum+=value;
        return sum+actinFilaments+myosinFilaments+2*sarcomeres+2*(mucinDimers+mucinGel)+4*(hemoglobin+boundHemoglobin)+fibrin;
    }
    float muscleCapacity() const{return static_cast<float>(sarcomeres/(.2+sarcomeres));}
    float oxygenCapacity() const{return static_cast<float>(boundHemoglobin/(.1+boundHemoglobin));}
    float seal() const{return static_cast<float>(std::clamp(.6*plateletPlug+.8*fibrin,0.,1.));}
    float salivaViscosity(float water) const{return static_cast<float>(1+3*mucinGel/(.1+std::max(0.f,water)));}
    void step(float dt,const std::array<float,proteinRoleCount>& sources,float marrow,float immune,float water,float injury,float energy) {
        for(size_t i=0;i<free.size();++i){double added=dt*std::max(0.f,sources[i])*std::clamp(energy,0.f,1.f);free[i]+=added;proteinSupplied+=added;}
        auto transfer=[&](double& a,double& b,double rate){double q=std::min(a,dt*rate*a);a-=q;b+=q;};
        transfer(amount(ProteinRole::Actin),actinFilaments,.25);transfer(amount(ProteinRole::Myosin),myosinFilaments,.25);
        double pair=std::min({actinFilaments,myosinFilaments,dt*.2*std::min(actinFilaments,myosinFilaments)});
        actinFilaments-=pair;myosinFilaments-=pair;sarcomeres+=pair;
        double dimer=std::min(amount(ProteinRole::Mucin)/2,dt*.15*amount(ProteinRole::Mucin));
        amount(ProteinRole::Mucin)-=2*dimer;mucinDimers+=dimer;
        transfer(mucinDimers,mucinGel,.12*std::clamp(water,0.f,1.f));
        secretedSaliva+=dt*.03*mucinGel*std::clamp(water,0.f,1.f);
        if(bloodEnabled){
            double hb=std::min({amount(ProteinRole::AlphaGlobin)/2,amount(ProteinRole::BetaGlobin)/2,dt*.15*std::min(amount(ProteinRole::AlphaGlobin),amount(ProteinRole::BetaGlobin))});
            amount(ProteinRole::AlphaGlobin)-=2*hb;amount(ProteinRole::BetaGlobin)-=2*hb;hemoglobin+=hb;
            redCells=std::max(0.,redCells+dt*(.03*marrow-.005*redCells));
            whiteCells=std::max(0.,whiteCells+dt*(.02*immune-.01*whiteCells));
            if(mammalianPlatelets)megakaryocytes=std::max(0.,megakaryocytes+dt*(.015*marrow-.01*megakaryocytes));
            platelets=std::max(0.,platelets+dt*((mammalianPlatelets?.08*megakaryocytes:.03*marrow)-.01*platelets));
            double loaded=std::min({hemoglobin,std::max(0.,redCells-boundHemoglobin),dt*.4*hemoglobin});hemoglobin-=loaded;boundHemoglobin+=loaded;
            double activation=std::min(platelets,dt*.7*std::clamp(injury,0.f,1.f)*platelets);platelets-=activation;activatedPlatelets+=activation;
            transfer(activatedPlatelets,plateletPlug,.5);
            transfer(amount(ProteinRole::Fibrinogen),fibrin,.4*std::clamp(injury,0.f,1.f)*std::min(1.,activatedPlatelets+plateletPlug));
            double lostHb=boundHemoglobin*(1-std::exp(-dt*.005));boundHemoglobin-=lostHb;proteinDegraded+=4*lostHb;
            plateletPlug*=std::exp(-dt*.01);activatedPlatelets*=std::exp(-dt*.02);
            bloodLost+=dt*.03*std::clamp(injury,0.f,1.f)*(1-seal());
        }
        auto degrade=[&](double& value,double units=1){double lost=value*(1-std::exp(-dt*.003));value-=lost;proteinDegraded+=lost*units;};
        for(auto& value:free)degrade(value);
        degrade(actinFilaments);degrade(myosinFilaments);degrade(sarcomeres,2);degrade(mucinDimers,2);degrade(mucinGel,2);
        degrade(hemoglobin,4);degrade(boundHemoglobin,4);degrade(fibrin);
    }
};
struct ReproductiveState {
    ReproductivePlan plan=ReproductivePlan::None;
    double germCells=0,primaryOocytes=0,secondaryOocytes=0,polarBodies=0;
    double spermatocytes=0,spermatids=0,sperm=0,ovulations=0,broadcastGametes=0;
    double sertoli=0,leydig=0,granulosa=0,theca=0;
    float maturity=0;
    void step(float dt,float activity,float age,float fsh,float lh){
        if(plan==ReproductivePlan::None)return;
        maturity=std::clamp((age-90)/30,0.f,1.f); // Game age, not biological seconds.
        germCells+=dt*.03*activity;
        bool ovarian=plan==ReproductivePlan::Ovarian||plan==ReproductivePlan::Hermaphrodite;
        bool testicular=plan==ReproductivePlan::Testicular||plan==ReproductivePlan::Hermaphrodite;
        double drive=activity*maturity*(plan==ReproductivePlan::Hermaphrodite?1.:std::min(1.f,fsh+lh));
        if(plan==ReproductivePlan::Gonadal){double n=std::min(germCells,dt*.02*activity*maturity);germCells-=n;broadcastGametes+=n;}
        if(testicular){sertoli+=dt*.02*(activity-std::min(1.,sertoli));leydig+=dt*.02*(activity-std::min(1.,leydig));
            double n=std::min(germCells,dt*.02*drive);germCells-=n;spermatocytes+=n;
            double meiosis=std::min(spermatocytes,dt*.1*drive*spermatocytes);spermatocytes-=meiosis;spermatids+=4*meiosis;
            double mature=std::min(spermatids,dt*.1*drive*spermatids);spermatids-=mature;sperm+=mature;}
        if(ovarian){granulosa+=dt*.02*(activity-std::min(1.,granulosa));theca+=dt*.02*(activity-std::min(1.,theca));
            double n=std::min(germCells,dt*.01*activity);germCells-=n;primaryOocytes+=n;
            double meiosis=std::min(primaryOocytes,dt*.03*drive*primaryOocytes);primaryOocytes-=meiosis;secondaryOocytes+=meiosis;polarBodies+=meiosis;ovulations+=meiosis;
            // Secondary oocytes remain at meiosis II; no fertilization or embryo created.
        }
    }
};
} // namespace evolution
