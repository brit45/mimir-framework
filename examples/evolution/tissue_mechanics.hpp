#pragma once
#include "biology_types.hpp"
#include "biological_knowledge.hpp"
#include "Models/MLP/BasicMLPModel.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <limits>

namespace evolution {
struct BioPoint {float x=0,y=0,z=0;};
inline BioPoint operator+(BioPoint a,BioPoint b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline BioPoint operator-(BioPoint a,BioPoint b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline BioPoint operator*(BioPoint a,float b){return {a.x*b,a.y*b,a.z*b};}
inline float bioLength(BioPoint p){return std::sqrt(p.x*p.x+p.y*p.y+p.z*p.z);}
inline BioPoint spline(const std::vector<BioPoint>& points,float t) {
    if(points.empty())return {};
    if(points.size()==1)return points[0];
    float x=std::clamp(t,0.f,1.f)*(points.size()-1);size_t i=std::min(points.size()-2,static_cast<size_t>(x));float u=x-i;
    auto a=points[i?i-1:0],b=points[i],c=points[i+1],d=points[std::min(i+2,points.size()-1)];
    return (b*2+(c-a)*u+(a*2-b*5+c*4-d)*(u*u)+(b*3-a-c*3+d)*(u*u*u))*.5f;
}
enum class FoldMechanism { Smooth, SignalingPattern, ConstrainedGrowth, Hypothesis };
inline const char* mechanismName(FoldMechanism m){switch(m){case FoldMechanism::Smooth:return "Surface lisse (contrainte connue)";case FoldMechanism::SignalingPattern:return "Motif de signalisation (simplifie)";case FoldMechanism::ConstrainedGrowth:return "Croissance contrainte (mecanisme)";default:return "Hypothese de repli bornee par IA";}}
struct MaterialDecision {float amplitude=0,stiffness=1,anisotropy=1,predictedCost=0,measuredCost=0;};
// A learned surrogate of a SYNTHETIC mechanical cost, not a biological oracle.
// Training data are generated locally from an explicit elastic toy objective.
class HypothesisPolicy {
    BasicMLPModel model;
public:
    float initialLoss=0,finalLoss=0;
    static float cost(float strain,float energy,float amplitude,float stiffness,float anisotropy) {
        float residual=strain-.35f*amplitude*amplitude;
        return residual*residual+.08f*stiffness*amplitude*amplitude+.2f*std::pow(std::max(0.f,amplitude-energy),2)+.03f*std::pow(anisotropy-1,2);
    }
    HypothesisPolicy() {
        BasicMLPModel::Config cfg;cfg.input_dim=8;cfg.hidden_dim=12;cfg.hidden_layers=1;cfg.output_dim=1;
        model.buildFromConfig(cfg);model.allocateParams();model.initializeWeights("xavier",2026);
        std::mt19937 random(7331);std::uniform_real_distribution<float> u(0,1);
        std::vector<std::vector<float>> inputs;std::vector<float> targets;
        for(int i=0;i<320;++i){std::vector<float> x(8);for(auto& v:x)v=u(random);
            x[5]=.6f+x[5]*.9f;x[6]=.8f+x[6]*.4f;inputs.push_back(x);targets.push_back(cost(x[0],x[3],x[4],x[5],x[6]));}
        auto loss=[&](){float sum=0;for(size_t i=256;i<inputs.size();++i){float d=model.forwardPass(inputs[i],false)[0]-targets[i];sum+=d*d;}return sum/64;};
        initialLoss=loss();Optimizer optimizer;optimizer.type=OptimizerType::SGD;optimizer.decay_strategy=LRDecayStrategy::NONE;
        for(size_t step=0;step<768;++step){size_t i=step%256;model.trainStep(inputs[i],{targets[i]},optimizer,.025f);}
        finalLoss=loss();
    }
    MaterialDecision choose(float strain,float adhesion,float oxygen,float energy,float progress) {
        MaterialDecision best;float baseline=cost(strain,energy,0,1,1);best.measuredCost=baseline;
        float predictedBest=std::numeric_limits<float>::infinity();
        for(float amplitude:{0.f,.15f,.3f,.5f,.7f,.9f})for(float stiffness:{.6f,1.f,1.5f}) {
            float anisotropy=std::clamp(1+.15f*(adhesion-.5f),.8f,1.2f);
            const float measured=cost(strain,energy,amplitude,stiffness,anisotropy);
            // Exact, auditable safeguards override the surrogate's suggestions.
            if(amplitude>energy+.1f || measured>baseline+.005f || oxygen<.25f)continue;
            auto result=model.forwardPass(std::vector<float>{strain,adhesion,oxygen,energy,amplitude,stiffness,anisotropy,progress},false);
            if(result.size()!=1 || !std::isfinite(result[0]))continue;
            if(result[0]<predictedBest){predictedBest=result[0];best={amplitude,stiffness,anisotropy,result[0],measured};}
        }
        return best;
    }
    static HypothesisPolicy& shared(){static HypothesisPolicy policy;return policy;}
};
struct TissueSheet {
    OrganId organ=OrganId::None;FoldMechanism mechanism=FoldMechanism::Hypothesis;
    std::vector<size_t> sites;
    std::vector<BioPoint> controls;
    float amplitude=0,stiffness=1,anisotropy=1,strain=0;
};
class TissueMechanics {
    Organism kind=Organism::Generic;
    float elapsed=0,nextUpdate=0,maturation=0;
    std::vector<BioPoint> offsets;
public:
    std::vector<TissueSheet> sheets;
    uint64_t decisions=0,rejected=0;
    float meanStrain=0,elasticEnergy=0;
    MaterialDecision lastDecision;
    template<class Sites> void configure(Organism organism,const Sites& sites) {
        *this=TissueMechanics{};kind=organism;offsets.resize(sites.size());
        if(!animal(kind))return;
        for(auto organ:{OrganId::Skin,OrganId::Stomach,OrganId::Intestine,OrganId::Brain,OrganId::Mesoglea}) {
            TissueSheet sheet;sheet.organ=organ;
            for(size_t i=0;i<sites.size();++i)if(sites[i].organ==organ)sheet.sites.push_back(i);
            if(sheet.sites.empty())continue;
            std::stable_sort(sheet.sites.begin(),sheet.sites.end(),[&](size_t a,size_t b){
                const auto& x=sites[a];const auto& y=sites[b];
                float u=kind==Organism::Generic?x.y:x.x,v=kind==Organism::Generic?y.y:y.x;
                return u==v?x.z<y.z:u<v;
            });
            if(organ==OrganId::Brain && (kind==Organism::Mouse || !vertebrate(kind)))sheet.mechanism=FoldMechanism::Smooth;
            else if((organ==OrganId::Intestine || organ==OrganId::Stomach) && kind==Organism::Mouse)sheet.mechanism=FoldMechanism::SignalingPattern;
            else if(organ==OrganId::Brain && (kind==Organism::Cat || kind==Organism::Dolphin))sheet.mechanism=FoldMechanism::ConstrainedGrowth;
            else sheet.mechanism=FoldMechanism::Hypothesis;
            sheets.push_back(std::move(sheet));
        }
    }
    template<class Site> void addSite(size_t index,const Site& site) {
        offsets.resize(index+1);
        for(auto& sheet:sheets)if(sheet.organ==site.organ)sheet.sites.push_back(index);
        nextUpdate=0;
    }
    BioPoint offset(size_t slot) const {return slot<offsets.size()?offsets[slot]:BioPoint{};}
    float stiffness(OrganId organ) const {for(const auto& s:sheets)if(s.organ==organ)return s.stiffness;return 1;}
    template<class Cells,class Sites> void step(float dt,const Cells& cells,const Sites& sites,const Morphology& morphology,float oxygen,float hormone) {
        if(!animal(kind))return;
        elapsed+=dt;
        const float progress=static_cast<float>(cells.size())/std::max(size_t(1),sites.size());
        maturation=std::max(maturation,std::clamp((progress-.5f)*2,0.f,1.f));
        if(elapsed<nextUpdate)return;
        nextUpdate=elapsed+1;
        float energy=0;for(const auto& c:cells)energy+=std::min(1.f,c.energy);energy/=std::max(size_t(1),cells.size());
        meanStrain=elasticEnergy=0;
        for(auto& sheet:sheets) {
            float measured=0;size_t count=0;
            for(const auto& c:cells)if(c.organ==sheet.organ){const auto& target=sites[c.slot];measured+=bioLength({c.x-target.x,c.y-target.y,c.z-target.z})/40;++count;}
            sheet.strain=std::clamp((count?measured/count:0)+.4f*morphology.length*maturation,0.f,1.f);
            MaterialDecision decision;
            if(sheet.mechanism!=FoldMechanism::Smooth && maturation>0){decision=HypothesisPolicy::shared().choose(sheet.strain,morphology.width,oxygen,energy,progress);++decisions;lastDecision=decision;}
            sheet.stiffness=decision.stiffness;sheet.anisotropy=decision.anisotropy;
            sheet.amplitude=6*decision.amplitude*maturation;
            // A signal-pattern template is kept separate from compression-driven folding.
            if(sheet.mechanism==FoldMechanism::SignalingPattern)sheet.amplitude*=.6f+.4f*std::clamp(hormone,0.f,1.f);
            meanStrain+=sheet.strain;elasticEnergy+=decision.measuredCost;
            sheet.controls.clear();
            for(int k=0;k<7;++k){float t=k/6.f;sheet.controls.push_back({0,0,sheet.amplitude*std::sin(t*3.14159265f)*std::sin(t*9.42478f+.37f)});}
            for(size_t k=0;k<sheet.sites.size();++k)offsets[sheet.sites[k]]=spline(sheet.controls,sheet.sites.size()>1?static_cast<float>(k)/(sheet.sites.size()-1):.5f);
        }
        if(!sheets.empty())meanStrain/=sheets.size();
    }
};
} // namespace evolution
