#pragma once
#include "biology_types.hpp"
#include "molecular_assembly.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace evolution {
inline float saturate(float x){return std::clamp(x,0.f,1.f);}
struct Organ {
    OrganId id=OrganId::None;Tissue tissue=Tissue::Stem;
    float x=0,y=0,z=0,formation=0,activity=0,damage=0;
    size_t target=0,live=0;
};
struct Hormone {float level=0,secretion=0,clearance=.25f;bool enabled=false;};
struct Fluid {float volume=1,oxygen=1,glucose=1,waste=0,co2=0;bool enabled=false;};
struct NeuralNode {
    uint64_t id=0;float x=0,y=0,z=0,potential=0,refractory=0,trace=0;
    bool sensory=false,motor=false,fired=false;
};
struct Synapse {size_t from=0,to=0;float weight=.35f;};
struct Vessel {size_t from=0,to=0;};
class Physiology {
    Organism kind=Organism::Generic;
    size_t topology=0;
    float growth=0,elapsed=0,progress=0;
    template<class Cells> void rebuildNerves(const Cells& cells) {
        size_t hash=0;for(const auto& c:cells)if(c.tissue==Tissue::Neural || c.tissue==Tissue::Sensory || c.tissue==Tissue::Muscle)hash=hash*131+static_cast<size_t>(c.id);
        if(hash==topology)return;
        topology=hash;
        std::unordered_map<uint64_t,NeuralNode> previous;for(const auto& n:nodes)previous.emplace(n.id,n);
        nodes.clear();synapses.clear();
        for(const auto& c:cells)if(c.tissue==Tissue::Neural || c.tissue==Tissue::Sensory || c.tissue==Tissue::Muscle){
            NeuralNode n;n.id=c.id;n.x=c.x;n.y=c.y;n.z=c.z;n.sensory=c.tissue==Tissue::Sensory;n.motor=c.tissue==Tissue::Muscle;
            auto old=previous.find(n.id);if(old!=previous.end()){n.potential=old->second.potential;n.trace=old->second.trace;n.refractory=old->second.refractory;}
            nodes.push_back(n);
        }
        for(size_t i=0;i<nodes.size();++i){
            std::vector<std::pair<float,size_t>> nearest;
            for(size_t j=0;j<nodes.size();++j)if(j!=i){float dx=nodes[i].x-nodes[j].x,dy=nodes[i].y-nodes[j].y,dz=nodes[i].z-nodes[j].z;nearest.push_back({dx*dx+dy*dy+dz*dz,j});}
            std::sort(nearest.begin(),nearest.end());
            for(size_t k=0;k<std::min(size_t(3),nearest.size());++k)synapses.push_back({i,nearest[k].second,.35f});
            // Nearest predecessor forms a spanning structure, avoiding isolated anatomical clusters.
            if(i){size_t best=0;float distance=std::numeric_limits<float>::max();for(auto entry:nearest)if(entry.second<i && entry.first<distance){best=entry.second;distance=entry.first;}
                if(std::none_of(synapses.begin(),synapses.end(),[&](const Synapse& e){return e.from==i && e.to==best;})){synapses.push_back({i,best,.25f});synapses.push_back({best,i,.25f});}}
        }
    }
public:
    std::vector<Organ> organs;
    std::array<Hormone,hormoneCount> hormones{};
    std::array<Fluid,fluidCount> fluids{};
    std::vector<NeuralNode> nodes;
    std::vector<Synapse> synapses;
    std::vector<Vessel> vessels;
    float neuralDrive=0,bloodFlow=1,glycogen=.5f,stress=0,health=1;
    double endocytosed=0,exocytosed=0,absorbedFood=0,oxygenTaken=0,co2Released=0,filteredWaste=0,excretedUrine=0,totalFlow=0;
    uint64_t spikes=0,apoptoses=0,repairDivisions=0;
    bool nervesEnabled=true;
    MolecularAssembly assembly;
    ReproductiveState reproduction;
    bool gameProteinSources=true;
    float activity(OrganId id) const {for(const auto& o:organs)if(o.id==id)return o.activity;return 0;}
    const Organ* find(OrganId id) const {for(const auto& o:organs)if(o.id==id)return &o;return nullptr;}
    Organ* find(OrganId id){for(auto& o:organs)if(o.id==id)return &o;return nullptr;}
    float hormone(HormoneId id) const{return hormones[static_cast<size_t>(id)].level;}
    Fluid& fluid(FluidId id){return fluids[static_cast<size_t>(id)];}
    const Fluid& fluid(FluidId id) const{return fluids[static_cast<size_t>(id)];}
    float clearance() const {return .3f+.7f*std::max(activity(OrganId::Kidneys),activity(OrganId::Liver));}
    float immunity() const{return activity(OrganId::Spleen);}
    float availableOxygen() const {return vertebrate(kind)?fluid(FluidId::Blood).oxygen:fluid(FluidId::Interstitial).oxygen;}
    float delivery() const {
        if(!animal(kind))return 1;
        const auto& f=fluid(vertebrate(kind)?FluidId::Blood:FluidId::Interstitial);
        float perfusion=vertebrate(kind)?bloodFlow:1;
        return std::clamp(.12f+.88f*std::min(f.oxygen,f.glucose)*perfusion,.05f,1.f);
    }
    float growthFactor() const{return std::clamp(.8f+.1f*growth+.45f*hormone(HormoneId::Growth)-.2f*hormone(HormoneId::Cortisol),.5f,1.3f);}
    template<class Sites> void configure(Organism organism,Sites& sites,const Morphology& morphology,ReproductivePlan plan=ReproductivePlan::Undifferentiated) {
        *this=Physiology{};reproduction.plan=plan;kind=organism;growth=morphology.length;
        if(!animal(kind)){for(auto& f:fluids)f.enabled=false;return;}
        const bool complex=vertebrate(kind);
        auto defaultOrgan=[&](Tissue t){switch(t){
            case Tissue::Neural:return kind==Organism::Jellyfish?OrganId::NerveNet:OrganId::Brain;
            case Tissue::Skin:return OrganId::Skin;case Tissue::Muscle:return OrganId::Muscles;
            case Tissue::Bone:return OrganId::Skeleton;case Tissue::Connective:return OrganId::Connective;
            case Tissue::Cardiac:return OrganId::Heart;case Tissue::Pulmonary:return OrganId::Lungs;case Tissue::Gill:return OrganId::Gills;
            case Tissue::Digestive:return OrganId::Intestine;case Tissue::Vascular:return OrganId::Vessels;case Tissue::Mesoglea:return OrganId::Mesoglea;
            default:return OrganId::None;}};
        for(auto& s:sites){s.organ=defaultOrgan(s.tissue);s.lineage=lineageOf(s.tissue);
            if(kind==Organism::Jellyfish)s.lineage=s.tissue==Tissue::Digestive?Lineage::Endoderm:Lineage::Ectoderm;
        }
        std::vector<bool> reserved(sites.size(),false);
        auto add=[&](OrganId id,Tissue tissue,float x,float y,float z,size_t count=1,Lineage lineage=Lineage::Any){
            for(size_t k=0;k<count;++k){
                size_t best=sites.size();float distance=std::numeric_limits<float>::max();
                std::array<size_t,tissueCount> counts{};std::array<size_t,organCount> organCounts{};for(const auto& s:sites){++counts[static_cast<size_t>(s.tissue)];++organCounts[static_cast<size_t>(s.organ)];}
                for(size_t i=0;i<sites.size();++i){const auto& s=sites[i];
                    // Keep scarce original organs and already assigned specialist patches.
                    if((s.organ!=OrganId::None && organCounts[static_cast<size_t>(s.organ)]<=1) || reserved[i] || s.tissue>=Tissue::Hepatic || s.tissue==Tissue::Stem || counts[static_cast<size_t>(s.tissue)]<=1)continue;
                    if(s.tissue==Tissue::Cardiac || s.tissue==Tissue::Pulmonary || s.tissue==Tissue::Gill || s.tissue==Tissue::Digestive)continue;
                    float dx=s.x-x,dy=s.y-y,dz=s.z-z,d=dx*dx+dy*dy+dz*dz;
                    if(d<distance){distance=d;best=i;}
                }
                if(best==sites.size())break;
                reserved[best]=true;auto& site=sites[best];site.tissue=tissue;site.organ=id;site.lineage=lineage==Lineage::Any?lineageOf(tissue):lineage;
            }
        };
        const bool upright=evolution::upright(kind);
        auto patch=[&](OrganId id,Tissue t,float longitudinal,float lateral,float depth,size_t count=1,Lineage lineage=Lineage::Any){
            if(kind==Organism::Human){
                float x=lateral,y=longitudinal,z=depth;
                switch(id){
                    case OrganId::Brain:x=0;y=-132;z=0;break;
                    case OrganId::Heart:x=-6;y=-59;z=6;break;
                    case OrganId::Lungs:x=lateral;y=-60;z=2;break;
                    case OrganId::Liver:x=12;y=-27;z=5;break;
                    case OrganId::Pancreas:x=0;y=-23;z=-8;break;
                    case OrganId::Stomach:x=-12;y=-30;z=8;break;
                    case OrganId::Intestine:x=lateral;y=-4;z=7;break;
                    case OrganId::Kidneys:x=depth<0?-14:14;y=-23;z=-10;break;
                    case OrganId::Bladder:x=0;y=20;z=7;break;
                    case OrganId::Pituitary:x=0;y=-130;z=5;break;
                    case OrganId::Thyroid:x=0;y=-88;z=7;break;
                    case OrganId::Adrenals:x=depth<0?-14:14;y=-34;z=-10;break;
                    case OrganId::SpinalCord:x=0;y=-64;z=-12;break;
                    case OrganId::SalivaryGlands:x=depth<0?-13:13;y=-115;z=9;break;
                    case OrganId::Eyes:x=depth<0?-8:8;y=-137;z=16;break;
                    case OrganId::Ears:x=depth<0?-21:21;y=-132;z=0;break;
                    case OrganId::Spleen:x=-17;y=-28;z=-4;break;
                    case OrganId::ExternalGenitalia:x=0;y=34;z=15;break;
                    default:break;
                }
                add(id,t,x,y,z,count,lineage);return;
            }
            add(id,t,upright?lateral:longitudinal,upright?longitudinal:lateral,depth,count,lineage);
        };
        // Existing digestive sites form two connected functional compartments.
        bool stomach=false;for(auto& s:sites)if(s.tissue==Tissue::Digestive && !stomach){s.organ=OrganId::Stomach;stomach=true;}
        if(complex || kind==Organism::Slug){
            if(std::none_of(sites.begin(),sites.end(),[](const auto& s){return s.organ==OrganId::Brain;}))patch(OrganId::Brain,Tissue::Neural,-64,-8,0,3,Lineage::Ectoderm);
        }
        if(kind==Organism::Human){
            patch(OrganId::Heart,Tissue::Cardiac,-59,-6,6,2);
            patch(OrganId::Lungs,Tissue::Pulmonary,-60,-12,2,3);patch(OrganId::Lungs,Tissue::Pulmonary,-60,12,2,3);
            patch(OrganId::Stomach,Tissue::Digestive,-30,-12,8,2);
            patch(OrganId::Intestine,Tissue::Digestive,-4,-8,7,2);patch(OrganId::Intestine,Tissue::Digestive,-4,8,7,2);
            patch(OrganId::Vessels,Tissue::Vascular,-35,0,-5,3);
        }
        if(complex){
            patch(OrganId::Liver,Tissue::Hepatic,12,12,-15,2);
            patch(OrganId::Pancreas,Tissue::Pancreatic,0,12,-15,2);
            patch(OrganId::Kidneys,Tissue::Renal,22,-8,16,2);
            patch(OrganId::Bladder,Tissue::Renal,36,14,-12,1,Lineage::Endoderm);
            patch(OrganId::Pituitary,Tissue::Endocrine,-60,0,0,1,Lineage::Ectoderm);
            patch(OrganId::Thyroid,Tissue::Endocrine,-36,0,-15,1,Lineage::Endoderm);
            patch(OrganId::Adrenals,Tissue::Endocrine,18,-12,16,1,Lineage::Mesoderm);
            patch(OrganId::Adrenals,Tissue::Endocrine,18,-12,-16,1,Lineage::Ectoderm);
            patch(OrganId::Gonads,Tissue::Reproductive,36,10,10,2);
            const bool mammal=kind!=Organism::Loach;
            if(mammal)patch(OrganId::SalivaryGlands,Tissue::Digestive,-60,8,12,2,Lineage::Ectoderm);
            if(plan==ReproductivePlan::Ovarian){
                patch(OrganId::Ovaries,Tissue::Reproductive,30,8,16,2);
                patch(OrganId::Oviducts,Tissue::Reproductive,32,10,-12);
                if(mammal){patch(OrganId::Uterus,Tissue::Reproductive,35,12,0);patch(OrganId::Vagina,Tissue::Reproductive,42,12,0);}
            }else if(plan==ReproductivePlan::Testicular){
                patch(OrganId::Testes,Tissue::Reproductive,42,14,16,2);
                patch(OrganId::VasDeferens,Tissue::Reproductive,36,12,-12);
                if(mammal){patch(OrganId::Epididymis,Tissue::Reproductive,40,12,16);patch(OrganId::Prostate,Tissue::Reproductive,34,14,0);
                    // Accessory glands vary by species; dolphins lack seminal vesicles.
                    if(evolution::upright(kind)||kind==Organism::Mouse)patch(OrganId::SeminalVesicles,Tissue::Reproductive,32,12,0);}
            }
            if(mammal&&(plan==ReproductivePlan::Ovarian||plan==ReproductivePlan::Testicular))patch(OrganId::ExternalGenitalia,Tissue::Reproductive,46,14,0);
            patch(OrganId::Spleen,Tissue::Immune,0,-12,-16,2);
            patch(OrganId::SpinalCord,Tissue::Neural,0,-4,0,2);
            patch(OrganId::Eyes,Tissue::Sensory,-64,-4,18,2);
            patch(OrganId::Ears,Tissue::Sensory,-52,-12,-18);
            patch(kind==Organism::Loach?OrganId::StemNiche:OrganId::Marrow,Tissue::Stem,18,0,0,1,Lineage::Mesoderm);
            patch(OrganId::StemNiche,Tissue::Stem,-35,0,0,1,Lineage::Ectoderm);
            patch(OrganId::StemNiche,Tissue::Stem,0,12,0,1,Lineage::Endoderm);
        }else {
            if(kind==Organism::Slug){patch(OrganId::Liver,Tissue::Hepatic,0,0,-12);patch(OrganId::Kidneys,Tissue::Renal,24,0,12);patch(OrganId::Gonads,Tissue::Reproductive,12,0,12);patch(OrganId::Eyes,Tissue::Sensory,-65,-20,12);}
            if(kind==Organism::Slug)patch(OrganId::ReproductiveDucts,Tissue::Reproductive,18,0,12);
            if(kind==Organism::Jellyfish)patch(OrganId::Gonads,Tissue::Reproductive,15,0,0,1,Lineage::Ectoderm);
            patch(OrganId::StemNiche,Tissue::Stem,0,0,0);
        }
        for(const auto& s:sites)if(s.organ!=OrganId::None){
            auto* o=find(s.organ);if(!o){organs.push_back({});o=&organs.back();o->id=s.organ;o->tissue=s.tissue;}
            ++o->target;o->x+=s.x;o->y+=s.y;o->z+=s.z;
        }
        for(auto& o:organs){o.x/=o.target;o.y/=o.target;o.z/=o.target;}
        auto heart=find(OrganId::Heart);if(heart){size_t index=static_cast<size_t>(heart-organs.data());for(size_t i=0;i<organs.size();++i)if(i!=index)vessels.push_back({index,i});}
        for(size_t i=0;i<hormoneCount;++i)hormones[i].enabled=complex || i==static_cast<size_t>(HormoneId::Growth) || i==static_cast<size_t>(HormoneId::Morphogen);
        for(auto& f:fluids)f.enabled=false;
        fluid(FluidId::Interstitial).enabled=true;fluid(FluidId::Digestive).enabled=true;
        if(complex){for(auto id:{FluidId::Blood,FluidId::Lymph,FluidId::CSF,FluidId::Urine,FluidId::Plasma})fluid(id).enabled=true;}
        if(find(OrganId::SalivaryGlands)||kind==Organism::Slug||kind==Organism::Loach)fluid(FluidId::Saliva).enabled=true;
        assembly.bloodEnabled=complex;assembly.mammalianPlatelets=complex&&kind!=Organism::Loach;
        if(kind==Organism::Slug){fluid(FluidId::Hemolymph).enabled=true;fluid(FluidId::Urine).enabled=true;}
        fluid(FluidId::Urine).volume=0;fluid(FluidId::Digestive).volume=.3f;
    }
    template<class Sites> void refreshTargets(const Sites& sites) {
        for(auto& o:organs){o.target=0;o.x=o.y=o.z=0;}
        for(const auto& s:sites)if(auto* o=find(s.organ)){++o->target;o->x+=s.x;o->y+=s.y;o->z+=s.z;}
        for(auto& o:organs)if(o.target){o.x/=o.target;o.y/=o.target;o.z/=o.target;}
    }
    template<class Cells,class Environment> void step(float dt,const Cells& cells,const Environment& env,float development,const Morphology&,float adultAge=0,const std::array<float,proteinRoleCount>& annotatedSources={},bool gameSources=true) {
        if(!animal(kind))return;
        elapsed+=dt;progress=saturate(development);
        for(auto& o:organs){o.live=0;o.activity=0;}
        for(const auto& c:cells){auto* o=find(c.organ);if(o){++o->live;o->activity+=saturate(c.energy/.6f)*(1-c.damage)*(c.hasCodingPotential()?(.75f+.5f*c.traits.efficiency):0.f);}}
        for(auto& o:organs){o.formation=saturate(static_cast<float>(o.live)/std::max(size_t(1),o.target));o.activity=saturate(o.activity/std::max(size_t(1),o.target))*(1-saturate(o.damage));}
        const bool complex=vertebrate(kind);gameProteinSources=gameSources;
        const float reproductiveActivity=std::max({activity(OrganId::Gonads),activity(OrganId::Ovaries),activity(OrganId::Testes)});
        reproduction.step(dt,reproductiveActivity,adultAge,hormone(HormoneId::FSH),hormone(HormoneId::LH));
        std::array<float,proteinRoleCount> sources=annotatedSources;
        if(gameSources){
            sources[static_cast<size_t>(ProteinRole::Actin)]+=.04f*activity(OrganId::Muscles);
            sources[static_cast<size_t>(ProteinRole::Myosin)]+=.04f*activity(OrganId::Muscles);
            sources[static_cast<size_t>(ProteinRole::Mucin)]+=.03f*(activity(OrganId::SalivaryGlands)+((kind==Organism::Slug||kind==Organism::Loach)?activity(OrganId::Skin):0));
            if(complex){sources[static_cast<size_t>(ProteinRole::Albumin)]+=.03f*activity(OrganId::Liver);
            sources[static_cast<size_t>(ProteinRole::Fibrinogen)]+=.03f*activity(OrganId::Liver);
            sources[static_cast<size_t>(ProteinRole::AlphaGlobin)]+=.03f*std::max(activity(OrganId::Marrow),kind==Organism::Loach?activity(OrganId::Kidneys):0);
            sources[static_cast<size_t>(ProteinRole::BetaGlobin)]+=sources[static_cast<size_t>(ProteinRole::AlphaGlobin)];}
        }
        // Unannotated sources remain explicit game hypotheses, but require live
        // sequence-expressing cells. Annotated protein roles keep their own fluxes.
        if(gameSources){
            float expression=0;for(const auto& cell:cells)if(cell.hasCodingPotential())expression+=.5f+cell.traits.efficiency;
            expression/=std::max(size_t(1),cells.size());
            for(size_t i=0;i<sources.size();++i)sources[i]=annotatedSources[i]+(sources[i]-annotatedSources[i])*expression;
        }
        float meanEnergy=0;for(const auto& cell:cells)meanEnergy+=saturate(cell.energy/1.5f);if(!cells.empty())meanEnergy/=cells.size();
        const auto* vascular=find(OrganId::Vessels);float injury=vascular?saturate(vascular->damage):0;
        double previousLoss=assembly.bloodLost;
        assembly.step(dt,sources,std::max(activity(OrganId::Marrow),kind==Organism::Loach?activity(OrganId::Kidneys):0),activity(OrganId::Spleen),env.water,injury,meanEnergy*std::min(env.food,env.nutrients));
        auto& blood=fluid(FluidId::Blood);auto& interstitial=fluid(FluidId::Interstitial);auto& urine=fluid(FluidId::Urine);
        blood.volume=std::max(0.f,blood.volume-static_cast<float>(assembly.bloodLost-previousLoss));
        stress=saturate((1-blood.oxygen)*.5f+blood.waste*.4f+std::max(0.f,.8f-blood.glucose));
        for(size_t i=0;i<hormoneCount;++i){auto& h=hormones[i];if(!h.enabled){h.level=h.secretion=0;continue;}
            float source=0;
            switch(static_cast<HormoneId>(i)){
                case HormoneId::Growth:source=(.08f+.25f*(1-progress)+.2f*activity(OrganId::Pituitary))*(1-.5f*h.level);break;
                case HormoneId::Insulin:source=activity(OrganId::Pancreas)*std::max(0.f,blood.glucose-.7f)*.9f;break;
                case HormoneId::Glucagon:source=activity(OrganId::Pancreas)*std::max(0.f,.85f-blood.glucose);break;
                case HormoneId::Adrenaline:source=activity(OrganId::Adrenals)*(.03f+stress*.7f);break;
                case HormoneId::Cortisol:source=activity(OrganId::Adrenals)*stress*.25f;break;
                case HormoneId::Thyroid:source=activity(OrganId::Thyroid)*(.15f+.1f*(1-h.level));break;
                case HormoneId::ADH:source=activity(OrganId::Pituitary)*std::max(0.f,1.05f-blood.volume)*.8f;break;
                case HormoneId::Sex:source=activity(OrganId::Gonads)*progress*.1f;break;
                case HormoneId::FSH:case HormoneId::LH:source=activity(OrganId::Pituitary)*reproduction.maturity*.35f;break;
                case HormoneId::Estrogen:source=static_cast<float>(reproduction.granulosa)*hormone(HormoneId::FSH)*.2f;break;
                case HormoneId::Progesterone:source=reproduction.plan==ReproductivePlan::Ovarian?reproductiveActivity*reproduction.maturity*.05f:0;break;
                case HormoneId::Testosterone:source=static_cast<float>(reproduction.leydig)*hormone(HormoneId::LH)*.2f;break;
                case HormoneId::Morphogen:source=.2f*(1-progress);break;
                default:break;
            }
            h.secretion=source;h.level=saturate(h.level+dt*(source-h.clearance*h.level));
        }
        float embryonicDiffusion=1-saturate((progress-.45f)/.5f);
        bloodFlow=complex?std::max(embryonicDiffusion,activity(OrganId::Heart)*(.85f+.15f*activity(OrganId::Vessels))):1;
        const float gas=complex?std::max(embryonicDiffusion,std::max(activity(OrganId::Lungs),activity(OrganId::Gills))):1;
        const float population=std::min(1.f,static_cast<float>(cells.size())/100);
        const float temperature=saturate(1-std::abs(env.temperature-env.targetTemperature)/15);
        const float incomingOxygen=dt*.12f*env.oxygen*gas*bloodFlow*temperature*(embryonicDiffusion+(1-embryonicDiffusion)*(.8f+.2f*assembly.oxygenCapacity()));
        const float usedOxygen=dt*.055f*population;
        blood.oxygen=saturate(blood.oxygen+incomingOxygen-usedOxygen);
        blood.co2=saturate(blood.co2+usedOxygen-dt*.12f*gas*bloodFlow*blood.co2);
        oxygenTaken+=incomingOxygen;co2Released+=dt*.12f*gas*bloodFlow*blood.co2;
        const float absorption=dt*env.food*env.nutrients*(.06f+.06f*std::max(activity(OrganId::Stomach),activity(OrganId::Intestine)))*temperature*std::max(.2f,2-blood.glucose);
        const float use=dt*(.065f+.07f*hormone(HormoneId::Insulin))*population*(.9f+.2f*hormone(HormoneId::Thyroid));
        float store=std::min({std::max(0.f,1-glycogen),std::max(0.f,blood.glucose-.85f),dt*.08f*hormone(HormoneId::Insulin)*activity(OrganId::Liver)});
        float mobilize=std::min(glycogen,dt*.12f*hormone(HormoneId::Glucagon)*activity(OrganId::Liver));
        glycogen=saturate(glycogen+store-mobilize);blood.glucose=std::clamp(blood.glucose+absorption-use-store+mobilize,0.f,1.5f);absorbedFood+=absorption;
        blood.waste=saturate(blood.waste+use*.15f-dt*.12f*activity(OrganId::Liver)*blood.waste);
        float filtration=std::min(blood.waste,dt*.2f*activity(OrganId::Kidneys)*bloodFlow*blood.waste);
        blood.waste-=filtration;urine.waste+=filtration;filteredWaste+=filtration;
        float urineProduction=dt*.012f*activity(OrganId::Kidneys)*(1-.8f*hormone(HormoneId::ADH))*(1+.2f/(1+static_cast<float>(assembly.amount(ProteinRole::Albumin))*10));
        blood.volume=std::clamp(blood.volume+dt*.04f*env.water-urineProduction-dt*.014f*population,0.f,1.2f);urine.volume+=urineProduction;
        if(urine.volume>.2f && (activity(OrganId::Bladder)>.1f || kind==Organism::Slug)){excretedUrine+=urine.volume;urine.volume=urine.waste=0;}
        bloodFlow*=saturate(blood.volume);totalFlow+=dt*bloodFlow;
        interstitial.oxygen=saturate(interstitial.oxygen+dt*(bloodFlow*blood.oxygen-interstitial.oxygen)*2);
        interstitial.glucose=saturate(interstitial.glucose+dt*(bloodFlow*std::min(1.f,blood.glucose)-interstitial.glucose)*2);
        interstitial.waste=blood.waste;
        if(!complex){interstitial.oxygen=saturate(interstitial.oxygen+dt*.3f*(env.oxygen-interstitial.oxygen));interstitial.glucose=saturate(interstitial.glucose+dt*.3f*(std::min(env.food,env.nutrients)-interstitial.glucose));}
        fluid(FluidId::Lymph).waste=interstitial.waste*.5f;fluid(FluidId::CSF).oxygen=blood.oxygen;
        fluid(FluidId::Digestive).volume=saturate(.2f+.5f*activity(OrganId::Pancreas)+.3f*activity(OrganId::Stomach));
        fluid(FluidId::Hemolymph).oxygen=interstitial.oxygen;fluid(FluidId::Hemolymph).glucose=interstitial.glucose;
        fluid(FluidId::Plasma).volume=blood.volume*.55f;fluid(FluidId::Plasma).glucose=blood.glucose;
        fluid(FluidId::Plasma).waste=blood.waste;fluid(FluidId::Plasma).oxygen=blood.oxygen;
        fluid(FluidId::Saliva).volume=fluid(FluidId::Saliva).enabled?saturate((.3f*activity(OrganId::SalivaryGlands)+static_cast<float>(assembly.mucinGel)*.3f)*env.water):0;
        health=saturate(delivery()*(1-blood.waste*.3f));
        rebuildNerves(cells);
        std::unordered_map<uint64_t,size_t> map;for(size_t i=0;i<nodes.size();++i)map[nodes[i].id]=i;
        for(const auto& c:cells){auto found=map.find(c.id);if(found!=map.end()){auto& n=nodes[found->second];n.x=c.x;n.y=c.y;n.z=c.z;}}
        std::vector<float> input(nodes.size(),0);
        if(nervesEnabled)for(const auto& e:synapses)if(nodes[e.from].fired)input[e.to]+=e.weight;
        float motor=0;size_t motors=0;
        for(size_t i=0;i<nodes.size();++i){auto& n=nodes[i];n.fired=false;n.trace*=std::exp(-dt*3);n.refractory=std::max(0.f,n.refractory-dt);
            if(!nervesEnabled){n.potential=0;continue;}
            float sensor=n.sensory?.8f*env.light+.3f*stress:!n.motor?.65f:0;
            if(n.refractory==0)n.potential+=dt*(sensor-n.potential*.6f)+input[i]*.6f;
            if(n.potential>.6f){n.fired=true;n.potential=0;n.refractory=.12f;n.trace=1;++spikes;}
            if(n.motor){motor+=n.trace;++motors;}
        }
        const float drive=nervesEnabled && motors?motor/motors:0;
        neuralDrive+=(drive-neuralDrive)*std::min(1.f,dt*5);
    }
};
} // namespace evolution
