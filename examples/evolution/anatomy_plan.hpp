#pragma once
#include "organic_geometry.hpp"
#include "biology_types.hpp"
#include "include/json.hpp"
#include <string>
#include <limits>

namespace evolution {
enum class AnatomicalLayer { Arterial,Venous,Capillary,PeripheralNerve,Neuronal,Hair,Follicle,CutaneousGland,Orifice,Cavernous,Spongiosum,PeripheralMember,Count };
constexpr size_t anatomicalLayerCount=static_cast<size_t>(AnatomicalLayer::Count);
inline const char* anatomicalLayerName(AnatomicalLayer layer){
    static const char* names[]={"arteres","veines","capillaires","nerfs_peripheriques","arborisations_neuronales","poils_cheveux","follicules","glandes_cutanees","orifices","corps_caverneux","corps_spongieux","membres_peripheriques"};
    return names[static_cast<size_t>(layer)];
}
struct AnatomyParameters {
    std::array<float,8> values{.5f,.5f,.5f,.5f,.5f,.5f,.5f,.5f};
    static std::vector<std::string> names(){return {"muscle_volume","arterial_reach","vascular_branching","neural_arborization","skin_thickness","hair_density","mucosal_folding","gland_lobulation"};}
};
struct AnatomicalElement {
    AnatomicalLayer layer;OrganId organ;
    Vec3 a,b,c;float radius=1,activity=0;unsigned repetitions=1;
    std::string name;
};
struct DetailedAnatomyPlan {
    AnatomyParameters parameters;
    std::vector<AnatomicalElement> elements;
    std::vector<SurfaceOpening> openings;
    double time=0;float cost=0,uncoveredFraction=0,wiringCost=0,neuralUncoveredFraction=0,neuralWiringCost=0;
    nlohmann::json json(bool includeElements=false) const {
        nlohmann::json layers=nlohmann::json::object();for(size_t i=0;i<anatomicalLayerCount;++i)layers[anatomicalLayerName(static_cast<AnatomicalLayer>(i))]=0;
        for(const auto& e:elements)layers[anatomicalLayerName(e.layer)]=layers[anatomicalLayerName(e.layer)].get<size_t>()+e.repetitions;
        nlohmann::json result={{"time",time},{"parameters",parameters.values},{"parameter_names",AnatomyParameters::names()},{"layers",layers},{"element_count",elements.size()},{"openings",openings.size()},{"geometric_cost",cost},{"uncovered_fraction",uncoveredFraction},{"wiring_cost",wiringCost},{"neural_uncovered_fraction",neuralUncoveredFraction},{"neural_wiring_cost",neuralWiringCost},{"validation","geometric_constraints_only_not_anatomical_atlas_validation"}};
        if(includeElements){result["elements"]=nlohmann::json::array();for(const auto& e:elements)result["elements"].push_back({{"layer",anatomicalLayerName(e.layer)},{"organ",organName(e.organ)},{"name",e.name},{"a",{e.a.x,e.a.y,e.a.z}},{"b",{e.b.x,e.b.y,e.b.z}},{"c",{e.c.x,e.c.y,e.c.z}},{"radius",e.radius},{"activity",e.activity},{"repetitions",e.repetitions}});}
        return result;
    }
};
inline Vec3 anatomyCurve(Vec3 a,Vec3 b,Vec3 c,float t){float u=1-t;return a*(u*u)+b*(2*u*t)+c*(t*t);}
template<class World> DetailedAnatomyPlan generateAnatomyPlan(const World& world,const AnatomyParameters& parameters){
    DetailedAnatomyPlan plan;plan.parameters=parameters;plan.time=world.time;
    if(!animal(world.kind)||world.cells.size()<32)return plan;
    const auto& p=parameters.values;
    auto pos=[](const auto& c){return Vec3{c.x,-c.y,c.z};};
    auto norm=[](Vec3 v){return unit(v);};
    std::vector<Vec3> arterialEnds,neuralEnds;Vec3 center{};for(const auto& c:world.cells)center=center+pos(c);center=center*(1.f/world.cells.size());
    auto add=[&](AnatomicalLayer layer,OrganId organ,Vec3 a,Vec3 b,Vec3 c,float radius,float activity,const std::string& name,unsigned repetitions=1){
        if(radius<=0)return;
        plan.elements.push_back({layer,organ,a,b,c,radius,std::clamp(activity,0.f,1.f),repetitions,name});
        if(layer==AnatomicalLayer::Arterial){arterialEnds.push_back(c);plan.wiringCost+=std::sqrt(dot(c-a,c-a))*radius*radius;}
        if(layer==AnatomicalLayer::PeripheralNerve){neuralEnds.push_back(c);plan.neuralWiringCost+=std::sqrt(dot(c-a,c-a))*radius*radius;}
    };
    auto heart=world.physiology.find(OrganId::Heart);auto cord=world.physiology.find(OrganId::SpinalCord);if(!cord)cord=world.physiology.find(OrganId::Brain);
    Vec3 source=heart?pos(*heart):center,neural=cord?pos(*cord):center;
    for(const auto& organ:world.physiology.organs){
        std::vector<Vec3> occupied;for(const auto& cell:world.cells)if(cell.organ==organ.id)occupied.push_back(pos(cell));
        if(occupied.empty())continue;
        Vec3 destination{};for(auto q:occupied)destination=destination+q;destination=destination*(1.f/occupied.size());
        if(heart && organ.id!=OrganId::Heart){
            Vec3 trunk=upright(world.kind)?Vec3{source.x,destination.y,source.z}:Vec3{destination.x,source.y,source.z};
            float radius=.65f+.6f*std::sqrt(static_cast<float>(occupied.size())/world.cells.size());
            add(AnatomicalLayer::Arterial,organ.id,source,trunk,destination,radius,world.physiology.bloodFlow,organName(organ.id));
            Vec3 offset{0,0,1.5f};add(AnatomicalLayer::Venous,organ.id,destination+offset,trunk+offset,source+offset,radius*1.25f,world.physiology.bloodFlow,"Retour veineux");
            unsigned branches=std::min(occupied.size(),static_cast<size_t>(2+static_cast<unsigned>(p[2]*8)));
            for(unsigned k=0;k<branches;++k){auto q=occupied[k*occupied.size()/branches];auto endpoint=destination+(q-destination)*(.25f+.75f*p[1]);
                add(AnatomicalLayer::Arterial,organ.id,destination,(destination+endpoint)*.5f+Vec3{0,2,1},endpoint,.28f,organ.activity,"Arteriole");
                for(unsigned j=0;j<3;++j){float a=(k*3+j)*2.399963f;Vec3 d{std::cos(a)*2,std::sin(a)*2,1};
                    add(AnatomicalLayer::Capillary,organ.id,endpoint,endpoint+d*1.7f,endpoint+d,.08f,organ.activity,"Boucle capillaire");}
            }
        }
        if(cord && organ.id!=cord->id){
            Vec3 mid=upright(world.kind)?Vec3{neural.x,destination.y,neural.z}:Vec3{destination.x,neural.y,neural.z};
            add(AnatomicalLayer::PeripheralNerve,organ.id,neural,mid,destination,.45f,world.physiology.neuralDrive,"Faisceau nerveux");
            unsigned branches=2+static_cast<unsigned>(p[3]*5);
            for(unsigned k=0;k<branches;++k){auto q=occupied[k*occupied.size()/branches];
                add(AnatomicalLayer::PeripheralNerve,organ.id,destination,(destination+q)*.5f+Vec3{0,1,1},q,.13f,organ.activity,"Terminaison nerveuse");}
        }
    }
    size_t neurons=0;
    for(const auto& node:world.physiology.nodes){if(neurons++>=96)break;auto origin=pos(node);
        for(int k=0;k<3+static_cast<int>(p[3]*5);++k){float angle=k*2.399963f;Vec3 d{std::cos(angle)*4,std::sin(angle)*4,2*std::sin(angle*.7f)};
            add(AnatomicalLayer::Neuronal,OrganId::Brain,origin,origin+d*.5f+Vec3{0,0,1},origin+d,.10f,node.trace,"Arborisation dendritique");}
    }
    std::vector<BodyEnvelopePart> envelope;for(const auto& part:world.anatomy)envelope.push_back({{part.x,-part.y,part.z},{part.rx,part.ry,part.rz},0});
    auto outer=[&](Vec3 position,Vec3 direction){direction=norm(direction);if(envelope.empty())return position;
        // March to the actual procedural epidermal boundary, not to a decal plane.
        Vec3 q=position;for(int i=0;i<100;++i){float d=envelopeDistance(q,envelope);if(std::abs(d)<.15f)break;q=q+direction*std::clamp(-d,.2f,4.f);if(d>0)break;}return q;};
    size_t skinIndex=0;
    for(const auto& cell:world.cells)if(cell.tissue==Tissue::Skin){
        Vec3 at=pos(cell),direction=norm(at-center);
        // Nearest ellipsoidal patch supplies a surface normal for limbs as well as torso.
        float best=1.e9f;for(const auto& part:envelope){auto d=at-part.center;Vec3 q{d.x/part.radius.x,d.y/part.radius.y,d.z/part.radius.z};float distance=std::abs(std::sqrt(dot(q,q))-1);
            if(distance<best){best=distance;direction=norm({d.x/(part.radius.x*part.radius.x),d.y/(part.radius.y*part.radius.y),d.z/(part.radius.z*part.radius.z)});}}
        at=outer(at,direction);Vec3 follicle=at-direction*(1.2f+1.5f*p[4]);
        bool mammal=world.kind==Organism::Human||world.kind==Organism::Cat||world.kind==Organism::Mouse;
        if(mammal){unsigned hairs=2+static_cast<unsigned>(p[5]*16);
            if(world.kind==Organism::Human){bool scalp=at.y>105;hairs=scalp?12+static_cast<unsigned>(p[5]*20):1+static_cast<unsigned>(p[5]*3);}
            float length=world.kind==Organism::Human?(at.y>105?9.f:1.4f):3.5f;
            add(AnatomicalLayer::Hair,OrganId::Skin,at,at+direction*length,at+direction*length+Vec3{.3f,-.5f,.2f},.045f,cell.energy,"Tige pilaire",hairs);
            add(AnatomicalLayer::Follicle,OrganId::Skin,follicle,at-direction*.5f,at,.23f,cell.energy,"Follicule pileux");
        }
        if(world.kind==Organism::Human && skinIndex%3==0){
            add(AnatomicalLayer::CutaneousGland,OrganId::Skin,follicle-direction,follicle+Vec3{.5f,0,0},at,.32f,cell.exocytosis,"Glande sudoripare / canal");
        }
        ++skinIndex;
    }
    auto aperture=[&](OrganId organ,const std::string& name,Vec3 desired,Vec3 direction,float radius){
        auto at=outer(desired,direction);direction=norm(direction);
        plan.openings.push_back({at,direction,radius,5});
        add(AnatomicalLayer::Orifice,organ,at-direction*4,at-direction*2,at,radius,1,name);
    };
    if(world.kind==Organism::Human){
        for(const auto& part:world.anatomy){using Role=decltype(part.role);if(part.role==Role::Head){
            Vec3 head{part.x,-part.y,part.z};aperture(OrganId::Stomach,"Bouche",head+Vec3{0,-10,part.rz*.7f},{0,0,1},3.8f);
            for(float side:{-1.f,1.f})aperture(OrganId::Lungs,"Narine",head+Vec3{side*2,-3,part.rz*.8f},{0,0,1},1.f);
        }
        if(part.role==Role::Ear){float side=part.x<0?-1.f:1.f;aperture(OrganId::Ears,"Conduit auditif externe",{part.x,-part.y,part.z},{side,0,0},1.1f);}
        if(part.role==Role::Limb && part.ry<18){
            Vec3 base{part.x,-part.y,part.z};bool foot=part.y>100;
            for(int k=0;k<5;++k){Vec3 a=base+Vec3{(k-2)*2.f,foot?0.f:-part.ry*.5f,foot?part.rz*.5f:0.f};
                Vec3 delta=foot?Vec3{0,0,9.f-k*.6f}:Vec3{(k-2)*.6f,-11.f+std::abs(k-2)*1.5f,0};
                add(AnatomicalLayer::PeripheralMember,OrganId::Skin,a,a+delta*.5f,a+delta,foot?1.6f:1.2f,1,foot?"Orteil":"Doigt");}
        }}
    }
    if(auto genital=world.physiology.find(OrganId::ExternalGenitalia);genital&&genital->formation>0){
        Vec3 base=pos(*genital);if(world.kind==Organism::Human)base={0,-34,15};
        Vec3 axis=upright(world.kind)?Vec3{0,-1,.2f}:Vec3{1,0,0};
        for(float side:{-1.f,1.f}){auto start=base+Vec3{side*1.5f,0,0};auto end=start+axis*8;
            add(AnatomicalLayer::Cavernous,OrganId::ExternalGenitalia,start,start+axis*4,end,1.f,genital->activity*world.physiology.bloodFlow,"Corps caverneux");
            if(heart)add(AnatomicalLayer::Arterial,OrganId::ExternalGenitalia,source,(source+start)*.5f,start,.18f,world.physiology.bloodFlow,"Artere caverneuse");
        }
        if(world.physiology.reproduction.plan==ReproductivePlan::Testicular){auto a=base+Vec3{0,0,1.6f};
            add(AnatomicalLayer::Spongiosum,OrganId::ExternalGenitalia,a,a+axis*4,a+axis*9,.85f,genital->activity,"Corps spongieux / urethre");}
        aperture(OrganId::Bladder,"Meat urinaire",base+axis*8,axis,.45f);
        if(world.physiology.reproduction.plan==ReproductivePlan::Ovarian)aperture(OrganId::Vagina,"Orifice vaginal",base+Vec3{0,-3,-1},{0,0,1},1.6f);
    }
    if(auto intestine=world.physiology.find(OrganId::Intestine);intestine&&intestine->formation>0&&world.kind==Organism::Human)
        aperture(OrganId::Intestine,"Orifice anal",{0,-34,-16},{0,0,-1},1.2f);
    // Objective measured on the generated centerlines: terminal coverage and material use.
    if(heart&&!arterialEnds.empty()){
        float uncovered=0;for(const auto& c:world.cells){auto q=pos(c);float distance=1.e9f;for(auto end:arterialEnds)distance=std::min(distance,std::sqrt(dot(q-end,q-end)));
            uncovered+=std::clamp((distance-12)/24,0.f,1.f);}
        plan.uncoveredFraction=uncovered/world.cells.size();
    }
    if(!world.physiology.nodes.empty()&&!neuralEnds.empty()){
        for(const auto& node:world.physiology.nodes){auto q=pos(node);float distance=1.e9f;for(auto end:neuralEnds)distance=std::min(distance,std::sqrt(dot(q-end,q-end)));
            plan.neuralUncoveredFraction+=std::clamp((distance-8)/20,0.f,1.f);}
        plan.neuralUncoveredFraction/=world.physiology.nodes.size();
    }
    plan.neuralWiringCost/=std::max(size_t(1),world.cells.size())*80.f;
    plan.wiringCost/=std::max(size_t(1),world.cells.size())*80.f;
    float volumePenalty=std::pow(p[0]-(.25f+.5f*world.morphology.width),2),genomePenalty=std::pow(p[6]-world.foundingGenome.features[5],2);
    plan.cost=plan.uncoveredFraction+.08f*plan.wiringCost+.08f*volumePenalty+.02f*genomePenalty;
    return plan;
}
}
