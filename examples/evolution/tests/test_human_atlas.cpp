#include "../human_atlas.hpp"
#include <iostream>
#include <set>
using namespace evolution;
int main(){
    const auto& atlas=humanAtlas();
    if(!atlas.available())throw std::runtime_error("Installer l'atlas BodyParts3D avant ce controle.");
    if(atlas.parts.size()<1000||atlas.metadata.at("triangles").get<size_t>()<100000)throw std::runtime_error("Atlas incomplet.");
    std::set<std::string> systems;size_t triangles=0;float muscleLow=1000,muscleHigh=-1000;bool cavernous=false,spongiosum=false;
    for(size_t i=0;i<atlas.parts.size();++i){const auto& part=atlas.parts[i];systems.insert(part.system);if(part.tissue==Tissue::Muscle){muscleLow=std::min(muscleLow,part.low.x);muscleHigh=std::max(muscleHigh,part.high.x);}
        auto mesh=atlas.read(i);triangles+=mesh.indices.size()/3;
        for(const auto& v:mesh.vertices)if(!std::isfinite(dot(v.p,v.p))||std::abs(dot(v.n,v.n)-1)>.001f)throw std::runtime_error("Geometrie de reference invalide.");
        cavernous|=std::find(part.concepts.begin(),part.concepts.end(),"FMA19618")!=part.concepts.end();spongiosum|=std::find(part.concepts.begin(),part.concepts.end(),"FMA19617")!=part.concepts.end();
    }
    if(muscleLow> -40||muscleHigh<40)throw std::runtime_error("Membres musculaires gauches/droits incomplets (suffixes miroir M).");
    for(const auto& required:{"skeletal","muscular","arterial","venous","nervous","integument","reproductive"})
        if(!systems.count(required))throw std::runtime_error(std::string("Systeme de reference absent : ")+required);
    if(!cavernous||!spongiosum||triangles!=atlas.metadata.at("triangles").get<size_t>())throw std::runtime_error("Couverture ou comptes de l'atlas incoherents.");
    std::cout<<"HUMAN_ATLAS_OK parts="<<atlas.parts.size()<<" triangles="<<triangles<<" licensed_reference erectile_structures all_systems\n";
}
