#pragma once
#include "tissue_geometry.hpp"
#include "anatomy_plan.hpp"

namespace evolution {
using AnatomicalMeshes=std::array<OrganicMesh,anatomicalLayerCount>;
inline OrganicMesh anatomicalPath(const AnatomicalElement& e,float offset=0,bool inner=false){
    Vec3 direction=unit(e.c-e.a),u=unit(cross(direction,std::abs(direction.z)<.9f?Vec3{0,0,1}:Vec3{0,1,0})),v=unit(cross(direction,u));
    bool hair=e.layer==AnatomicalLayer::Hair,open=e.layer==AnatomicalLayer::Orifice;
    float turn=e.layer==AnatomicalLayer::Cavernous?5.1f:6.2831853f;
    return tissuePatch(hair?6:20,hair?5:16,[&](float t,float angle){
        auto center=anatomyCurve(e.a,e.b,e.c,t)+u*offset;
        float radius=e.radius*(hair?std::max(.05f,1-t):open?1.f:.86f+.14f*std::sin(t*3.14159265f));
        if(inner)radius*=.72f;
        return center+(u*std::cos(angle)+v*std::sin(angle))*radius;
    },turn);
}
inline AnatomicalMeshes anatomyMeshes(const DetailedAnatomyPlan& plan){
    AnatomicalMeshes meshes;
    for(const auto& e:plan.elements){auto& mesh=meshes[static_cast<size_t>(e.layer)];
        if(e.layer==AnatomicalLayer::Hair){
            for(unsigned i=0;i<e.repetitions;++i){auto hair=e;float angle=i*2.399963f;
                Vec3 offset{std::cos(angle)*.65f,std::sin(angle)*.65f,.2f*std::sin(angle*2)};
                hair.a=hair.a+offset;hair.b=hair.b+offset;hair.c=hair.c+offset;
                appendMesh(mesh,anatomicalPath(hair));}
        }else if(e.layer==AnatomicalLayer::Cavernous || e.layer==AnatomicalLayer::Spongiosum){
            appendMesh(mesh,anatomicalPath(e));
            // Trabecular struts inside an open anatomical chamber.
            Vec3 axis=unit(e.c-e.a),u=unit(cross(axis,{0,0,1})),v=unit(cross(axis,u));
            for(int i=1;i<9;++i){float t=i/10.f;auto at=anatomyCurve(e.a,e.b,e.c,t);float a=i*2.399963f;auto d=(u*std::cos(a)+v*std::sin(a))*e.radius*.72f;
                appendMesh(mesh,tissueSweep(at-d,at+d,.09f,.09f,SweepShape::Tendon));}
            if(e.layer==AnatomicalLayer::Spongiosum){auto urethra=e;urethra.layer=AnatomicalLayer::Orifice;urethra.radius*=.32f;appendMesh(mesh,anatomicalPath(urethra));}
        }else if(e.layer==AnatomicalLayer::CutaneousGland){
            auto duct=e;appendMesh(mesh,anatomicalPath(duct));
            Vec3 last=e.a;for(int i=1;i<=40;++i){float t=i/40.f,a=t*25;Vec3 point=e.a+Vec3{std::cos(a)*.8f,std::sin(a)*.8f,t};
                appendMesh(mesh,tissueSweep(last,point,.16f,.16f,SweepShape::Vessel));last=point;}
        }else{
            appendMesh(mesh,anatomicalPath(e));
            if(e.layer==AnatomicalLayer::Orifice){auto inside=anatomicalPath(e,0,true);for(auto& vertex:inside)vertex.n=vertex.n*-1;appendMesh(mesh,inside);}
        }
    }
    return meshes;
}
inline OrganicMesh skinCutRim(const OrganicMesh& skin,float thickness){
    OrganicMesh mesh;
    for(size_t i=0;i+2<skin.size();i+=3){std::vector<SurfaceVertex> cuts;
        for(size_t edge=0;edge<3;++edge){auto a=skin[i+edge],b=skin[i+(edge+1)%3];
            if((a.p.z>0)==(b.p.z>0))continue;
            float t=-a.p.z/(b.p.z-a.p.z);cuts.push_back({a.p+(b.p-a.p)*t,unit(a.n+(b.n-a.n)*t)});}
        if(cuts.size()!=2)continue;
        auto a=cuts[0].p,b=cuts[1].p,c=b-cuts[1].n*thickness,d=a-cuts[0].n*thickness;
        for(auto p:{a,b,c,a,c,d})mesh.push_back({p,{0,0,1}});
    }
    return mesh;
}
}
