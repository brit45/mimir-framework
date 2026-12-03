#include "../tissue_geometry.hpp"
#include <iostream>
#include <stdexcept>

using namespace evolution;
static void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static void valid(const OrganicMesh& mesh){
    check(!mesh.empty() && mesh.size()%3==0,"triangle mesh required");
    for(const auto& v:mesh){
        check(std::isfinite(v.p.x+v.p.y+v.p.z+v.n.x+v.n.y+v.n.z),"finite tissue geometry");
        check(std::abs(dot(v.n,v.n)-1)<1.e-3f,"unit geometric normals");
    }
}
static float radialExtent(const OrganicMesh& mesh,float x,float tolerance){
    float radius=0;for(const auto& v:mesh)if(std::abs(v.p.x-x)<tolerance)radius=std::max(radius,std::hypot(v.p.y,v.p.z));return radius;
}
int main(){try{
    auto muscle=tissueSweep({-20,0,0},{20,0,0},4,3,SweepShape::Muscle);
    auto bone=tissueSweep({-20,0,0},{20,0,0},4,3,SweepShape::Bone);
    auto tendon=tissueSweep({-20,0,0},{20,0,0},1,.5f,SweepShape::Tendon);
    valid(muscle);valid(bone);valid(tendon);
    check(radialExtent(muscle,0,1)>3*radialExtent(muscle,-20,.1f),"muscle belly must taper into insertions");
    check(radialExtent(bone,-20,.1f)>radialExtent(bone,0,1)*1.2f,"bone shaft narrower than epiphysis");
    check(radialExtent(tendon,0,1)<radialExtent(muscle,0,1)*.5f,"tendon is a narrow fibrous attachment");
    auto mucosa=mucosalTube({-15,0,0},{15,0,0},5,6);valid(mucosa);
    float inner=100,outer=0;
    for(const auto& v:mucosa){float r=std::hypot(v.p.y,v.p.z);inner=std::min(inner,r);outer=std::max(outer,r);}
    check(inner>2 && outer>4.9f && inner<3.7f,"open lumen, finite wall and geometric mucosal folds");
    std::vector<TissueSample> cells={{{-12,0,0},{1,0,0}},{{0,0,0},{1,0,0}},{{12,0,0},{1,0,0}}};
    for(auto tissue:{Tissue::Muscle,Tissue::Bone,Tissue::Digestive,Tissue::Connective,Tissue::Hepatic,Tissue::Neural}){
        check(anatomicalTissue(tissue,{}).body.empty(),"absent live tissue must remain absent");
        valid(anatomicalTissue(tissue,cells).body);
    }
    auto links=tissueLinks(cells,29);check(links.size()==2,"continuous bone tree without redundant cages");
    cells.push_back({{150,0,0},{1,0,0}});
    check(tissueLinks(cells,29).size()==2,"do not bridge absent tissue");
    auto isolated=anatomicalTissue(Tissue::Muscle,cells);
    for(const auto& v:isolated.body)check(v.p.x<40 || v.p.x>120,"no muscle belly across unoccupied space");
    auto sparseBone=anatomicalTissue(Tissue::Bone,{{{0,0,0},{1,0,0}},{{36,0,0},{1,0,0}},{{72,0,0},{1,0,0}}});
    bool shaft=false;for(auto v:sparseBone.body)shaft|=v.p.x>15 && v.p.x<21;
    check(shaft,"sparse skeletal supports produce continuous shafts rather than isolated fragments");
    auto attachment=anatomicalTissue(Tissue::Muscle,{{{0,0,0},{1,0,0}}},{{{-24,0,0},{1,0,0}},{{24,0,0},{1,0,0}}});
    valid(attachment.tendons);
    check(anatomicalTissue(Tissue::Muscle,cells).tendons.empty(),"no tendon insertion without occupied bone");
    auto cranial=cells;cranial.pop_back();for(auto& c:cranial)c.cranial=true;
    valid(anatomicalTissue(Tissue::Bone,cranial).body);
    auto brainCells=cells;brainCells.pop_back();for(auto& c:brainCells)c.organ=OrganId::Brain;
    valid(anatomicalTissue(Tissue::Neural,brainCells).body);
    auto kidney=anatomicalTissue(Tissue::Renal,{{{0,0,0},{1,0,0}}});valid(kidney.body);
    auto vertical=tissueSweep({0,0,-20},{0,0,20},4,3,SweepShape::Muscle);valid(vertical);
    float zlo=100,zhi=-100,xlo=100,xhi=-100;
    for(auto v:vertical){zlo=std::min(zlo,v.p.z);zhi=std::max(zhi,v.p.z);xlo=std::min(xlo,v.p.x);xhi=std::max(xhi,v.p.x);}
    check(zhi-zlo>3*(xhi-xlo),"fascicles follow their anatomical axis");
    std::cout<<"TISSUE_GEOMETRY_OK muscle_bellies tendons bone_shafts cranial_plates mucosal_lumen fascia occupancy normals\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
