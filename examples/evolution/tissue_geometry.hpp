#pragma once
#include "organic_geometry.hpp"
#include "biology_types.hpp"
#include <limits>
#include <numeric>

namespace evolution {
// Render samples carry expressed material quantities and occupied anatomy only.
// They do not infer named muscles or tendon insertions from a short DNA sequence.
struct TissueSample {
    Vec3 p,axis;
    OrganId organ=OrganId::None;
    int region=0;
    bool cranial=false;
    float collagen=1,elastin=1;
};
struct TissueGeometry {OrganicMesh body,tendons;};
inline void appendMesh(OrganicMesh& destination,const OrganicMesh& source) {
    destination.insert(destination.end(),source.begin(),source.end());
}
inline float length(Vec3 p){return std::sqrt(dot(p,p));}
struct TissueFrame {Vec3 center,axis,u,v;float halfLength=10,width=4,depth=3;};
inline TissueFrame tissueFrame(const std::vector<TissueSample>& samples) {
    TissueFrame f;if(samples.empty())return f;
    for(const auto& s:samples)f.center=f.center+s.p;
    f.center=f.center*(1.f/samples.size());
    // Principal anatomical axis, with polarity as a deterministic single-cell fallback.
    float covariance[3][3]{};
    for(const auto& s:samples){auto d=s.p-f.center;float a[]={d.x,d.y,d.z};
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)covariance[i][j]+=a[i]*a[j];}
    int major=0;for(int i=1;i<3;++i)if(covariance[i][i]>covariance[major][major])major=i;
    Vec3 axis=major==0?Vec3{1,.017f,.011f}:major==1?Vec3{.011f,1,.017f}:Vec3{.017f,.011f,1};
    if(covariance[major][major]<1.e-5f)axis=samples.front().axis;
    else for(int i=0;i<16;++i)axis=unit({covariance[0][0]*axis.x+covariance[0][1]*axis.y+covariance[0][2]*axis.z,
        covariance[1][0]*axis.x+covariance[1][1]*axis.y+covariance[1][2]*axis.z,
        covariance[2][0]*axis.x+covariance[2][1]*axis.y+covariance[2][2]*axis.z});
    f.axis=unit(axis);f.u=unit(cross(f.axis,std::abs(f.axis.z)<.9f?Vec3{0,0,1}:Vec3{0,1,0}));f.v=unit(cross(f.axis,f.u));
    float lo=0,hi=0,w=0,d=0;
    for(const auto& s:samples){auto p=s.p-f.center;float t=dot(p,f.axis);lo=std::min(lo,t);hi=std::max(hi,t);w=std::max(w,std::abs(dot(p,f.u)));d=std::max(d,std::abs(dot(p,f.v)));}
    f.center=f.center+f.axis*((hi+lo)*.5f);f.halfLength=std::max(10.f,(hi-lo)*.5f+5.f);
    f.width=std::max(3.f,w+3.f);f.depth=std::max(2.5f,d+2.5f);return f;
}
// Shared parametric tessellation, with geometric normals, independent of OpenGL.
template<class Surface> inline OrganicMesh tissuePatch(int rows,int columns,Surface point,float turn=6.2831853f) {
    OrganicMesh mesh;mesh.reserve(static_cast<size_t>(rows)*columns*6);
    auto vertex=[&](float t,float angle){
        float a=std::max(0.f,t-.0005f),b=std::min(1.f,t+.0005f);
        Vec3 tangent=point(b,angle)-point(a,angle),radial=point(t,angle+.0005f)-point(t,angle-.0005f);
        return SurfaceVertex{point(t,angle),unit(cross(radial,tangent))};
    };
    for(int i=0;i<rows;++i)for(int j=0;j<columns;++j){
        float a=static_cast<float>(i)/rows,b=static_cast<float>(i+1)/rows,c=turn*j/columns,d=turn*(j+1)/columns;
        auto v0=vertex(a,c),v1=vertex(a,d),v2=vertex(b,d),v3=vertex(b,c);
        for(auto v:{v0,v1,v2,v0,v2,v3})mesh.push_back(v);
    }
    return mesh;
}
enum class SweepShape { Muscle, Tendon, Bone, Vessel, Organ, Brain, Kidney };
inline OrganicMesh tissueSweep(Vec3 a,Vec3 b,float width,float depth,SweepShape shape,float material=1,float phase=0,Vec3 bellyOffset={}) {
    Vec3 axis=unit(b-a),u=unit(cross(axis,std::abs(axis.z)<.9f?Vec3{0,0,1}:Vec3{0,1,0})),v=unit(cross(axis,u));
    float span=length(b-a);if(span<.001f)return {};
    auto point=[=](float t,float angle){
        float belly=std::pow(std::max(0.f,std::sin(3.14159265f*t)),.7f),profile=1,flute=1;
        if(shape==SweepShape::Muscle){profile=.10f+.90f*belly;flute=1+.085f*std::cos(12*angle+phase)+.025f*std::sin(47*t+phase);}
        if(shape==SweepShape::Tendon){profile=.65f+.35f*belly;flute=1+.055f*std::cos(10*angle+std::sin(t*11+phase)*.2f);}
        if(shape==SweepShape::Bone){profile=.52f+.43f*(std::exp(-t*t*65)+std::exp(-(1-t)*(1-t)*65));flute=1+.035f*std::cos(3*angle+phase);}
        if(shape==SweepShape::Organ || shape==SweepShape::Brain || shape==SweepShape::Kidney){
            profile=.06f+.94f*belly;flute=1+.065f*std::sin(3*angle+t*9+phase);
            if(shape==SweepShape::Brain)flute*=1+.095f*std::sin(11*angle+2*std::sin(t*13))+ .045f*std::sin(t*61+angle*3);
            if(shape==SweepShape::Kidney)flute*=1-.38f*std::exp(-std::pow((t-.5f)*5,2))*std::pow(std::max(0.f,std::cos(angle)),4);
        }
        Vec3 center=a+(b-a)*t+(u*(span*(shape==SweepShape::Bone?.008f:shape==SweepShape::Tendon?.005f:.025f))+bellyOffset)*std::sin(t*3.14159265f);
        return center+(u*(width*std::cos(angle))+v*(depth*std::sin(angle)))*(profile*flute*(.95f+.05f*std::clamp(material,0.f,2.f)));
    };
    auto mesh=tissuePatch(shape==SweepShape::Muscle?28:shape==SweepShape::Tendon?12:20,shape==SweepShape::Muscle?48:24,point);
    // Flat terminal caps, rather than spherical endpoint decorations.
    for(int end=0;end<2;++end){float t=static_cast<float>(end);Vec3 center{};
        for(int k=0;k<24;++k)center=center+point(t,k*6.2831853f/24);
        center=center*(1.f/24);
        Vec3 normal=axis*(end?1.f:-1.f);
        for(int k=0;k<24;++k){auto p=point(t,k*6.2831853f/24),q=point(t,(k+1)*6.2831853f/24);
            mesh.push_back({center,normal});mesh.push_back({end?p:q,normal});mesh.push_back({end?q:p,normal});}}
    return mesh;
}
// Minimum spanning forest: continuous shafts/ducts without the old all-pairs cage.
inline std::vector<std::pair<size_t,size_t>> tissueLinks(const std::vector<TissueSample>& samples,float reach) {
    struct Edge {size_t a,b;float d;};std::vector<Edge> candidates;
    for(size_t i=0;i<samples.size();++i)for(size_t j=i+1;j<samples.size();++j){float d=length(samples[i].p-samples[j].p);
        if(d>.01f && d<reach)candidates.push_back({i,j,d});}
    std::sort(candidates.begin(),candidates.end(),[](const Edge& a,const Edge& b){return a.d<b.d;});
    std::vector<size_t> roots(samples.size());std::iota(roots.begin(),roots.end(),0);
    auto root=[&](size_t i){while(roots[i]!=i){roots[i]=roots[roots[i]];i=roots[i];}return i;};
    std::vector<std::pair<size_t,size_t>> result;
    for(const auto& e:candidates){auto a=root(e.a),b=root(e.b);if(a!=b){roots[a]=b;result.push_back({e.a,e.b});}}
    return result;
}
inline OrganicMesh mucosalTube(Vec3 a,Vec3 b,float radius,float folds) {
    Vec3 axis=unit(b-a),u=unit(cross(axis,Vec3{0,0,1}));
    if(std::abs(axis.z)>.98f)u={1,0,0};
    Vec3 v=unit(cross(axis,u));if(v.z<0){u=u*-1;v=v*-1;}
    // An open longitudinal window exposes the lumen and the actual inner folds.
    auto wall=[=](bool inside,float t,float angle){
        float phi=angle+.55f;Vec3 radial=u*std::cos(phi)+v*std::sin(phi);
        float r=radius*(inside?.76f:1.f);
        if(inside)r-=radius*.15f*std::pow(.5f+.5f*std::cos(t*folds*6.2831853f+.35f*std::sin(phi*3)),5.f);
        return a+(b-a)*t+radial*r;
    };
    // The excluded arc faces +v (usually the front of the anatomical view).
    auto point=[=](bool inside,float t,float angle){return wall(inside,t,angle+1.5707963f);};
    const float turn=6.2831853f-1.10f;
    auto mesh=tissuePatch(64,40,[&](float t,float p){return point(false,t,p);},turn);
    auto inner=tissuePatch(64,40,[&](float t,float p){return point(true,t,p);},turn);
    for(auto& vtx:inner)vtx.n=vtx.n*-1;
    appendMesh(mesh,inner);
    // Cut edges have real thickness; the lumen remains open at both ends.
    for(float p:{0.f,turn})appendMesh(mesh,tissuePatch(64,1,[&](float t,float q){return point(true,t,p)*(1-q)+point(false,t,p)*q;},1));
    for(float t:{0.f,1.f})appendMesh(mesh,tissuePatch(1,40,[&](float q,float p){return point(true,t,p)*(1-q)+point(false,t,p)*q;},turn));
    return mesh;
}
inline OrganicMesh connectiveSheet(const TissueFrame& f,float collagen) {
    // Wavy fascial/aponeurotic sheet with crossed collagen cords, not beads.
    OrganicMesh mesh;
    auto point=[&](float t,float q){float x=(t-.5f)*2*f.halfLength,y=(q-.5f)*2*f.width;
        return f.center+f.axis*x+f.u*y+f.v*(.4f*std::sin(t*17+q*7));};
    appendMesh(mesh,tissuePatch(24,12,point,1));
    for(int k=0;k<=10;++k){float q=k/10.f;
        appendMesh(mesh,tissueSweep(point(0,q),point(1,q),.14f+.06f*collagen,.12f,SweepShape::Tendon,collagen,k));}
    return mesh;
}
inline OrganicMesh cranialPlate(const std::vector<TissueSample>& samples) {
    auto f=tissueFrame(samples);float width=std::max(9.f,f.width),depth=std::max(7.f,f.depth);
    // A vaulted cranial plate, open ventrally, with a finite cortical thickness.
    auto point=[&](bool inside,float t,float angle){
        float phi=angle-.12f,profile=.75f+.25f*std::sin(t*3.14159265f);
        float w=width-(inside?1.2f:0.f),d=depth-(inside?1.2f:0.f);
        return f.center+f.axis*((t-.5f)*2*f.halfLength)+
            (f.u*(w*std::cos(phi))+f.v*(d*std::sin(phi)))*profile;
    };
    const float turn=3.38f;
    auto mesh=tissuePatch(32,32,[&](float t,float a){return point(false,t,a);},turn);
    auto inside=tissuePatch(32,32,[&](float t,float a){return point(true,t,a);},turn);
    for(auto& vertex:inside)vertex.n=vertex.n*-1;
    appendMesh(mesh,inside);
    for(float a:{0.f,turn})appendMesh(mesh,tissuePatch(32,1,[&](float t,float q){return point(false,t,a)*(1-q)+point(true,t,a)*q;},1));
    for(float t:{0.f,1.f})appendMesh(mesh,tissuePatch(1,32,[&](float q,float a){return point(false,t,a)*(1-q)+point(true,t,a)*q;},turn));
    return mesh;
}
inline TissueGeometry anatomicalTissue(Tissue tissue,const std::vector<TissueSample>& samples,const std::vector<TissueSample>& bone={},const std::array<float,8>& parameters={.5f,.5f,.5f,.5f,.5f,.5f,.5f,.5f}) {
    TissueGeometry result;if(samples.empty())return result;
    if(tissue==Tissue::Neural){
        std::vector<TissueSample> brain,nerves;
        for(const auto& s:samples)(s.organ==OrganId::Brain?brain:nerves).push_back(s);
        if(!brain.empty()){
            auto f=tissueFrame(brain);float half=std::max(14.f,f.halfLength),width=std::max(7.f,f.width*.65f),depth=std::max(6.f,f.depth*.8f);
            for(float side:{-1.f,1.f}){auto center=f.center+f.u*(width*.55f*side);
                appendMesh(result.body,tissueSweep(center-f.axis*half,center+f.axis*half,width*.7f,depth,SweepShape::Brain,1,side));}
            appendMesh(result.body,anatomicalTissue(tissue,nerves,{},parameters).body);return result;
        }
    }
    if(tissue==Tissue::Bone || tissue==Tissue::Vascular || tissue==Tissue::Neural){
        if(tissue==Tissue::Bone){
            std::vector<TissueSample> cranial,shafts;
            for(const auto& sample:samples)(sample.cranial?cranial:shafts).push_back(sample);
            if(!cranial.empty()){
                result.body=cranialPlate(cranial);
                appendMesh(result.body,anatomicalTissue(tissue,shafts,{},parameters).body);
                // The sparse game lattice represents whole skeletal segments.
                // Attach its cranial plate to the nearest occupied shaft support.
                const TissueSample *a=nullptr,*b=nullptr;float distance=78.f;
                for(const auto& head:cranial)for(const auto& shaft:shafts){float d=length(head.p-shaft.p);
                    if(d<distance && d>1){distance=d;a=&head;b=&shaft;}}
                if(a)appendMesh(result.body,tissueSweep(a->p,b->p,3.2f,2.7f,SweepShape::Bone));
                return result;
            }
        }
        // Skeletal supports are sparse (12-unit lattice, further subsampled
        // by development); their shafts must span gaps larger than a single cell.
        auto links=tissueLinks(samples,tissue==Tissue::Bone?78.f:tissue==Tissue::Neural?32.f:29.f);
        std::vector<bool> linked(samples.size(),false);
        for(auto [i,j]:links){linked[i]=linked[j]=true;auto a=samples[i].p,b=samples[j].p;
            auto shape=tissue==Tissue::Bone?SweepShape::Bone:SweepShape::Vessel;
            float r=tissue==Tissue::Bone?3.6f:tissue==Tissue::Vascular?1.25f:1.5f;
            auto axis=unit(b-a);float overlap=tissue==Tissue::Bone?.8f:0.f;
            appendMesh(result.body,tissueSweep(a-axis*overlap,b+axis*overlap,r,r*.82f,shape,samples[i].collagen));}
        for(size_t i=0;i<samples.size();++i)if(!linked[i]){
            auto axis=unit(samples[i].axis);float h=tissue==Tissue::Bone?7.f:5.f;
            appendMesh(result.body,tissueSweep(samples[i].p-axis*h,samples[i].p+axis*h,tissue==Tissue::Bone?2.8f:1.3f,tissue==Tissue::Bone?2.f:1.f,tissue==Tissue::Bone?SweepShape::Bone:SweepShape::Vessel));}
        return result;
    }
    // Keep distinct organs and body compartments separate even when they share tissue.
    std::vector<std::vector<TissueSample>> groups;
    for(const auto& s:samples){auto it=std::find_if(groups.begin(),groups.end(),[&](const auto& g){return g.front().organ==s.organ && g.front().region==s.region;});
        if(it==groups.end())groups.push_back({s});else it->push_back(s);}
    // Do not bridge a missing compartment with an invented belly or mucosal sheet.
    std::vector<std::vector<TissueSample>> components;
    for(const auto& group:groups){
        size_t componentStart=components.size();
        auto links=tissueLinks(group,32.f);std::vector<size_t> roots(group.size());std::iota(roots.begin(),roots.end(),0);
        auto root=[&](size_t i){while(roots[i]!=i)i=roots[i];return i;};
        for(auto [a,b]:links)roots[root(a)]=root(b);
        std::vector<size_t> ids;
        for(size_t i=0;i<group.size();++i){auto id=root(i);auto it=std::find(ids.begin(),ids.end(),id);
            if(it==ids.end()){ids.push_back(id);components.push_back({group[i]});}
            else components[componentStart+static_cast<size_t>(it-ids.begin())].push_back(group[i]);}
    }
    for(const auto& group:components){auto f=tissueFrame(group);float collagen=0;for(const auto& s:group)collagen+=s.collagen;collagen/=group.size();
        if(tissue==Tissue::Muscle){
            // Several fusiform fascicles share tapered ends and have visible longitudinal relief.
            int bundles=group.size()==1?3:7;float width=std::clamp(f.width*.9f+3.f,6.5f,14.f),depth=std::clamp(f.depth*.9f+2.5f,5.f,12.f);
            width*=.75f+.5f*parameters[0];depth*=.75f+.5f*parameters[0];
            float half=std::max(f.halfLength,width*2.3f);
            Vec3 start=f.center-f.axis*half,end=f.center+f.axis*half;
            for(int k=0;k<bundles;++k){float angle=k*2.399963f;float ring=k?1.f:0.f;
                Vec3 offset=(f.u*(std::cos(angle)*width*.68f)+f.v*(std::sin(angle)*depth*.68f))*ring;
                appendMesh(result.body,tissueSweep(start+offset*.14f,end+offset*.14f,width*.38f,depth*.38f,SweepShape::Muscle,collagen,k,offset*.9f));
            }
            for(auto endpoint:{start,end}){
                const TissueSample* insertion=nullptr;float distance=32.f;
                for(const auto& b:bone){float d=length(b.p-endpoint);if(d<distance && d>2){distance=d;insertion=&b;}}
                if(insertion)appendMesh(result.tendons,tissueSweep(endpoint,insertion->p,1.5f, .7f,SweepShape::Tendon,collagen));
            }
        }else if(tissue==Tissue::Digestive || tissue==Tissue::Gill){
            auto links=tissueLinks(group,32.f);
            float radius=group.front().organ==OrganId::Stomach?6.5f:3.5f;
            if(links.empty())appendMesh(result.body,mucosalTube(f.center-f.axis*f.halfLength,f.center+f.axis*f.halfLength,radius,4+parameters[6]*8));
            else for(auto [i,j]:links)appendMesh(result.body,mucosalTube(group[i].p,group[j].p,radius,2+parameters[6]*4));
        }else if(tissue==Tissue::Connective || tissue==Tissue::Mesoglea){
            appendMesh(result.body,connectiveSheet(f,collagen));
        }else{
            // Flattened asymmetric lobes for parenchyma/glands, with no spherical kernels.
            int lobes=tissue==Tissue::Hepatic?2+static_cast<int>(parameters[7]*2):tissue==Tissue::Pulmonary?2:1;
            for(int k=0;k<lobes;++k){Vec3 center=f.center+f.u*((k-(lobes-1)*.5f)*f.width*.7f);
                float half=std::max(f.halfLength,12.f),width=std::clamp(f.width,6.f,half*.72f),depth=std::clamp(f.depth,4.f,half*.48f);
                if(tissue==Tissue::Hepatic){width=std::max(width,8.f);depth=3.f;}
                if(tissue==Tissue::Pancreatic){half*=1.25f;width=4.f;depth=2.5f;}
                if(tissue==Tissue::Cardiac){width=8.f;depth=6.5f;}
                appendMesh(result.body,tissueSweep(center-f.axis*half,center+f.axis*half,width,depth,tissue==Tissue::Renal?SweepShape::Kidney:SweepShape::Organ,collagen,k));}
        }
    }
    return result;
}
} // namespace evolution
