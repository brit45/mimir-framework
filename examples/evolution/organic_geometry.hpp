#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace evolution {
struct Vec3 {float x=0,y=0,z=0;};
inline Vec3 operator+(Vec3 a,Vec3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline Vec3 operator-(Vec3 a,Vec3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline Vec3 operator*(Vec3 a,float s){return {a.x*s,a.y*s,a.z*s};}
inline float dot(Vec3 a,Vec3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline Vec3 cross(Vec3 a,Vec3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline Vec3 unit(Vec3 a){float d=std::sqrt(dot(a,a));return d>1e-6f?a*(1/d):Vec3{0,0,1};}
struct SurfaceVertex {Vec3 p,n;};
using OrganicMesh=std::vector<SurfaceVertex>;
template<class Field> inline OrganicMesh extractOrganicSurface(Vec3 low,Vec3 high,float step,Field field) {
    OrganicMesh mesh;
    int nx=static_cast<int>((high.x-low.x)/step)+2,ny=static_cast<int>((high.y-low.y)/step)+2,nz=static_cast<int>((high.z-low.z)/step)+2;
    struct Sample {Vec3 p,n;float value=0;};
    std::vector<Sample> grid(static_cast<size_t>(nx)*ny*nz);
    auto index=[=](int x,int y,int z){return (static_cast<size_t>(z)*ny+y)*nx+x;};
    for(int z=0;z<nz;++z)for(int y=0;y<ny;++y)for(int x=0;x<nx;++x) {
        auto& v=grid[index(x,y,z)];v.p=low+Vec3{x*step,y*step,z*step};
        auto value=field(v.p);v.value=value.first;v.n=value.second;
    }
    constexpr int offsets[8][3]={{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
    constexpr int tetra[6][4]={{0,5,1,6},{0,1,2,6},{0,2,3,6},{0,3,7,6},{0,7,4,6},{0,4,5,6}};
    constexpr int edges[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    for(int z=0;z<nz-1;++z)for(int y=0;y<ny-1;++y)for(int x=0;x<nx-1;++x) {
        const Sample* cube[8];for(int k=0;k<8;++k)cube[k]=&grid[index(x+offsets[k][0],y+offsets[k][1],z+offsets[k][2])];
        for(const auto& t:tetra){std::array<SurfaceVertex,4> cut;size_t count=0;
            for(const auto& edge:edges){const auto& a=*cube[t[edge[0]]];const auto& b=*cube[t[edge[1]]];
                if((a.value>0)==(b.value>0))continue;
                float f=a.value/(a.value-b.value);cut[count++]={a.p+(b.p-a.p)*f,unit(a.n+(b.n-a.n)*f)};}
            if(count<3)continue;
            Vec3 center{},normal{};for(size_t k=0;k<count;++k){center=center+cut[k].p;normal=normal+cut[k].n;}center=center*(1.f/count);normal=unit(normal);
            Vec3 u=unit(cut[0].p-center),v=unit(cross(normal,u));
            std::sort(cut.begin(),cut.begin()+static_cast<std::ptrdiff_t>(count),[&](const SurfaceVertex& a,const SurfaceVertex& b){
                Vec3 aa=a.p-center,bb=b.p-center;return std::atan2(dot(aa,v),dot(aa,u))<std::atan2(dot(bb,v),dot(bb,u));});
            for(size_t k=1;k+1<count;++k){mesh.push_back(cut[0]);mesh.push_back(cut[k]);mesh.push_back(cut[k+1]);}
        }
    }
    return mesh;
}
inline OrganicMesh organicSurface(const std::vector<Vec3>& centers,float radius=20,float step=6,float level=.27f) {
    if(centers.empty())return {};
    Vec3 low=centers.front(),high=low;
    for(auto p:centers){low={std::min(low.x,p.x),std::min(low.y,p.y),std::min(low.z,p.z)};high={std::max(high.x,p.x),std::max(high.y,p.y),std::max(high.z,p.z)};}
    low=low-Vec3{radius,radius,radius};high=high+Vec3{radius,radius,radius};
    return extractOrganicSurface(low,high,step,[&](Vec3 p){
        float value=-level;Vec3 normal{};
        for(auto center:centers){Vec3 d=p-center;float q=dot(d,d)/(radius*radius);
            if(q<1){float a=1-q;value+=a*a*a;normal=normal+d*(6*a*a/(radius*radius));}}
        return std::make_pair(value,normal);
    });
}
struct SurfaceOpening {Vec3 center,axis;float radius=1,depth=5;};
struct BodyEnvelopePart {Vec3 center,radius;float taper=0;};
inline float envelopeDistance(Vec3 p,const std::vector<BodyEnvelopePart>& parts) {
    float distance=1.e6f;
    for(const auto& part:parts){auto d=p-part.center;auto r=part.radius;
        if(part.taper>0){float t=std::clamp((d.y/r.y+1)*.5f,0.f,1.f);float narrowing=1.3f-part.taper*t;r.x*=narrowing;r.z*=narrowing;}
        Vec3 q{d.x/r.x,d.y/r.y,d.z/r.z},g{d.x/(r.x*r.x),d.y/(r.y*r.y),d.z/(r.z*r.z)};
        float k0=std::sqrt(dot(q,q)),k1=std::sqrt(dot(g,g));
        float next=k1>1.e-6f?k0*(k0-1)/k1:-std::min({r.x,r.y,r.z});
        const float blend=3.8f;float h=std::max(blend-std::abs(distance-next),0.f)/blend;
        distance=std::min(distance,next)-h*h*blend*.25f;
    }
    return distance;
}
inline OrganicMesh bodyEnvelope(const std::vector<BodyEnvelopePart>& parts,float step=2.4f,const std::vector<SurfaceOpening>& openings={}) {
    if(parts.empty())return {};
    Vec3 low=parts.front().center-parts.front().radius,high=parts.front().center+parts.front().radius;
    for(const auto& part:parts){auto a=part.center-part.radius,b=part.center+part.radius;
        low={std::min(low.x,a.x),std::min(low.y,a.y),std::min(low.z,a.z)};high={std::max(high.x,b.x),std::max(high.y,b.y),std::max(high.z,b.z)};}
    low=low-Vec3{6,6,6};high=high+Vec3{6,6,6};
    return extractOrganicSurface(low,high,step,[&](Vec3 p){
        const float e=.45f;auto f=[&](Vec3 q){float distance=envelopeDistance(q,parts);
            for(const auto& opening:openings){auto d=q-opening.center;float t=dot(d,opening.axis);auto radial=d-opening.axis*t;
                float bore=std::max(std::sqrt(dot(radial,radial))-opening.radius,std::abs(t)-opening.depth);
                distance=std::max(distance,-bore);}
            return distance;};
        Vec3 n{f(p+Vec3{e,0,0})-f(p-Vec3{e,0,0}),f(p+Vec3{0,e,0})-f(p-Vec3{0,e,0}),f(p+Vec3{0,0,e})-f(p-Vec3{0,0,e})};
        return std::make_pair(-f(p),unit(n));
    });
}
} // namespace evolution
