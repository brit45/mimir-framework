#pragma once
#include "simulation.hpp"
#include "microscopy_shaders.hpp"
#include "body_shaders.hpp"
#include "anatomy_mesh.hpp"
#include <SFML/Graphics.hpp>
#include <SFML/OpenGL.hpp>
#include <limits>

namespace evolution {
inline Vec3 position(const Cell& c){return {c.x,-c.y,c.z};}
inline std::array<float,4> tissueColor(Tissue t) {
    switch(t) {
        case Tissue::Skin:return {.67f,.43f,.32f,1};
        case Tissue::Muscle:return {.64f,.12f,.17f,1};
        case Tissue::Digestive:return {.8f,.48f,.38f,1};
        case Tissue::Neural:return {.86f,.69f,.65f,1};
        case Tissue::Bone:return {.93f,.87f,.7f,1};
        case Tissue::Connective:return {.76f,.68f,.58f,1};
        case Tissue::Vascular:return {.65f,.035f,.055f,1};
        case Tissue::Cardiac:return {.52f,.045f,.1f,1};
        case Tissue::Pulmonary:return {.8f,.43f,.48f,1};
        case Tissue::Gill:return {.65f,.2f,.22f,1};
        case Tissue::Mesoglea:return {.48f,.68f,.82f,1};
        case Tissue::Microbial:return {.3f,.64f,.34f,1};
        case Tissue::Hepatic:return {.42f,.16f,.12f,1};
        case Tissue::Renal:return {.58f,.16f,.23f,1};
        case Tissue::Pancreatic:return {.82f,.65f,.32f,1};
        case Tissue::Endocrine:return {.78f,.46f,.66f,1};
        case Tissue::Immune:return {.7f,.75f,.82f,1};
        case Tissue::Reproductive:return {.7f,.45f,.58f,1};
        case Tissue::Sensory:return {.27f,.4f,.55f,1};
        default:return {.52f,.72f,.78f,1};
    }
}
struct Camera3D {
    float yaw=-.38f,pitch=.14f,zoom=1.8f,focus=0;
    Vec3 target{};
    Vec3 transform(Vec3 p) const {
        p=p-target;
        const float cy=std::cos(yaw),sy=std::sin(yaw),cp=std::cos(pitch),sp=std::sin(pitch);
        Vec3 r{cy*p.x+sy*p.z,p.y,-sy*p.x+cy*p.z};
        return {r.x,cp*r.y-sp*r.z,sp*r.y+cp*r.z-680/zoom};
    }
    std::array<float,3> project(Vec3 p) const {
        auto v=transform(p);const float f=1/std::tan(22.f*3.14159265f/180);
        if(v.z>=-1)return {-10000,-10000,0};
        return {370+v.x*f*232.5f/(-v.z),447.5f-v.y*f*232.5f/(-v.z),-v.z};
    }
};
enum class View3D { Anatomy, Skeleton, Cells, Surface, Nervous, Fluids, Fibres, Reproductive, Integument };
constexpr int view3DCount=9;
inline const char* viewName(View3D mode) {
    switch(mode){case View3D::Skeleton:return "Squelette";case View3D::Cells:return "Microscope";case View3D::Surface:return "Peau";case View3D::Nervous:return "Reseau nerveux";case View3D::Fluids:return "Fluides";case View3D::Fibres:return "Fibres / tendons";case View3D::Reproductive:return "Anatomie uro-genitale";case View3D::Integument:return "Peau / follicules / glandes";default:return "Anatomie";}
}
// Visual culture medium: it follows live tissue bounds, not a preset adult body.
struct EmbryonicMedium {
    Vec3 center{},radius{38,38,34};
    float presence=0;
    std::array<float,4> tint{.50f,.72f,.77f,1};
};
inline EmbryonicMedium embryonicMedium(const World& world) {
    EmbryonicMedium medium;
    if(!animal(world.kind) || world.cells.empty())return medium;
    float fade=world.lifeCourse.active?1-world.lifeCourse.mediumPresence():std::clamp(world.postEmbryonicAge/18.f,0.f,1.f);
    medium.presence=1-fade*fade*(3-2*fade);
    if(medium.presence<=0)return medium;
    Vec3 low=position(world.cells.front()),high=low;
    for(const auto& cell:world.cells){auto p=position(cell);
        low={std::min(low.x,p.x),std::min(low.y,p.y),std::min(low.z,p.z)};
        high={std::max(high.x,p.x),std::max(high.y,p.y),std::max(high.z,p.z)};}
    medium.center=(low+high)*.5f;
    medium.radius={std::max(38.f,(high.x-low.x)*.5f+26),std::max(38.f,(high.y-low.y)*.5f+26),std::max(34.f,(high.z-low.z)*.5f+26)};
    float fit=1;
    for(const auto& cell:world.cells){auto d=position(cell)-medium.center;
        fit=std::max(fit,std::sqrt(d.x*d.x/(medium.radius.x*medium.radius.x)+d.y*d.y/(medium.radius.y*medium.radius.y)+d.z*d.z/(medium.radius.z*medium.radius.z))+.12f);}
    medium.radius=medium.radius*fit;
    if(world.kind==Organism::Cat || world.kind==Organism::Mouse || world.kind==Organism::Dolphin)
        medium.tint={.77f,.72f,.59f,1}; // Warm, pale gestational-medium illustration.
    return medium;
}
class Scene3D {
    GLuint sphere=0;
    mutable sf::Shader microscopeShader,bodyShader;
    bool bodyShaderReady=false;
    bool microscopeShaderReady=false;
    mutable std::array<TissueGeometry,tissueCount> tissueMeshes;
    mutable OrganicMesh skin,dermis,skinRim;
    mutable std::vector<GLuint> atlasLists;
    mutable std::vector<SurfaceVertex> referenceSkin;
    mutable AnatomicalMeshes detailedMeshes;
    mutable double cachedAnatomyTime=-1;
    mutable float cachedTime=-100;
    mutable std::shared_ptr<const GenomeSequence> cachedGenome;
    mutable Organism cachedKind=Organism::Generic;
    mutable size_t cachedPopulation=0;
    bool referenceActive(const World& world) const{return world.kind==Organism::Human&&humanAtlas().available();}
    void drawReference(const World& world,View3D mode) const {
        const auto& atlas=humanAtlas();if(atlasLists.size()!=atlas.parts.size())atlasLists.resize(atlas.parts.size());
        auto scale=humanReferenceScale(world.morphology,world.sizeScale());
        float cutDepth=0;for(const auto& part:atlas.parts)if(part.system=="integument"&&part.high.y-part.low.y>200){cutDepth=part.center.z;break;}
        glPushMatrix();glScalef(scale.x,scale.y,scale.z);
        for(size_t i=0;i<atlas.parts.size();++i){const auto& part=atlas.parts[i];
            bool maleOrgan=part.tissue==Tissue::Reproductive;
            if(maleOrgan&&world.physiology.reproduction.plan!=ReproductivePlan::Testicular)continue;
            bool show=mode==View3D::Anatomy || (mode==View3D::Skeleton&&part.tissue==Tissue::Bone)||
                (mode==View3D::Fibres&&(part.tissue==Tissue::Muscle||part.tissue==Tissue::Connective))||
                (mode==View3D::Nervous&&part.tissue==Tissue::Neural)||
                (mode==View3D::Fluids&&(part.tissue==Tissue::Vascular||part.tissue==Tissue::Cardiac))||
                (mode==View3D::Surface&&(part.tissue==Tissue::Skin||part.tissue==Tissue::Sensory||part.organ==OrganId::ExternalGenitalia))||
                (mode==View3D::Integument&&part.tissue==Tissue::Skin)||
                (mode==View3D::Reproductive&&(part.tissue==Tissue::Reproductive||part.organ==OrganId::Bladder));
            if(!show)continue;
            auto parent=world.physiology.find(part.organ);float formation=parent?parent->formation:0;
            if(part.tissue==Tissue::Connective)formation=std::min(world.physiology.activity(OrganId::Muscles),world.physiology.activity(OrganId::Skeleton));
            if(part.organ==OrganId::NerveNet)formation=std::max(world.physiology.activity(OrganId::Brain),world.physiology.activity(OrganId::SpinalCord));
            if(formation<.15f)continue;
            if(!atlasLists[i]){auto mesh=atlas.read(i);auto list=glGenLists(1);if(!list)throw std::runtime_error("Memoire de maillages anatomiques indisponible.");
                glNewList(list,GL_COMPILE);glBegin(GL_TRIANGLES);
                for(auto index:mesh.indices){const auto& vertex=mesh.vertices[index];glNormal3f(vertex.n.x,vertex.n.y,vertex.n.z);glVertex3f(vertex.p.x,vertex.p.y,vertex.p.z);}
                glEnd();glEndList();atlasLists[i]=list;
            }
            auto color=tissueColor(part.tissue);if(part.system=="hair")color={.12f,.075f,.045f,1};if(part.system=="arterial")color={.62f,.035f,.055f,1};if(part.system=="venous")color={.16f,.19f,.39f,1};
            if(part.tissue==Tissue::Neural&&part.organ!=OrganId::Brain)color={.80f,.73f,.55f,1};
            bool section=(mode==View3D::Anatomy&&(part.tissue==Tissue::Skin||part.tissue==Tissue::Muscle||part.tissue==Tissue::Connective))||mode==View3D::Integument;
            if(section){const GLdouble equation[]={0,0,-1,cutDepth};glClipPlane(GL_CLIP_PLANE0,equation);glEnable(GL_CLIP_PLANE0);}
            glPushMatrix();
            auto predicted=world.reasoner.enabled&&world.reasoner.neuralRanking?world.reasoner.anatomy.architectures.offset(part.organ)*20.f:Vec3{};
            auto predictedShape=world.reasoner.enabled&&world.reasoner.neuralRanking?world.reasoner.anatomy.architectures.shape(part.organ):Vec3{1,1,1};
            glTranslatef(predicted.x/scale.x,predicted.y/scale.y,predicted.z/scale.z);glTranslatef(part.center.x,part.center.y,part.center.z);
            float maturation=.25f+.75f*std::sqrt(std::clamp(formation,0.f,1.f));
            float bulk=part.tissue==Tissue::Muscle?.95f+.1f*world.reasoner.anatomy.plan.parameters.values[0]:1.f;
            glScalef(maturation*bulk*predictedShape.x,maturation*predictedShape.y,maturation*bulk*predictedShape.z);glTranslatef(-part.center.x,-part.center.y,-part.center.z);
            tissueMaterial(world,part.tissue);
            if(bodyShaderReady&&part.tissue==Tissue::Muscle){auto span=part.high-part.low;Vec3 axis=span.x>span.y&&span.x>span.z?Vec3{1,0,0}:span.y>span.z?Vec3{0,1,0}:Vec3{0,0,1};bodyShader.setUniform("fibreAxis",sf::Glsl::Vec3(axis.x,axis.y,axis.z));}
            material(color);glColor4fv(color.data());glEnable(GL_COLOR_MATERIAL);glColorMaterial(GL_FRONT_AND_BACK,GL_AMBIENT_AND_DIFFUSE);
            glCallList(atlasLists[i]);glDisable(GL_COLOR_MATERIAL);if(bodyShaderReady)sf::Shader::bind(nullptr);glPopMatrix();
            if(section)glDisable(GL_CLIP_PLANE0);
        }
        glPopMatrix();
    }
    void updateSurfaces(const World& world) const {
        if(cachedKind==world.kind && cachedGenome==world.foundingGenome.sequence && cachedPopulation==world.cells.size() && cachedAnatomyTime==world.reasoner.anatomy.plan.time && world.time>=cachedTime && world.time-cachedTime<.5f)return;
        cachedKind=world.kind;cachedTime=world.time;cachedGenome=world.foundingGenome.sequence;cachedPopulation=world.cells.size();
        const auto& plan=world.reasoner.anatomy.plan;cachedAnatomyTime=plan.time;
        auto visiblePlan=plan;
        if(referenceActive(world)){
            if(referenceSkin.empty())referenceSkin=humanAtlas().skinSamples();
            auto scale=humanReferenceScale(world.morphology,world.sizeScale());
            for(auto& element:visiblePlan.elements)if(element.layer==AnatomicalLayer::Hair||element.layer==AnatomicalLayer::Follicle||element.layer==AnatomicalLayer::CutaneousGland){
                Vec3 anchor=element.layer==AnatomicalLayer::Hair?element.a:element.c;const SurfaceVertex* closest=nullptr;float distance=1.e9f;
                for(const auto& vertex:referenceSkin){Vec3 q{vertex.p.x*scale.x,vertex.p.y*scale.y,vertex.p.z*scale.z};auto d=q-anchor;float squared=dot(d,d);if(squared<distance){distance=squared;closest=&vertex;}}
                if(closest){Vec3 q{closest->p.x*scale.x,closest->p.y*scale.y,closest->p.z*scale.z};auto normal=closest->n;
                    if(element.layer==AnatomicalLayer::Hair){float span=length(element.c-element.a);element.a=q;element.b=q+normal*(span*.6f);element.c=q+normal*span+Vec3{0,-span*.12f,0};}
                    else{element.c=q;element.a=q-normal*2;element.b=q-normal;}
                }
            }
        }
        detailedMeshes=anatomyMeshes(visiblePlan);
        if(referenceActive(world)){skin.clear();dermis.clear();skinRim.clear();return;}
        std::array<std::vector<TissueSample>,tissueCount> groups;std::vector<Vec3> all;
        for(const auto& c:world.cells){
            TissueSample sample;sample.p=position(c);sample.axis={c.polarityX,-c.polarityY,c.polarityZ};
            sample.organ=c.organ;sample.collagen=c.collagen;sample.elastin=c.elastin;
            Vec3 reference=sample.p;
            if(c.slot<world.body.size()){const auto& site=world.body[c.slot];reference={site.x,-site.y,site.z};}
            for(size_t i=0;i<world.anatomy.size();++i){const auto& part=world.anatomy[i];
                Vec3 d=reference-Vec3{part.x,-part.y,part.z};
                if(d.x*d.x/(part.rx*part.rx)+d.y*d.y/(part.ry*part.ry)+d.z*d.z/(part.rz*part.rz)<=1.05f){
                    sample.region=static_cast<int>(i)+1;sample.cranial=part.role==PartRole::Head;
                }
            }
            // Separate opposing muscle compartments rather than filling the torso with one lump.
            if(c.tissue==Tissue::Muscle)sample.region=sample.region*8+(reference.z<0?1:2)+(reference.y<0?0:2);
            groups[static_cast<size_t>(c.tissue)].push_back(sample);all.push_back(sample.p);
        }
        const auto& bone=groups[static_cast<size_t>(Tissue::Bone)];
        for(size_t i=0;i<tissueCount;++i)tissueMeshes[i]=anatomicalTissue(static_cast<Tissue>(i),groups[i],bone,plan.parameters.values);
        // Use the model's existing anatomical volumes only after local tissue occupancy.
        // No independent species mesh is loaded, and absent parts stay absent.
        std::vector<BodyEnvelopePart> envelope;
        const float scale=1; // AnatomyPart coordinates already follow post-embryonic growth.
        for(const auto& part:world.anatomy){
            Vec3 center{part.x*scale,-part.y*scale,part.z*scale},radius{part.rx*scale,part.ry*scale,part.rz*scale};
            size_t live=0,expected=0;
            auto inside=[&](Vec3 p){auto d=p-center;auto support=radius+Vec3{8,8,8};return d.x*d.x/(support.x*support.x)+d.y*d.y/(support.y*support.y)+d.z*d.z/(support.z*support.z)<1.f;};
            for(auto p:all)if(inside(p))++live;
            for(const auto& site:world.body)if(inside({site.x,-site.y,site.z}))++expected;
            if(live>=1 && static_cast<float>(live)/std::max(size_t(1),expected)>.45f){
                float taper=0;
                if(world.kind==Organism::Cat&&part.role==PartRole::Ear){center.y-=radius.y*.15f;radius.y*=.72f;taper=1.05f;}
                envelope.push_back({center,radius,taper});
            }
        }
        // During early development and for radial/unstructured organisms keep the live-cell field.
        skin=envelope.size()>=3 && world.cells.size()>world.body.size()*.65f?bodyEnvelope(envelope,world.kind==Organism::Human?1.9f:2.4f,plan.openings):organicSurface(all,world.kind==Organism::Generic?32.f:27.f,3.5f,world.kind==Organism::Generic?.9f:.5f);
        float thickness=.6f+plan.parameters.values[4]*1.6f;dermis=skin;
        for(auto& vertex:dermis)vertex.p=vertex.p-vertex.n*thickness;
        skinRim=skinCutRim(skin,thickness);
    }
    void tissueMaterial(const World& world,Tissue tissue) const {
        if(!bodyShaderReady)return;
        float collagen=0,elastin=0,energy=0;Vec3 direction{};size_t count=0;
        for(const auto& c:world.cells)if(c.tissue==tissue){
            collagen+=c.collagen;elastin+=c.elastin;energy+=c.energy;
            Vec3 axis{c.polarityX,-c.polarityY,c.polarityZ};
            if(dot(direction,axis)<0)axis=axis*-1.f;
            direction=direction+axis;++count;
        }
        float n=static_cast<float>(std::max(size_t(1),count));
        bool bone=tissue==Tissue::Bone,skin=tissue==Tissue::Skin;
        sf::Shader::bind(&bodyShader);
        bodyShader.setUniform("roughness",bone?.78f:skin?.57f:.29f+.08f*collagen/n);
        bodyShader.setUniform("tissueWarmth",bone?.03f:skin?.25f:.65f);
        bodyShader.setUniform("fibreStrength",(tissue==Tissue::Muscle||tissue==Tissue::Connective||tissue==Tissue::Cardiac)?.7f:.15f);
        auto axis=unit(direction);bodyShader.setUniform("fibreAxis",sf::Glsl::Vec3(axis.x,axis.y,axis.z));
        bodyShader.setUniform("hydration",std::clamp(elastin/n*.5f,0.f,1.f));
        bodyShader.setUniform("vitality",std::clamp(energy/n,0.f,1.f));
    }
    static void surface(const OrganicMesh& mesh,std::array<float,4> color,bool cutaway=false) {
        material(color);
        glEnable(GL_COLOR_MATERIAL);glColorMaterial(GL_FRONT_AND_BACK,GL_AMBIENT_AND_DIFFUSE);
        glBegin(GL_TRIANGLES);
        for(size_t i=0;i+2<mesh.size();i+=3){
            if(cutaway && (mesh[i].p.z+mesh[i+1].p.z+mesh[i+2].p.z)>0)continue;
            for(size_t k=i;k<i+3;++k){const auto& v=mesh[k];
                // Continuous, world-space variation avoids a separate colour per cell.
                const float grain=std::sin(v.p.x*.31f+std::sin(v.p.y*.23f))*std::sin(v.p.z*.27f+v.p.y*.12f);
                const float mottling=.96f+.035f*grain+.025f*std::sin(v.p.x*.065f+v.p.y*.09f);
                const float cavity=.94f+.06f*std::max(0.f,v.n.y);
                glColor4f(color[0]*mottling*cavity,color[1]*mottling*cavity,color[2]*mottling*cavity,color[3]);
                glNormal3f(v.n.x,v.n.y,v.n.z);glVertex3f(v.p.x,v.p.y,v.p.z);}}
        glEnd();glDisable(GL_COLOR_MATERIAL);
    }
    static void selectionMarker(Vec3 p,float radius){
        glDisable(GL_LIGHTING);glColor3f(.42f,.95f,.85f);glLineWidth(1.5f);glBegin(GL_LINE_LOOP);
        for(int i=0;i<48;++i){float a=i*6.2831853f/48;glVertex3f(p.x+std::cos(a)*(radius+3),p.y+std::sin(a)*(radius+3),p.z+radius+1);}
        glEnd();glEnable(GL_LIGHTING);
    }
    static void material(std::array<float,4> color,float alpha=1) {
        color[3]*=alpha;glMaterialfv(GL_FRONT_AND_BACK,GL_AMBIENT_AND_DIFFUSE,color.data());
        const GLfloat specular[]={.10f,.095f,.09f,1};glMaterialfv(GL_FRONT_AND_BACK,GL_SPECULAR,specular);
        glMaterialf(GL_FRONT_AND_BACK,GL_SHININESS,38);
    }
    void ellipsoid(Vec3 center,Vec3 scale,std::array<float,4> color,float alpha=1) const {
        material(color,alpha);glPushMatrix();glTranslatef(center.x,center.y,center.z);
        glScalef(scale.x,scale.y,scale.z);glCallList(sphere);glPopMatrix();
    }
    static void tube(Vec3 a,Vec3 b,float radius,std::array<float,4> color) {
        Vec3 d=b-a,u=unit(cross(unit(d),{0,1,0}));
        if(std::abs(dot(unit(d),Vec3{0,1,0}))>.98f)u={1,0,0};
        Vec3 v=unit(cross(unit(d),u));material(color);
        glBegin(GL_QUAD_STRIP);
        for(int i=0;i<=12;++i){float angle=i*6.2831853f/12;Vec3 n=u*std::cos(angle)+v*std::sin(angle);
            glNormal3f(n.x,n.y,n.z);auto p=a+n*radius;glVertex3f(p.x,p.y,p.z);p=b+n*radius;glVertex3f(p.x,p.y,p.z);}
        glEnd();
    }
    void drawMicroscopy(const World& world,const Camera3D& camera,uint64_t selected) const {
        // Back-to-front transparent specimens: a nucleus remains inside its cell.
        std::vector<const Cell*> ordered;for(const auto& cell:world.cells)ordered.push_back(&cell);
        std::stable_sort(ordered.begin(),ordered.end(),[&](const Cell* a,const Cell* b){return camera.transform(position(*a)).z<camera.transform(position(*b)).z;});
        glDisable(GL_LIGHTING);glDisable(GL_CULL_FACE);glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);glDepthMask(GL_FALSE);
        if(microscopeShaderReady){sf::Shader::bind(&microscopeShader);microscopeShader.setUniform("focusDepth",680/camera.zoom+camera.focus);}
        auto body=[&](Vec3 center,Vec3 scale,const Cell& cell,float kind){
            if(microscopeShaderReady){microscopeShader.setUniform("kind",kind);microscopeShader.setUniform("seed",static_cast<float>(cell.id%997)*.73f);microscopeShader.setUniform("cycle",cell.cycle);microscopeShader.setUniform("selected",cell.id==selected?1.f:0.f);}
            else glColor4f(.54f,.60f,.51f,kind<.5f?.18f:.35f);
            glPushMatrix();glTranslatef(center.x,center.y,center.z);
            Vec3 direction=unit({cell.polarityX,-cell.polarityY,cell.polarityZ});
            Vec3 axis=cross({1,0,0},direction);
            if(dot(axis,axis)>1e-6f)glRotatef(std::acos(std::clamp(direction.x,-1.f,1.f))*57.29578f,axis.x,axis.y,axis.z);
            else if(direction.x<0)glRotatef(180,0,1,0);
            glScalef(scale.x,scale.y,scale.z);glCallList(sphere);glPopMatrix();
        };
        for(const Cell* pointer:ordered){const auto& cell=*pointer;Vec3 p=position(cell);
            float r=cellRadius(cell)*(1+.07f*cell.cycle);
            const bool bacterium=world.kind==Organism::Bacterium;
            Vec3 shape=bacterium?Vec3{13.f+3*cell.cycle,6.5f,6.5f}:Vec3{r*(1+.09f*std::sin(cell.id*2.4f)),r*.94f,r*.89f};
            Vec3 axis=unit({cell.polarityX,-cell.polarityY,cell.polarityZ});
            // Far membrane, internal material, near membrane: preserve internal depth.
            glEnable(GL_CULL_FACE);glCullFace(GL_FRONT);body(p,shape,cell,0);glDisable(GL_CULL_FACE);
            if(bacterium){body(p,{6.5f,2.8f,2.8f},cell,2);}
            else {
                float gap=cell.cycle>.85f?r*.48f*std::clamp((cell.cycle-.85f)/.15f,0.f,1.f):0;
                if(cell.cycle>.72f&&cell.cycle<.91f){
                    // Schematic condensed chromatin during open animal mitosis.
                    int represented=cell.chromosomes?static_cast<int>(std::min(size_t(12),cell.chromosomes->chromosomeCount())):6;
                    for(int k=0;k<represented;++k){float angle=k*2.399963f;
                        Vec3 offset{std::cos(angle)*r*.22f,std::sin(angle)*r*.22f,std::sin(k*1.3f)*r*.12f};
                        body(p+offset-axis*gap,{r*.045f,r*.11f,r*.05f},cell,2);
                        if(gap>0)body(p+offset+axis*gap,{r*.045f,r*.11f,r*.05f},cell,2);
                    }
                }else{
                    float nr=r*(gap>0?.27f:.37f);
                    body(p-axis*gap,{nr,nr*.92f,nr*.87f},cell,1);
                    if(gap>0)body(p+axis*gap,{nr,nr*.92f,nr*.87f},cell,1);
                }
                // Small inclusions stay under the membrane; no coloured surface beads.
                for(int k=0;k<7;++k){float angle=k*2.399963f+cell.id*.31f;
                    Vec3 q=p+Vec3{std::cos(angle)*r*.55f,std::sin(angle)*r*.54f,std::sin(k*1.7f)*r*.32f};
                    float size=r*(.035f+.02f*(1+std::sin(k*3.1f+cell.id)));
                    body(q,{size*1.5f,size,size},cell,2);}
            }
            if(cell.tissue==Tissue::Muscle&&world.physiology.assembly.sarcomeres>.01){
                if(microscopeShaderReady)microscopeShader.setUniform("kind",2.f);
                Vec3 side=unit(cross(axis,{0,0,1}));float length=r*(.65f-.1f*world.physiology.assembly.muscleCapacity()*std::abs(world.physiology.neuralDrive));
                for(int k=-2;k<=2;++k){Vec3 offset=side*(k*r*.16f);tube(p+offset-axis*length,p+offset+axis*length,r*.018f,{.45f,.49f,.42f,1});}
            }
            glEnable(GL_CULL_FACE);glCullFace(GL_BACK);body(p,shape,cell,0);glDisable(GL_CULL_FACE);
        }
        sf::Shader::bind(nullptr);glDepthMask(GL_TRUE);glDisable(GL_BLEND);glEnable(GL_LIGHTING);
    }
    static bool visible(const Cell& c,View3D mode) {
        if(mode==View3D::Nervous)return c.tissue==Tissue::Neural || c.tissue==Tissue::Sensory || c.tissue==Tissue::Stem;
        if(mode==View3D::Fluids)return c.tissue==Tissue::Cardiac || c.tissue==Tissue::Vascular || c.tissue==Tissue::Renal || c.tissue==Tissue::Stem;
        if(mode==View3D::Skeleton)return c.tissue==Tissue::Bone || c.tissue==Tissue::Stem || c.tissue==Tissue::Microbial;
        if(mode==View3D::Anatomy && c.tissue==Tissue::Skin && c.z>0)return false;
        return true;
    }
public:
    Scene3D() {
        sphere=glGenLists(1);
        if(!sphere)throw std::runtime_error("Impossible de creer les geometries OpenGL.");
        glNewList(sphere,GL_COMPILE);
        for(int row=0;row<24;++row){float a=-1.5707963f+row*3.14159265f/24,b=a+3.14159265f/24;
            glBegin(GL_QUAD_STRIP);
            for(int col=0;col<=36;++col){float t=col*6.2831853f/36;
                for(float p:{a,b}){float x=std::cos(p)*std::cos(t),y=std::sin(p),z=std::cos(p)*std::sin(t);glNormal3f(x,y,z);glVertex3f(x,y,z);}}
            glEnd();}
        glEndList();
        if(sf::Shader::isAvailable()){microscopeShaderReady=microscopeShader.loadFromMemory(microscopyVertex,microscopyFragment);bodyShaderReady=bodyShader.loadFromMemory(bodyVertex,bodyFragment);}
    }
    ~Scene3D(){for(auto list:atlasLists)if(list)glDeleteLists(list,1);if(sphere)glDeleteLists(sphere,1);}
    Scene3D(const Scene3D&)=delete;
    Scene3D& operator=(const Scene3D&)=delete;
    uint64_t pick(const World& world,const Camera3D& camera,View3D mode,float x,float y) const {
        uint64_t result=0;float closest=std::numeric_limits<float>::max();
        for(const auto& c:world.cells)if(visible(c,mode)){
            auto p=camera.project(position(c));float r=std::max(7.f,cellRadius(c)*560.f/std::max(1.f,p[2]));
            if(std::hypot(x-p[0],y-p[1])<r && p[2]<closest){result=c.id;closest=p[2];}}
        for(const auto& particle:world.particles){auto p=camera.project({particle.x,-particle.y,particle.z});
            if(std::hypot(x-p[0],y-p[1])<14 && p[2]<closest){result=particle.id;closest=p[2];}}
        return result;
    }
    void draw(sf::RenderWindow& window,const World& world,const Camera3D& camera,View3D mode,uint64_t selected) const {
        if(world.kind==Organism::Human&&mode!=View3D::Cells&&!humanAtlas().available())throw std::runtime_error("Atlas humain absent : lancer bash examples/evolution/tools/fetch_bodyparts3d.sh");
        window.pushGLStates();
        glEnable(GL_SCISSOR_TEST);glScissor(20,120,700,465);glViewport(20,120,700,465);
        const bool microscopy=mode==View3D::Cells&&world.kind!=Organism::Virus;
        if(microscopy)glClearColor(.88f,.90f,.86f,1);else glClearColor(.035f,.052f,.065f,1);glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);glDepthFunc(GL_LEQUAL);glDepthMask(GL_TRUE);
        glEnable(GL_NORMALIZE);glDisable(GL_CULL_FACE);glDisable(GL_TEXTURE_2D);
        glMatrixMode(GL_PROJECTION);glLoadIdentity();
        const double near=1,top=std::tan(22.*3.14159265/180)*near;
        glFrustum(-top*700/465,top*700/465,-top,top,near,2000);
        glMatrixMode(GL_MODELVIEW);glLoadIdentity();
        glEnable(GL_LIGHTING);glEnable(GL_LIGHT0);glEnable(GL_LIGHT1);glEnable(GL_LIGHT2);
        const GLfloat ambient[]={.28f,.29f,.31f,1},key[]={.85f,.79f,.72f,1},fill[]={.30f,.37f,.44f,1};
        const GLfloat keyPos[]={-160,190,250,1},fillPos[]={170,30,-80,1};
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT,ambient);glLightfv(GL_LIGHT0,GL_DIFFUSE,key);glLightfv(GL_LIGHT0,GL_SPECULAR,key);glLightfv(GL_LIGHT0,GL_POSITION,keyPos);
        glLightfv(GL_LIGHT1,GL_DIFFUSE,fill);glLightfv(GL_LIGHT1,GL_POSITION,fillPos);
        const GLfloat rim[]={.32f,.37f,.42f,1},rimPos[]={70,150,-220,0};
        glLightfv(GL_LIGHT2,GL_DIFFUSE,rim);glLightfv(GL_LIGHT2,GL_POSITION,rimPos);
        glLightModeli(GL_LIGHT_MODEL_TWO_SIDE,GL_TRUE);
        glTranslatef(0,0,-680/camera.zoom);glRotatef(camera.pitch*57.29578f,1,0,0);glRotatef(camera.yaw*57.29578f,0,1,0);glTranslatef(-camera.target.x,-camera.target.y,-camera.target.z);
        if(microscopy)drawMicroscopy(world,camera,selected);
        else {
        const auto medium=embryonicMedium(world);
        const bool developed=animal(world.kind) && std::any_of(world.cells.begin(),world.cells.end(),[](const Cell& c){return c.tissue!=Tissue::Stem;});
        if(developed)updateSurfaces(world);
        // Grounding follows the actual live population, including post-embryonic growth.
        float floor=-35;for(const auto& c:world.cells)floor=std::min(floor,-c.y-18);
        if(developed && mode==View3D::Surface && !skin.empty()){
            floor=skin.front().p.y;for(const auto& v:skin)floor=std::min(floor,v.p.y);floor-=.4f;
        }
        if(developed&&referenceActive(world)){auto scale=humanReferenceScale(world.morphology,world.sizeScale());
            float referenceFloor=1.e9f;for(const auto& part:humanAtlas().parts)if(part.tissue==Tissue::Skin)referenceFloor=std::min(referenceFloor,part.low.y*scale.y);
            if(referenceFloor<1.e8f)floor=referenceFloor-.4f;
        }
        glDisable(GL_LIGHTING);glColor3f(.055f,.075f,.085f);
        if(medium.presence<1){glBegin(GL_QUADS);
        glVertex3f(-360,floor,-300);glVertex3f(360,floor,-300);glVertex3f(360,floor,300);glVertex3f(-360,floor,300);glEnd();}
        // Soft contact shadow: layered alpha, no opaque disc or dependency on shaders.
        if(!world.cells.empty() && medium.presence<1) {
            Vec3 center{};for(const auto& c:world.cells)center=center+position(c);center=center*(1.f/world.cells.size());
            float rx=18,rz=18;for(const auto& c:world.cells){rx=std::max(rx,std::abs(c.x-center.x)+10);rz=std::max(rz,std::abs(c.z-center.z)+10);}
            glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);glDepthMask(GL_FALSE);
            glBegin(GL_TRIANGLE_FAN);glColor4f(0,0,0,.32f);glVertex3f(center.x,floor+.2f,center.z);
            for(int k=0;k<=64;++k){float a=k*6.2831853f/64;glColor4f(0,0,0,0);glVertex3f(center.x+std::cos(a)*rx*1.15f,floor+.2f,center.z+std::sin(a)*rz*1.5f);}glEnd();
            glDepthMask(GL_TRUE);glDisable(GL_BLEND);
        }
        glEnable(GL_LIGHTING);
        if(developed&&referenceActive(world))drawReference(world,mode);
        if(developed && !referenceActive(world) && (mode==View3D::Surface || mode==View3D::Anatomy)) {
            updateSurfaces(world);
            if(mode==View3D::Surface) {
                auto color=tissueColor(Tissue::Skin);
                if(world.kind==Organism::Mouse)color={.48f,.43f,.4f,1};
                if(world.kind==Organism::Cat)color={.64f,.43f,.22f,1};
                if(world.kind==Organism::Dolphin)color={.35f,.49f,.58f,1};
                if(world.kind==Organism::Loach)color={.47f,.46f,.2f,1};
                if(world.kind==Organism::Slug)color={.48f,.35f,.2f,1};
                if(world.kind==Organism::Jellyfish)color={.5f,.69f,.83f,1};
                tissueMaterial(world,Tissue::Skin);
                surface(skin,color);
                if(bodyShaderReady)sf::Shader::bind(nullptr);
            }
            else if(mode==View3D::Anatomy) {
                tissueMaterial(world,Tissue::Skin);
                surface(dermis,{.66f,.31f,.28f,1},true);
                surface(skin,tissueColor(Tissue::Skin),true);surface(skinRim,{.78f,.56f,.39f,1});
                if(bodyShaderReady)sf::Shader::bind(nullptr);
                for(size_t i=2;i<tissueCount;++i) {
                    auto tissue=static_cast<Tissue>(i);
                    glPushMatrix();
                    if(tissue==Tissue::Cardiac || tissue==Tissue::Pulmonary) {
                        Vec3 center{};size_t count=0;
                        for(const auto& c:world.cells)if(c.tissue==tissue){center=center+position(c);++count;}
                        if(count)center=center*(1.f/count);
                        const float pulse=tissue==Tissue::Cardiac?1+.07f*std::sin(world.time*6):1+.04f*std::sin(world.time*2);
                        glTranslatef(center.x,center.y,center.z);glScalef(pulse,pulse,pulse);glTranslatef(-center.x,-center.y,-center.z);
                    }
                    tissueMaterial(world,tissue);
                    surface(tissueMeshes[i].body,tissueColor(tissue));
                    if(tissue==Tissue::Muscle || tissue==Tissue::Cardiac){
                        tissueMaterial(world,Tissue::Connective);surface(tissueMeshes[i].tendons,{.88f,.84f,.68f,1});
                    }
                    if(bodyShaderReady)sf::Shader::bind(nullptr);
                    glPopMatrix();
                }
            }
        }
        if(developed && !referenceActive(world) && mode==View3D::Skeleton) {
            tissueMaterial(world,Tissue::Bone);surface(tissueMeshes[static_cast<size_t>(Tissue::Bone)].body,tissueColor(Tissue::Bone));
            if(bodyShaderReady)sf::Shader::bind(nullptr);
        }
        if(developed && !referenceActive(world) && (mode==View3D::Fibres || mode==View3D::Nervous || mode==View3D::Fluids)){
            for(auto tissue:{Tissue::Muscle,Tissue::Connective,Tissue::Neural,Tissue::Vascular,Tissue::Cardiac,Tissue::Renal}){
                bool show=mode==View3D::Fibres?(tissue==Tissue::Muscle||tissue==Tissue::Connective):
                    mode==View3D::Nervous?tissue==Tissue::Neural:(tissue==Tissue::Vascular||tissue==Tissue::Cardiac||tissue==Tissue::Renal);
                if(!show)continue;
                tissueMaterial(world,tissue);auto& mesh=tissueMeshes[static_cast<size_t>(tissue)];
                surface(mesh.body,tissueColor(tissue));
                tissueMaterial(world,Tissue::Connective);surface(mesh.tendons,{.88f,.84f,.68f,1});
                if(bodyShaderReady)sf::Shader::bind(nullptr);
            }
        }
        if(developed){
            for(size_t i=0;i<anatomicalLayerCount;++i){auto layer=static_cast<AnatomicalLayer>(i);
                bool vascular=layer==AnatomicalLayer::Arterial||layer==AnatomicalLayer::Venous||layer==AnatomicalLayer::Capillary;
                bool nerve=layer==AnatomicalLayer::PeripheralNerve||layer==AnatomicalLayer::Neuronal;
                bool integument=layer==AnatomicalLayer::Hair||layer==AnatomicalLayer::Follicle||layer==AnatomicalLayer::CutaneousGland;
                bool reproductive=layer==AnatomicalLayer::Cavernous||layer==AnatomicalLayer::Spongiosum;
                bool show=(mode==View3D::Anatomy&&(vascular||nerve||reproductive||layer==AnatomicalLayer::Orifice))||
                    (mode==View3D::Fluids&&vascular)||(mode==View3D::Nervous&&nerve)||(mode==View3D::Surface&&(layer==AnatomicalLayer::Hair||layer==AnatomicalLayer::PeripheralMember||layer==AnatomicalLayer::Orifice))||
                    (mode==View3D::Integument&&(integument||layer==AnatomicalLayer::Capillary||layer==AnatomicalLayer::Orifice))||
                    (mode==View3D::Reproductive&&(reproductive||layer==AnatomicalLayer::Orifice));
                if(referenceActive(world)&&((vascular&&layer!=AnatomicalLayer::Capillary)||reproductive||layer==AnatomicalLayer::PeripheralMember||layer==AnatomicalLayer::Orifice))continue;
                if(!show)continue;
                std::array<float,4> color=layer==AnatomicalLayer::Arterial?std::array<float,4>{.64f,.045f,.065f,1}:layer==AnatomicalLayer::Venous?std::array<float,4>{.14f,.20f,.42f,1}:
                    layer==AnatomicalLayer::Capillary?std::array<float,4>{.67f,.16f,.22f,1}:nerve?std::array<float,4>{.84f,.77f,.51f,1}:layer==AnatomicalLayer::Hair?std::array<float,4>{.14f,.08f,.045f,1}:reproductive?std::array<float,4>{.58f,.26f,.33f,1}:tissueColor(Tissue::Skin);
                tissueMaterial(world,nerve?Tissue::Neural:vascular?Tissue::Vascular:reproductive?Tissue::Reproductive:Tissue::Skin);
                surface(detailedMeshes[i],color);if(bodyShaderReady)sf::Shader::bind(nullptr);
            }
            if(mode==View3D::Integument&&!referenceActive(world)){tissueMaterial(world,Tissue::Skin);surface(dermis,{.66f,.31f,.28f,1},true);surface(skin,tissueColor(Tissue::Skin),true);surface(skinRim,{.78f,.56f,.39f,1});if(bodyShaderReady)sf::Shader::bind(nullptr);}
            if(mode==View3D::Reproductive&&!referenceActive(world))for(const auto& organ:world.physiology.organs)if(organ.tissue==Tissue::Reproductive||organ.id==OrganId::Bladder){
                std::vector<TissueSample> samples;for(const auto& c:world.cells)if(c.organ==organ.id)samples.push_back({position(c),{c.polarityX,-c.polarityY,c.polarityZ},c.organ});
                auto mesh=anatomicalTissue(organ.tissue,samples,{},world.reasoner.anatomy.plan.parameters.values);tissueMaterial(world,organ.tissue);surface(mesh.body,tissueColor(organ.tissue));if(bodyShaderReady)sf::Shader::bind(nullptr);
            }
        }
        for(const auto& c:world.cells) {
            if(!visible(c,mode))continue;
            // Macroscopic tissue views consume tissue meshes exclusively. Individual
            // cell ellipsoids and the old bone tubes would otherwise cover the new anatomy.
            if(developed){if(c.id==selected)selectionMarker(position(c),5.f);continue;}
            Vec3 p=position(c);float r=cellRadius(c)*(1+.07f*c.cycle);auto color=tissueColor(c.tissue);
            bool microscopic=mode==View3D::Cells || mode==View3D::Fibres || c.tissue==Tissue::Stem;
            if(c.energy<.3f)color={.25f,.16f,.15f,1};
            if(mode==View3D::Surface && c.tissue!=Tissue::Stem)color=tissueColor(Tissue::Skin);
            if(world.kind==Organism::Bacterium) {
                ellipsoid(p,{6.5f,12.f+3*c.cycle,6.5f},tissueColor(Tissue::Microbial));
                for(int j=0;j<8;++j){Vec3 a=p+Vec3{std::sin(j*1.2f)*3,-8+j*2.f,6};Vec3 b=p+Vec3{std::sin((j+1)*1.2f)*3,-6+j*2.f,6};tube(a,b,.6f,{.92f,.8f,.35f,1});}
                for(int j=0;j<9;++j)tube(p+Vec3{std::sin(j*.7f)*3,12+j*2.f,0},p+Vec3{std::sin((j+1)*.7f)*3,14+j*2.f,0},.35f,{.45f,.7f,.4f,1});
            }else if(microscopic) {
                if(mode==View3D::Fibres)glPolygonMode(GL_FRONT_AND_BACK,GL_LINE);
                ellipsoid(p,{r,r,r},color);
                glPolygonMode(GL_FRONT_AND_BACK,GL_FILL);
                if(c.cycle>.96f){float gap=(c.cycle-.96f)*r*12;Vec3 axis=unit({c.polarityX,-c.polarityY,c.polarityZ});ellipsoid(p+axis*gap,{r*.6f,r*.8f,r*.8f},color);ellipsoid(p-axis*gap,{r*.6f,r*.8f,r*.8f},color);}
                if(mode==View3D::Fibres){
                    for(int k=0;k<8;++k){float a=k*6.2831853f/8;Vec3 q=p+Vec3{std::cos(a)*r*.85f,std::sin(a)*r*.85f,r*.4f};
                        tube(p+Vec3{0,0,r*.3f},q,.18f*c.microtubules,{.32f,.84f,.65f,1});
                        Vec3 b=p+Vec3{std::cos(a+.5f)*r*.85f,std::sin(a+.5f)*r*.85f,r*.4f};tube(q,b,.2f*c.actin,{.9f,.33f,.3f,1});
                        tube(q,p+Vec3{q.x-p.x,q.y-p.y,-r*.5f},.15f*c.intermediate,{.64f,.5f,.9f,1});
                    }
                }
                if(c.cycle>.72f){Vec3 axis=unit({c.polarityX,-c.polarityY,c.polarityZ});Vec3 left=p-axis*(r*.6f)+Vec3{0,0,r*.7f},right=p+axis*(r*.6f)+Vec3{0,0,r*.7f};
                    for(int k=-2;k<=2;++k){tube(left,p+Vec3{0,k*r*.18f,r*.7f},.13f*c.microtubules,{.32f,.84f,.65f,1});tube(right,p+Vec3{0,k*r*.18f,r*.7f},.13f*c.microtubules,{.32f,.84f,.65f,1});}}
                if(c.cycle>.91f){Vec3 axis=unit({c.polarityX,-c.polarityY,c.polarityZ}),u=unit(cross(axis,{0,1,0}));if(std::abs(dot(axis,Vec3{0,1,0}))>.98f)u={1,0,0};Vec3 v=unit(cross(axis,u));float ring=r*std::clamp((1-c.cycle)/.09f,.15f,1.f);for(int k=0;k<24;++k){float a=k*6.2831853f/24,b=(k+1)*6.2831853f/24;tube(p+u*(std::cos(a)*ring)+v*(std::sin(a)*ring),p+u*(std::cos(b)*ring)+v*(std::sin(b)*ring),.3f*c.actin,{.95f,.27f,.24f,1});}}
                if(c.vesicles>.05f)for(int k=0;k<3;++k){float a=world.time*2+k*2.094f;ellipsoid(p+Vec3{std::cos(a)*r*.65f,std::sin(a)*r*.65f,r*.7f},{.8f,.8f,.8f},{.92f,.73f,.3f,1});}
                float separation=c.cycle>.85f?(c.cycle-.85f)*35:0;
                ellipsoid(p+Vec3{-separation,0,r*.8f},{r*.32f,r*.32f,r*.27f},{.14f,.2f,.27f,1});
                if(c.cycle>.38f)ellipsoid(p+Vec3{separation+2,0,r*.82f},{r*.24f,r*.24f,r*.2f},{.22f,.25f,.34f,1});
                if(c.id==1 && world.births==0){
                    for(int i=0;i<8;++i){float a=i*6.2831853f/8;ellipsoid(p+Vec3{std::cos(a)*r*.65f,std::sin(a)*r*.65f,r*.5f},{1.7f,1.7f,1.7f},{.85f,.66f,.3f,1});}}
            }
            if(c.id==selected){
                selectionMarker(p,r);
            }
        }
        if(mode==View3D::Nervous && !developed) {
            for(const auto& edge:world.physiology.synapses){const auto& a=world.physiology.nodes[edge.from];const auto& b=world.physiology.nodes[edge.to];
                tube({a.x,-a.y,a.z},{b.x,-b.y,b.z},.3f,{.17f+.8f*a.trace,.48f,.6f,1});}
            for(const auto& n:world.physiology.nodes)ellipsoid({n.x,-n.y,n.z},{1.7f,1.7f,1.7f},n.fired?std::array<float,4>{1,.9f,.3f,1}:std::array<float,4>{.35f,.7f,.82f,1});
        }
        if(mode==View3D::Fluids && !developed){
            const auto& physiology=world.physiology;
            for(const auto& v:physiology.vessels){const auto& a=physiology.organs[v.from];const auto& b=physiology.organs[v.to];if(a.formation==0 || b.formation==0)continue;
                Vec3 start{a.x,-a.y,a.z},end{b.x,-b.y,b.z};tube(start,end,.65f,{.52f,.08f,.1f,1});
                if(physiology.bloodFlow>.01f)for(int k=0;k<3;++k){float t=std::fmod(static_cast<float>(physiology.totalFlow)*.5f+k/3.f,1.f);Vec3 p=start+(end-start)*t;ellipsoid(p,{1,1,1},{.9f,.15f,.15f,1});}}
        }
        if(mode==View3D::Fluids&&world.physiology.assembly.bloodEnabled){
            const auto& a=world.physiology.assembly;const auto& vessels=world.physiology.vessels;
            auto particles=[&](double amount,int maximum,std::array<float,4> color,Vec3 scale,bool nucleated){
                int count=std::min(maximum,static_cast<int>(std::max(0.,amount)*16));
                if(vessels.empty())return;
                for(int k=0;k<count;++k){const auto& vessel=vessels[static_cast<size_t>(k)%vessels.size()];
                    const auto& from=world.physiology.organs[vessel.from];const auto& to=world.physiology.organs[vessel.to];if(from.formation==0||to.formation==0)continue;
                    float t=std::fmod(static_cast<float>(world.physiology.totalFlow)*.08f+k*.137f,1.f);
                    Vec3 p=Vec3{from.x,-from.y,from.z}*(1-t)+Vec3{to.x,-to.y,to.z}*t;
                    p=p+Vec3{std::sin(k*3.1f)*2,std::cos(k*2.7f)*2,2};ellipsoid(p,scale,color);
                    if(nucleated)ellipsoid(p+Vec3{0,0,scale.z*.8f},scale*.38f,{.29f,.24f,.35f,1});
                }
            };
            particles(a.redCells,48,{.65f,.18f,.20f,1},{2.2f,1,2.2f},world.kind==Organism::Loach);
            particles(a.whiteCells,12,{.77f,.75f,.83f,1},{2.3f,2.3f,2.3f},true);
            particles(a.platelets+a.activatedPlatelets,28,{.67f,.55f,.72f,1},{.9f,.65f,.8f},!a.mammalianPlatelets);
            glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);glDepthMask(GL_FALSE);
            for(const auto& vessel:vessels){const auto& from=world.physiology.organs[vessel.from];const auto& to=world.physiology.organs[vessel.to];
                if(from.formation>0&&to.formation>0)tube({from.x,-from.y,from.z},{to.x,-to.y,to.z},1.3f,{.83f,.76f,.47f,.18f});}
            glDepthMask(GL_TRUE);glDisable(GL_BLEND);
            if(a.fibrin>.001)if(auto* vessel=world.physiology.find(OrganId::Vessels)){
                Vec3 p{vessel->x,-vessel->y,vessel->z};
                for(int k=0;k<12;++k){float phase=k*2.399963f;Vec3 offset{std::cos(phase)*7,std::sin(phase)*7,1};tube(p-offset,p+offset,.2f,{.88f,.76f,.48f,1});}
            }
            if(auto* gland=world.physiology.find(OrganId::SalivaryGlands);gland&&a.mucinGel>.01){
                Vec3 p{gland->x,-gland->y,gland->z};glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
                ellipsoid(p,{8,6,6},{.75f,.86f,.79f,.35f});
                for(int k=-2;k<=2;++k)tube(p+Vec3{-6,k*2.f,2},p+Vec3{6,k*2.f,2},.2f,{.62f,.78f,.68f,1});
                glDisable(GL_BLEND);
            }
        }
        if(mode==View3D::Fluids){const auto& r=world.physiology.reproduction;
            if(auto* testis=world.physiology.find(OrganId::Testes);testis&&r.sperm>0){
                for(int k=0;k<std::min(6,static_cast<int>(r.sperm*12));++k){Vec3 p{testis->x+k*1.5f,-testis->y+std::sin(world.time+k)*2,testis->z+3};
                    ellipsoid(p,{.7f,1.1f,.6f},{.7f,.77f,.83f,1});tube(p,p+Vec3{std::sin(k+world.time)*2,-5,0},.15f,{.61f,.72f,.77f,1});}
            }
            if(auto* ovary=world.physiology.find(OrganId::Ovaries);ovary&&r.secondaryOocytes>0)ellipsoid({ovary->x,-ovary->y,ovary->z+3},{3,3,3},{.87f,.73f,.65f,1});
        }
        if(developed && mode==View3D::Surface && world.kind!=Organism::Generic) {
            if(world.kind==Organism::Mouse || world.kind==Organism::Cat || world.kind==Organism::Dolphin || world.kind==Organism::Loach) {
                auto head=std::find_if(world.anatomy.begin(),world.anatomy.end(),[](const AnatomyPart& p){return p.role==PartRole::Head;});
                if(head!=world.anatomy.end())for(float side:{-1.f,1.f}) {
                    const float growth=1; // Anatomical coordinates are already scaled by World.
                    Vec3 eye{(head->x-head->rx*.25f)*growth,(-head->y+head->ry*.15f)*growth,(head->z+side*head->rz*.95f)*growth};
                    ellipsoid(eye,{2.2f,2.5f,1.4f},{.035f,.028f,.022f,1});
                    ellipsoid(eye+Vec3{-.5f,.7f,side*1.25f},{.3f,.3f,.25f},{.9f,.94f,1,1});
                }
            }
        }
        if(world.kind==Organism::Virus) {
            if(world.hostAvailable && world.hostsRemaining){
                glPolygonMode(GL_FRONT_AND_BACK,GL_LINE);ellipsoid({0,0,0},{72,72,60},{.17f,.35f,.39f,1});glPolygonMode(GL_FRONT_AND_BACK,GL_FILL);
            }
            const float t=1.618034f;
            const Vec3 vertices[12]={{-1,t,0},{1,t,0},{-1,-t,0},{1,-t,0},{0,-1,t},{0,1,t},{0,-1,-t},{0,1,-t},{t,0,-1},{t,0,1},{-t,0,-1},{-t,0,1}};
            constexpr int faces[20][3]={{0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},{1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},{3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},{4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}};
            for(const auto& virus:world.particles){Vec3 center{virus.x,-virus.y,virus.z};material({.43f,.42f,.73f,1});glBegin(GL_TRIANGLES);
                for(const auto& f:faces){Vec3 a=unit(vertices[f[0]])*7,b=unit(vertices[f[1]])*7,c=unit(vertices[f[2]])*7,n=unit(cross(b-a,c-a));glNormal3f(n.x,n.y,n.z);
                    for(auto q:{a,b,c}){q=q+center;glVertex3f(q.x,q.y,q.z);}}
                glEnd();
                for(auto v:vertices){Vec3 a=center+unit(v)*7,b=center+unit(v)*10;tube(a,b,.6f,{.74f,.47f,.3f,1});ellipsoid(b,{1.2f,1.2f,1.2f},{.8f,.54f,.35f,1});}
            }
        }
        if(world.lifeCourse.active && !world.lifeCourse.born && world.lifeCourse.implantation>0 && medium.presence>0){
            const auto& life=world.lifeCourse;
            Vec3 attachment=medium.center+Vec3{0,-medium.radius.y*.82f,0};
            // Illustrative maternal interface and cord, not a resolved uterine/placental anatomy.
            ellipsoid(attachment,{medium.radius.x*.8f,3,medium.radius.z*.7f},{.38f,.16f,.19f,1});
            if(life.implanted){
                ellipsoid(attachment+Vec3{0,3,0},{18*life.placenta+2,3,12*life.placenta+2},{.52f,.12f,.16f,1});
                Vec3 entry=medium.center+Vec3{0,-medium.radius.y*.12f,0};
                Vec3 bend=(entry+attachment)*.5f+Vec3{8,0,5};
                tube(attachment+Vec3{0,4,0},bend,1.5f,{.57f,.31f,.35f,1});tube(bend,entry,1.5f,{.57f,.31f,.35f,1});
            }
        }
        if(medium.presence>0) {
            glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_FALSE);
            // Draw far shell before near shell; neither writes depth over the embryo.
            glEnable(GL_CULL_FACE);glFrontFace(GL_CCW);
            auto tint=medium.tint;
            const float ripple=1+.008f*std::sin(world.time*.7f);
            glCullFace(GL_FRONT);ellipsoid(medium.center,medium.radius*ripple,tint,.11f*medium.presence);
            glCullFace(GL_BACK);ellipsoid(medium.center,medium.radius*ripple,tint,.08f*medium.presence);
            glDisable(GL_CULL_FACE);
            glDisable(GL_LIGHTING);
            glPointSize(1.7f);glBegin(GL_POINTS);
            for(int k=0;k<85;++k){
                // Suspended specks drift smoothly; no gas bubbles in the protective fluid.
                const float a=k*2.399963f+world.time*.016f;
                const float y=std::sin(k*7.13f+world.time*.035f)*.82f;
                const float r=std::sqrt(std::max(0.f,1-y*y))*(.35f+.5f*std::abs(std::sin(k*4.71f)));
                Vec3 p=medium.center+Vec3{std::cos(a)*r*medium.radius.x,y*medium.radius.y,std::sin(a)*r*medium.radius.z};
                glColor4f(.84f,.88f,.81f,.20f*medium.presence);glVertex3f(p.x,p.y,p.z);
            }
            glEnd();glPointSize(1);
            // A fine illuminated meniscus helps read the enclosing volume.
            glLineWidth(1);glColor4f(tint[0],tint[1],tint[2],.23f*medium.presence);
            glBegin(GL_LINE_LOOP);
            for(int k=0;k<96;++k){float a=k*6.2831853f/96;
                // Camera-facing ellipse, rather than a world-aligned ring.
                const float cy=std::cos(camera.yaw),sy=std::sin(camera.yaw),cp=std::cos(camera.pitch),sp=std::sin(camera.pitch);
                Vec3 u{cy,0,sy},v{sy*sp,cp,-cy*sp};
                auto q=u*std::cos(a)+v*std::sin(a);
                auto p=medium.center+Vec3{q.x*medium.radius.x,q.y*medium.radius.y,q.z*medium.radius.z}*ripple;
                glVertex3f(p.x,p.y,p.z);
            }
            glEnd();glDepthMask(GL_TRUE);glDisable(GL_BLEND);
        }
        }
        glDisable(GL_LIGHT2);glDisable(GL_LIGHTING);glDisable(GL_SCISSOR_TEST);glDisable(GL_DEPTH_TEST);
        window.popGLStates();
        window.resetGLStates();
        if(auto error=glGetError();error!=GL_NO_ERROR)
            throw std::runtime_error("Erreur de rendu OpenGL : "+std::to_string(error));
    }
};
} // namespace evolution
