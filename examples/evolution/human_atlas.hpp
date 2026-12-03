#pragma once
#include "organic_geometry.hpp"
#include "biology_types.hpp"
#include "include/json.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cstdint>

namespace evolution {
inline Tissue atlasTissue(const std::string& s){
#define TISSUE_VALUE(name) if(s==#name)return Tissue::name
    TISSUE_VALUE(Skin);TISSUE_VALUE(Muscle);TISSUE_VALUE(Bone);TISSUE_VALUE(Connective);TISSUE_VALUE(Vascular);TISSUE_VALUE(Neural);
    TISSUE_VALUE(Cardiac);TISSUE_VALUE(Pulmonary);TISSUE_VALUE(Hepatic);TISSUE_VALUE(Renal);TISSUE_VALUE(Pancreatic);TISSUE_VALUE(Endocrine);
    TISSUE_VALUE(Immune);TISSUE_VALUE(Reproductive);TISSUE_VALUE(Sensory);TISSUE_VALUE(Digestive);
#undef TISSUE_VALUE
    throw std::runtime_error("Tissu d'atlas inconnu : "+s);
}
inline OrganId atlasOrgan(const std::string& s){
#define ORGAN_VALUE(name) if(s==#name)return OrganId::name
    ORGAN_VALUE(Skin);ORGAN_VALUE(Muscles);ORGAN_VALUE(Skeleton);ORGAN_VALUE(Connective);ORGAN_VALUE(Vessels);ORGAN_VALUE(Brain);
    ORGAN_VALUE(SpinalCord);ORGAN_VALUE(NerveNet);ORGAN_VALUE(Heart);ORGAN_VALUE(Lungs);ORGAN_VALUE(Liver);ORGAN_VALUE(Kidneys);
    ORGAN_VALUE(Bladder);ORGAN_VALUE(Pancreas);ORGAN_VALUE(Stomach);ORGAN_VALUE(Intestine);ORGAN_VALUE(SalivaryGlands);ORGAN_VALUE(Thyroid);
    ORGAN_VALUE(Adrenals);ORGAN_VALUE(Pituitary);ORGAN_VALUE(Spleen);ORGAN_VALUE(Testes);ORGAN_VALUE(Prostate);ORGAN_VALUE(SeminalVesicles);
    ORGAN_VALUE(Epididymis);ORGAN_VALUE(VasDeferens);ORGAN_VALUE(ExternalGenitalia);ORGAN_VALUE(Eyes);ORGAN_VALUE(Ears);
#undef ORGAN_VALUE
    throw std::runtime_error("Organe d'atlas inconnu : "+s);
}
struct AtlasPart {
    std::string id,name,system;Tissue tissue;OrganId organ;std::vector<std::string> concepts;
    uint64_t offset=0;size_t vertices=0,indices=0;Vec3 center,low,high;
};
struct IndexedAnatomicalMesh {std::vector<SurfaceVertex> vertices;std::vector<uint32_t> indices;};
class HumanAtlas {
    std::filesystem::path directory;
public:
    nlohmann::json metadata;
    std::vector<AtlasPart> parts;
    static std::filesystem::path defaultPath(){
#ifdef MIMIR_EVOLUTION_DATA_DIR
        return std::filesystem::path(MIMIR_EVOLUTION_DATA_DIR)/"assets/bodyparts3d";
#else
        return "examples/evolution/assets/bodyparts3d";
#endif
    }
    explicit HumanAtlas(std::filesystem::path path=defaultPath()):directory(std::move(path)){
        std::ifstream input(directory/"atlas.json");if(!input)return;input>>metadata;
        if(metadata.at("schema_version")!=1||metadata.at("license")!="CC-BY-4.0"||!metadata.at("parts").is_array())throw std::runtime_error("Manifeste d'atlas humain incompatible.");
        auto size=std::filesystem::file_size(directory/"meshes.bin");
        if(size!=metadata.at("packed_bytes").get<uint64_t>())throw std::runtime_error("Pack anatomique incomplet.");
        auto point=[](const auto& a){return Vec3{a[0].template get<float>(),a[1].template get<float>(),a[2].template get<float>()};};
        for(const auto& record:metadata.at("parts")){
            AtlasPart part{};part.id=record.at("id");part.name=record.at("name");part.system=record.at("system");part.tissue=atlasTissue(record.at("tissue"));part.organ=atlasOrgan(record.at("organ"));
            part.concepts=record.value("concepts",std::vector<std::string>{});
            part.offset=record.at("offset");part.vertices=record.at("vertices");part.indices=record.at("indices");
            if(part.vertices>20000000||part.indices>60000000||part.indices%3||part.offset>size||part.vertices*24ull+part.indices*4ull>size-part.offset)throw std::runtime_error("Bornes du maillage anatomique invalides.");
            part.center=point(record.at("center"));part.low=point(record.at("low"));part.high=point(record.at("high"));parts.push_back(std::move(part));
        }
    }
    bool available() const{return !parts.empty();}
    IndexedAnatomicalMesh read(size_t index) const {
        const auto& part=parts.at(index);IndexedAnatomicalMesh mesh;mesh.vertices.resize(part.vertices);mesh.indices.resize(part.indices);
        std::ifstream stream(directory/"meshes.bin",std::ios::binary);stream.seekg(static_cast<std::streamoff>(part.offset));
        for(auto& v:mesh.vertices){float fields[6];stream.read(reinterpret_cast<char*>(fields),sizeof(fields));
            v={{fields[0],fields[1],fields[2]},unit({fields[3],fields[4],fields[5]})};
            if(!stream||!std::isfinite(v.p.x+v.p.y+v.p.z+v.n.x+v.n.y+v.n.z))throw std::runtime_error("Sommet d'atlas invalide.");}
        for(auto& index:mesh.indices){unsigned char b[4];stream.read(reinterpret_cast<char*>(b),4);index=static_cast<uint32_t>(b[0])|(static_cast<uint32_t>(b[1])<<8)|(static_cast<uint32_t>(b[2])<<16)|(static_cast<uint32_t>(b[3])<<24);
            if(!stream||index>=mesh.vertices.size())throw std::runtime_error("Indice d'atlas invalide.");}
        return mesh;
    }
    std::vector<SurfaceVertex> skinSamples() const {
        std::vector<SurfaceVertex> result;
        for(size_t i=0;i<parts.size();++i)if(parts[i].tissue==Tissue::Skin&&parts[i].system!="hair"){auto mesh=read(i);size_t step=std::max(size_t(1),mesh.vertices.size()/10000);
            for(size_t j=0;j<mesh.vertices.size();j+=step)result.push_back(mesh.vertices[j]);}
        if(result.size()>16000){std::vector<SurfaceVertex> compact;for(size_t i=0;i<16000;++i)compact.push_back(result[i*result.size()/16000]);return compact;}return result;
    }
};
inline const HumanAtlas& humanAtlas(){static HumanAtlas atlas;return atlas;}
inline nlohmann::json humanReferenceReport(){
    const auto& atlas=humanAtlas();if(!atlas.available())return {{"available",false}};
    nlohmann::json systems=nlohmann::json::object();for(const auto& part:atlas.parts){if(!systems.contains(part.system))systems[part.system]=0;systems[part.system]=systems[part.system].get<size_t>()+1;}
    return {{"available",true},{"source",atlas.metadata.at("source")},{"license",atlas.metadata.at("license")},{"source_sha256",atlas.metadata.at("source_sha256")},{"parts",atlas.parts.size()},{"triangles",atlas.metadata.at("triangles")},{"systems",systems},{"provider_polygon_reduction_percent",99},{"additional_polygon_reduction",false},{"role","adult_male_reference_geometry_not_a_genome_prediction"}};
}
inline Vec3 humanReferenceScale(const Morphology& morphology,float growth=1){return {(.85f+.3f*morphology.width)*growth,(.85f+.3f*morphology.length)*growth,(.85f+.3f*morphology.head)*growth};}
template<class Sites,class Physiology> void fitHumanReference(Sites& sites,Physiology& physiology,const Morphology& morphology){
    const auto& atlas=humanAtlas();if(!atlas.available())return;
    auto scale=humanReferenceScale(morphology);
    for(auto& organ:physiology.organs){
        if(organ.id==OrganId::Skin||organ.id==OrganId::Muscles||organ.id==OrganId::Skeleton||organ.id==OrganId::Connective||organ.id==OrganId::Vessels||organ.id==OrganId::Brain||organ.tissue==Tissue::Stem)continue;
        Vec3 target{};size_t count=0;
        for(const auto& part:atlas.parts)if(part.organ==organ.id){target=target+part.center;++count;}
        if(!count)continue;
        target=target*(1.f/count);target={target.x*scale.x,target.y*scale.y,target.z*scale.z};
        Vec3 delta=target-Vec3{organ.x,-organ.y,organ.z};
        for(auto& site:sites)if(site.organ==organ.id){site.x+=delta.x;site.y-=delta.y;site.z+=delta.z;}
        organ.x=target.x;organ.y=-target.y;organ.z=target.z;
    }
}
}
