#pragma once
#include "Model.hpp"
#include "Serialization/Serialization.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

namespace CheckpointTest {
namespace fs=std::filesystem;
using namespace Mimir::Serialization;
struct Directory {
    fs::path path=fs::temp_directory_path()/("mimir-checkpoint-test-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Directory(){fs::create_directories(path);}
    ~Directory(){std::error_code ignored;fs::remove_all(path,ignored);}
};
inline void build(Model& model,float offset=0) {
    model.setModelName("checkpoint-test");model.setHasTokenizer(false);model.setHasEncoder(false);
    model.modelConfig={{"type","checkpoint-test"},{"fixture_metadata","preserve"}};
    for(const auto& name:{"first","second"}){
        model.push(name,"Constant",3);model.getLayerByName(name)->trainable_parameter=true;
    }
    model.allocateParams();
    float next=offset;
    for(auto& layer:model.getMutableLayers())for(size_t i=0;i<layer.getWeightsSize();++i)layer.getWeights()[i]=++next*.125f;
}
inline std::vector<float> weights(const Model& model) {
    std::vector<float> result;
    for(const auto& layer:model.getLayers())if(layer.getWeightsSize())
        result.insert(result.end(),layer.getWeights(),layer.getWeights()+layer.getWeightsSize());
    return result;
}
inline SaveOptions saveOptions(CheckpointFormat format) {
    SaveOptions options;options.format=format;options.save_encoder=false;options.save_tokenizer=false;options.include_git_info=false;return options;
}
inline LoadOptions loadOptions(CheckpointFormat format) {
    LoadOptions options;options.format=format;options.load_encoder=false;options.load_tokenizer=false;return options;
}
inline std::vector<char> bytes(const fs::path& path){
    std::ifstream in(path,std::ios::binary);return {std::istreambuf_iterator<char>(in),{}};
}
inline std::map<std::string,std::vector<char>> files(const fs::path& root) {
    std::map<std::string,std::vector<char>> result;
    if(fs::is_regular_file(root)){result[""]=bytes(root);return result;}
    for(const auto& e:fs::recursive_directory_iterator(root))if(e.is_regular_file())result[fs::relative(e.path(),root).generic_string()]=bytes(e.path());
    return result;
}
}
