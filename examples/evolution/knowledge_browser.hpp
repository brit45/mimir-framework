#pragma once
#include <SFML/Graphics.hpp>
#include <SFML/Window/Clipboard.hpp>
#include "include/json.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace evolution {
// Documentary browser. Reading a rule never changes simulation coefficients.
class KnowledgeBrowser {
    nlohmann::json catalog;
    std::vector<size_t> matches;
    sf::String query;
    size_t selected=0;
    int scroll=0;
    std::string error;
    static std::string utf8(const sf::String& s) {auto bytes=s.toUtf8();return {bytes.begin(),bytes.end()};}
    static std::string lower(std::string s) {for(char& c:s)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));return s;}
    void filter() {
        matches.clear();selected=0;scroll=0;
        if(catalog.is_null())return;
        const auto needle=lower(utf8(query));
        for(size_t i=0;i<catalog.at("rules").size();++i) {
            const auto& r=catalog["rules"][i];std::string haystack;
            for(const char* key:{"id","title","statement","scope","category"})haystack+=r.at(key).get<std::string>()+" ";
            for(const auto& p:r.at("participants")){
                haystack+=p.at("entity").get<std::string>()+" ";
                for(const auto& e:catalog.at("entities"))if(e.at("id")==p.at("entity"))haystack+=e.at("label").get<std::string>()+" ";
            }
            if(lower(haystack).find(needle)!=std::string::npos)matches.push_back(i);
        }
    }
    const nlohmann::json* current() const {return matches.empty()?nullptr:&catalog.at("rules").at(matches.at(selected));}
public:
    bool open=false;
    explicit KnowledgeBrowser(const std::filesystem::path& path) {
        try {
            std::ifstream in(path);if(!in)throw std::runtime_error("Catalogue introuvable : "+path.string());in>>catalog;
            if(catalog.at("schema_version")!=1||!catalog.at("rules").is_array())throw std::runtime_error("Schema du catalogue incompatible.");
            filter();
        }catch(const std::exception& e){error=e.what();catalog=nullptr;}
    }
    void event(const sf::Event& event) {
        if(auto key=event.getIf<sf::Event::KeyPressed>()) {
            if(key->code==sf::Keyboard::Key::Escape)open=false;
            else if(key->control&&key->code==sf::Keyboard::Key::A){query.clear();filter();}
            else if(key->control&&key->code==sf::Keyboard::Key::V){query+=sf::Clipboard::getString();filter();}
            else if(key->control&&key->code==sf::Keyboard::Key::C){
                if(const auto* r=current()){
                    std::string refs;
                    for(const auto& id:r->at("source_ids"))for(const auto& s:catalog.at("sources"))if(s.at("id")==id)refs+=s.at("url").get<std::string>()+"\n";
                    sf::Clipboard::setString(sf::String::fromUtf8(refs.begin(),refs.end()));
                }
            }else if(key->code==sf::Keyboard::Key::Backspace&&query.getSize()){query.erase(query.getSize()-1);filter();}
            else if(key->code==sf::Keyboard::Key::Down&&!matches.empty()){selected=std::min(selected+1,matches.size()-1);scroll=0;}
            else if(key->code==sf::Keyboard::Key::Up&&selected){--selected;scroll=0;}
        }
        if(auto typed=event.getIf<sf::Event::TextEntered>();typed&&typed->unicode>=32&&typed->unicode!=127&&!sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LControl)&&!sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RControl)) {query+=sf::String(typed->unicode);filter();}
        if(auto wheel=event.getIf<sf::Event::MouseWheelScrolled>())scroll=std::max(0,scroll-static_cast<int>(wheel->delta*3));
        if(auto mouse=event.getIf<sf::Event::MouseButtonPressed>();mouse&&mouse->button==sf::Mouse::Button::Left) {
            int x=mouse->position.x,y=mouse->position.y;
            if(x>=1050&&y>=22&&y<54)open=false;
            else if(x>=900&&x<1040&&y>=22&&y<54){query="lifecycle";filter();}
            if(x>=35&&x<440&&y>=150&&y<654) {
                size_t start=selected>6?selected-6:0,index=start+static_cast<size_t>((y-150)/36);
                if(index<matches.size()){selected=index;scroll=0;}
            }
        }
    }
    void draw(sf::RenderWindow& window,const sf::Font& font) {
        auto rect=[&](float x,float y,float w,float h,sf::Color color){sf::RectangleShape r({w,h});r.setPosition({x,y});r.setFillColor(color);window.draw(r);};
        auto text=[&](const std::string& value,float x,float y,unsigned size=14,sf::Color color=sf::Color(210,222,231)){
            sf::Text t(font,sf::String::fromUtf8(value.begin(),value.end()),size);t.setPosition({x,y});t.setFillColor(color);window.draw(t);
        };
        rect(15,10,1170,760,{17,29,41});text("BASE BIOLOGIQUE | mécanismes et observations référencés",35,25,22,{112,231,189});
        rect(900,22,140,32,{43,66,79});text("Cycle de vie",914,27);
        rect(1050,22,115,32,{43,66,79});text("Fermer",1070,27);
        text("Recherche : saisir un mot, un identifiant ou une molécule | Ctrl+A : effacer | Ctrl+C : copier les sources",35,65,13);
        rect(35,91,1130,36,{30,47,61});text(utf8(query)+" |",45,98,16);
        if(!error.empty()){text(error,35,160,14,{255,150,140});return;}
        text(std::to_string(matches.size())+" règles | "+std::to_string(catalog.at("sources").size())+" sources | Flèches : sélection | Molette : détail",35,130,12);
        const size_t start=selected>6?selected-6:0;
        for(size_t row=0;row<14&&start+row<matches.size();++row) {
            const auto& r=catalog.at("rules").at(matches[start+row]);float y=150+row*36.f;
            rect(35,y,405,34,start+row==selected?sf::Color(46,81,89):sf::Color(25,41,54));
            auto title=sf::String::fromUtf8(r.at("title").get_ref<const std::string&>().begin(),r.at("title").get_ref<const std::string&>().end());
            if(title.getSize()>43)title=title.substring(0,40)+"...";
            text(utf8(title),44,y+7,13);
        }
        std::vector<sf::String> lines;
        auto line=[&](const std::string& value){
            auto s=sf::String::fromUtf8(value.begin(),value.end());
            while(s.getSize()>77){size_t split=77;while(split>30&&s[split]!=' '&&s[split]!='/')--split;if(split<=30)split=77;lines.push_back(s.substring(0,split));s=s.substring(split+(s[split]==' '?1:0));}lines.push_back(s);lines.emplace_back("");
        };
        if(const auto* r=current()) {
            line(r->at("title"));line(r->at("statement"));
            line("Portée : "+r->at("scope").get<std::string>());line("Conditions : "+r->at("conditions").get<std::string>());
            line("Compartiment : "+r->at("compartment").get<std::string>()+" | Stade : "+r->at("stage").get<std::string>());
            line("Limites : "+r->at("limitations").get<std::string>());
            line("Statut : référence ; n’active pas automatiquement le moteur.");
            if(r->at("quantitative_parameters").empty())line("Cinétique / seuils : non renseignés ; aucune valeur déduite.");
            for(const auto& m:r->at("quantitative_parameters")){line("Observation : "+std::to_string(m.at("value").get<double>())+" "+m.at("unit").get<std::string>()+" ("+m.at("qualifier").get<std::string>()+")");line(m.at("conditions"));}
            for(const auto& id:r->at("source_ids"))for(const auto& s:catalog.at("sources"))if(s.at("id")==id){line("Source : "+s.at("title").get<std::string>());line(s.at("url"));}
            if(r->at("category")=="lifecycle"&&catalog.contains("lifecycle_graph")){
                const auto& graph=catalog.at("lifecycle_graph");line(graph.at("scope"));
                auto label=[&](const std::string& id){for(const auto& stage:graph.at("stages"))if(stage.at("id")==id)return stage.at("label").get<std::string>();return id;};
                for(const auto& transition:graph.at("transitions")){
                    if(std::find(transition.at("rule_ids").begin(),transition.at("rule_ids").end(),r->at("id"))==transition.at("rule_ids").end())continue;
                    std::string from;for(const auto& stage:transition.at("from_stages")){if(!from.empty())from+=" + ";from+=label(stage.get<std::string>());}
                    line(from+" → "+label(transition.at("to_stage").get<std::string>()));
                    for(const auto& criterion:transition.at("required_observations"))line("Condition : "+criterion.get<std::string>());
                    if(transition.at("creates_new_subject").get<bool>())line("Nouveau sujet ; parents conservés dans le suivi.");
                }
            }
        }else line("Aucune règle correspondante. La recherche est littérale ; essayer un terme plus court ou un identifiant anglais.");
        scroll=std::min(scroll,std::max(0,static_cast<int>(lines.size())-25));
        for(size_t row=0;row<25&&static_cast<size_t>(scroll)+row<lines.size();++row)text(utf8(lines[static_cast<size_t>(scroll)+row]),462,150+row*20.f,13);
        text("Corpus partiel. Les associations ne constituent pas un programme complet de construction d’un organisme.",35,695,14,{233,190,134});
        text("L’ADN seul ne suffit pas ici à prédire la forme, les fonctions ou la viabilité d’un organisme réel.",35,723,14,{233,190,134});
    }
};
} // namespace evolution
