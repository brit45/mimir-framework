#pragma once
#include "study.hpp"
#include "sequence_editor.hpp"
#include <SFML/Graphics.hpp>
#include <SFML/Window/Clipboard.hpp>
namespace evolution {
enum class PrimaryAction { None, Fertilize, DirectObservation };
class PrimaryWorkbench {
    std::array<std::string,2> validated;
    std::array<std::optional<Genome>,2> genomes;
    std::array<std::string,2> problems;
    size_t activeEditor=0,modalEditor=0;bool selecting=false;
    std::string modalKind,path,error;
    sf::Clock caretClock;
    static std::string clipboard(){auto bytes=sf::Clipboard::getString().toUtf8();return {bytes.begin(),bytes.end()};}
    void refresh(){for(size_t i=0;i<2;++i)if(validated[i]!=editors[i].text||!genomes[i]){validated[i]=editors[i].text;try{genomes[i]=decode(editors[i].text);problems[i].clear();}catch(const std::exception& e){genomes[i].reset();problems[i]=e.what();}}}
    void load(){
        try{if(modalKind=="sequence")editors[modalEditor].replaceAll(readSequenceFile(path));
            else if(modalKind=="study"){plan=PrimaryStudy::fromJson(PrimaryStudy::readJson(path));editors[0].set(plan.egg);editors[1].set(plan.sperm);}
            else{auto data=PrimaryStudy::readJson(path);auto& program=modalEditor==0?plan.eggProgram:plan.spermProgram;
                if(modalKind=="annotations")program=GeneRegulation::fromJson(data);
                else{if(data.at("schema_version")!=1||!data.at("chromosomes").is_array())throw std::invalid_argument("Chromosomes : schema_version 1 et liste chromosomes requis.");
                    for(const auto& chromosome:data["chromosomes"])if(chromosome.contains("homologue"))throw std::invalid_argument("Chaque gamete contient une copie : fournir le second homologue dans l'autre editeur.");
                    auto genome=decode(editors[modalEditor].text);auto storage=std::shared_ptr<const std::string>(genome.sequence,&genome.dna());
                    DiploidGenome::fromSequence(storage,data["chromosomes"],data.value("species_tag",std::string()));program.chromosomeAnnotations=data["chromosomes"];program.speciesTag=data.value("species_tag",program.speciesTag);}}
            modalKind.clear();path.clear();error.clear();
        }catch(const std::exception& e){error=e.what();}
    }
    size_t at(int x,int y,size_t which) const {int base=which==0?150:320,row=std::clamp((y-base)/19,0,2),best=0;float distance=1e9;
        for(int col=0;col<=72;++col){float point=90+col*10.f+(col/3)*4.f,d=std::abs(x-point);if(d<distance){distance=d;best=col;}}
        return std::min(editors[which].text.size(),(editors[which].topRow+static_cast<size_t>(row))*72+best);
    }
public:
    PrimaryStudy plan;
    std::array<SequenceEditor,2> editors;
    bool open=true;
    PrimaryWorkbench(const PrimaryStudy& input):plan(input),editors{SequenceEditor(input.egg),SequenceEditor(input.sperm)}{editors[0].place(0);editors[1].place(0);}
    void initialize(World& world){plan.egg=editors[0].text;plan.sperm=editors[1].text;plan.initialize(world,plan.seed);error.clear();open=false;}
    void fail(const std::string& message){error=message;open=true;}
    PrimaryAction handle(const sf::Event& event){
        try{
            if(!modalKind.empty()){
                if(auto key=event.getIf<sf::Event::KeyPressed>()){
                    if(key->code==sf::Keyboard::Key::Escape){modalKind.clear();error.clear();}
                    else if(key->code==sf::Keyboard::Key::Enter)load();
                    else if(key->control&&key->code==sf::Keyboard::Key::A)path.clear();
                    else if(key->control&&key->code==sf::Keyboard::Key::V)path+=clipboard();
                    else if(key->code==sf::Keyboard::Key::Backspace&&!path.empty())path.pop_back();
                }
                if(auto typed=event.getIf<sf::Event::TextEntered>();typed&&typed->unicode>=32&&typed->unicode<127)path+=static_cast<char>(typed->unicode);
                if(auto click=event.getIf<sf::Event::MouseButtonPressed>();click&&click->button==sf::Mouse::Button::Left&&click->position.y>=575&&click->position.y<610){if(click->position.x>=800&&click->position.x<930)load();else if(click->position.x>=950)modalKind.clear();}
                return PrimaryAction::None;
            }
            auto& editor=editors[activeEditor];
            if(auto key=event.getIf<sf::Event::KeyPressed>()){
                if(key->control){if(key->code==sf::Keyboard::Key::A)editor.selectAll();
                    else if(key->code==sf::Keyboard::Key::V)editor.insert(clipboard());
                    else if(key->code==sf::Keyboard::Key::C||key->code==sf::Keyboard::Key::X){sf::Clipboard::setString(editor.selected()?editor.selection():editor.text);if(key->code==sf::Keyboard::Key::X)editor.erase(false);}
                    else if(key->code==sf::Keyboard::Key::Z)editor.undo();else if(key->code==sf::Keyboard::Key::Y)editor.redo();}
                if(key->code==sf::Keyboard::Key::Left)editor.move(key->control?-3:-1,key->shift);
                if(key->code==sf::Keyboard::Key::Right)editor.move(key->control?3:1,key->shift);
                if(key->code==sf::Keyboard::Key::Up)editor.move(-72,key->shift);if(key->code==sf::Keyboard::Key::Down)editor.move(72,key->shift);
                if(key->code==sf::Keyboard::Key::Home)editor.place(key->control?0:(editor.caret/72)*72,key->shift);
                if(key->code==sf::Keyboard::Key::End)editor.place(key->control?editor.text.size():std::min(editor.text.size(),(editor.caret/72+1)*72),key->shift);
                if(key->code==sf::Keyboard::Key::Backspace)editor.erase(true);if(key->code==sf::Keyboard::Key::Delete)editor.erase(false);
                if(key->code==sf::Keyboard::Key::Tab){activeEditor=1-activeEditor;selecting=false;}
            }
            if(auto typed=event.getIf<sf::Event::TextEntered>();typed&&typed->unicode>=32&&typed->unicode<127)editor.insert(std::string(1,static_cast<char>(typed->unicode)));
            if(auto release=event.getIf<sf::Event::MouseButtonReleased>();release&&release->button==sf::Mouse::Button::Left)selecting=false;
            if(auto move=event.getIf<sf::Event::MouseMoved>();move&&selecting)editor.place(at(move->position.x,move->position.y,activeEditor),true);
            if(auto wheel=event.getIf<sf::Event::MouseWheelScrolled>()){for(size_t i=0;i<2;++i){int base=i==0?150:320;if(wheel->position.y>=base&&wheel->position.y<base+65)editors[i].scroll(static_cast<int>(-wheel->delta*3));}}
            if(auto click=event.getIf<sf::Event::MouseButtonPressed>();click&&click->button==sf::Mouse::Button::Left){int x=click->position.x,y=click->position.y;
                for(size_t i=0;i<2;++i){int base=i==0?150:320;
                    if(x>=20&&x<920&&y>=base&&y<base+65){activeEditor=i;selecting=true;editors[i].place(at(x,y,i),sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LShift));caretClock.restart();}
                    if(x>=940&&y>=base&&y<base+98){activeEditor=modalEditor=i;int row=(y-base)/33;
                        if(row==0){if(x<1055)editors[i].insert(clipboard());else sf::Clipboard::setString(editors[i].selected()?editors[i].selection():editors[i].text);}
                        if(row==1){modalKind=x<1055?"sequence":"annotations";path.clear();error.clear();}
                        if(row==2){if(x<1055){modalKind="chromosomes";path.clear();error.clear();}else editors[i].clear();}}
                }
                if(y>=495&&y<527){if(x<290)plan.uterineSurface=true;else if(x<550)plan.uterineSurface=false;
                    else if(x>=600&&x<655)plan.temperature=std::max(0.f,plan.temperature-.5f);else if(x>=665&&x<720)plan.temperature=std::min(60.f,plan.temperature+.5f);
                    else if(x>=780&&x<835)plan.oxygen=std::max(0.f,plan.oxygen-.1f);else if(x>=845&&x<900)plan.oxygen=std::min(1.f,plan.oxygen+.1f);
                    else if(x>=945&&x<1000)plan.water=std::max(0.f,plan.water-.1f);else if(x>=1010&&x<1065)plan.water=std::min(1.f,plan.water+.1f);}
                if(y>=555&&y<587&&x<420)plan.allowRnaProjection=!plan.allowRnaProjection;
                if(y>=660&&y<705){if(x<420)return PrimaryAction::Fertilize;else if(x<680)return PrimaryAction::DirectObservation;else if(x<930){modalKind="study";path.clear();error.clear();}}
            }
        }catch(const std::exception& e){error=e.what();}
        return PrimaryAction::None;
    }
    void draw(sf::RenderWindow& window,const sf::Font& font){
        refresh();window.clear({12,20,31});
        auto rect=[&](float x,float y,float w,float h,sf::Color color){sf::RectangleShape r({w,h});r.setPosition({x,y});r.setFillColor(color);window.draw(r);};
        auto text=[&](const std::string& value,float x,float y,unsigned size=14,sf::Color color=sf::Color(207,219,233)){sf::Text label(font,value,size);label.setPosition({x,y});label.setFillColor(color);window.draw(label);};
        auto button=[&](const std::string& label,float x,float y,float width){rect(x,y,width,32,{39,57,75});text(label,x+9,y+6,14);};
        text("BIOSTUDIO MIMIR",20,18,27,{112,231,189});text("Phase primaire | Etude vivipare exploratoire",20,57,19);
        text("Deux entrees independantes. Les chromosomes et annotations sont fournis, pas deduits comme un genome complet.",20,87,14,{152,174,192});
        for(size_t i=0;i<2;++i){float base=i==0?150.f:320.f;auto& editor=editors[i];
            text(i==0?"OVULE / OVOCYTE II - copie maternelle":"SPERMATOZOIDE - copie paternelle",20,base-31,18,i==0?sf::Color(223,182,195):sf::Color(156,197,224));
            rect(20,base,900,65,activeEditor==i?sf::Color(29,48,63):sf::Color(23,37,51));
            for(size_t row=0;row<3;++row){size_t start=(editor.topRow+row)*72;if(start>editor.text.size())break;text(std::to_string(start+1),28,base+row*19+3,12,{114,146,162});
                for(size_t col=0;col<72&&start+col<editor.text.size();++col){size_t index=start+col;float x=90+col*10.f+(col/3)*4.f,y=base+row*19+3;
                    if(index>=editor.begin()&&index<editor.end())rect(x-1,y,11,18,{49,92,134});char c=editor.text[index];
                    auto color=c=='A'?sf::Color(118,224,158):c=='T'||c=='U'?sf::Color(245,178,122):c=='C'?sf::Color(120,191,245):c=='G'?sf::Color(225,184,242):sf::Color(255,95,95);text(std::string(1,c),x,y,14,color);}}
            if(activeEditor==i&&std::fmod(caretClock.getElapsedTime().asSeconds(),1.f)<.65f){size_t row=editor.caret/72;if(row>=editor.topRow&&row<editor.topRow+3){size_t col=editor.caret%72;rect(89+col*10.f+(col/3)*4.f,base+(row-editor.topRow)*19+3,1.5,18,{237,246,250});}}
            auto& config=i==0?plan.eggProgram:plan.spermProgram;
            std::string details=genomes[i]?(std::string(genomes[i]->rna?"ARN (projection explicite requise)":"ADN")+" | "+std::to_string(editor.text.size())+" bases | "+std::to_string(config.chromosomeAnnotations.empty()?1:config.chromosomeAnnotations.size())+" chromosome(s)/fragment(s) haploides | Curseur "+std::to_string(editor.caret+1)):problems[i];
            text(details,20,base+84,13,genomes[i]?sf::Color(161,184,201):sf::Color(255,137,137));
            button("Coller",940,base,115);button("Copier",1065,base,115);button("Importer",940,base+33,115);button("Annotations",1065,base+33,115);button("Chromos.",940,base+66,115);button("Effacer",1065,base+66,115);
        }
        text("MILIEU ET SURFACE D'OBSERVATION",20,447,16,{112,231,189});
        button(plan.uterineSurface?"Support uterin [actif]":"Support uterin",20,495,270);button(!plan.uterineSurface?"Culture [active]":"Culture",300,495,250);
        text("Temperature "+std::to_string(plan.temperature).substr(0,4)+" C",600,466);button("-",600,495,55);button("+",665,495,55);
        text("O2 "+std::to_string(plan.oxygen).substr(0,4),780,466);button("-",780,495,55);button("+",845,495,55);
        text("Eau "+std::to_string(plan.water).substr(0,4),945,466);button("-",945,495,55);button("+",1010,495,55);
        button(plan.allowRnaProjection?"Projection ARN -> ADN : autorisee":"Projection ARN -> ADN : desactivee",20,555,400);
        text("Support geometrie illustrative ; implantation et placenta non simules.",445,560,13,{161,184,201});
        text("La validation mesure la coherence du modele : divisions, chromosomes, bilan cellulaire et etat numerique.",20,612,14,{161,184,201});
        button("Feconder et observer les mitoses",20,660,400);button("Observation directe",445,660,230);button("Charger une etude",700,660,230);
        text(error.substr(0,145),20,718,13,{255,137,137});if(error.size()>145)text(error.substr(145,145),20,740,13,{255,137,137});
        if(!modalKind.empty()){rect(20,485,1160,145,{28,45,61});text("Charger "+modalKind+" | "+(modalEditor==0?"ovule":"spermatozoide"),35,495,17);
            rect(35,526,1130,35,{12,24,35});text(path.size()>130?"..."+path.substr(path.size()-130):path,45,534);button("Charger",800,575,130);button("Annuler",950,575,130);text("Chemin | Ctrl+V : coller | Ctrl+A : effacer | Entree : charger",35,578,13);}
    }
};
} // namespace evolution
