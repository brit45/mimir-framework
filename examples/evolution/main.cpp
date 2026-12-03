#include "scene3d.hpp"
#include "sequence_editor.hpp"
#include "knowledge_browser.hpp"
#include "tests/biology_tests.hpp"
#include "tests/lifecycle_tests.hpp"
#include "tests/genetics_tests.hpp"
#include "tests/reflection_tests.hpp"
#include "tests/assembly_tests.hpp"
#include "tests/chromosome_tests.hpp"
#include <SFML/Graphics.hpp>
#include <SFML/Window/Clipboard.hpp>
#include <fstream>
#include <filesystem>
#include <optional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include "FrameworkLog.hpp"

using namespace evolution;
static void require(bool ok,const char* message) { if(!ok)throw std::runtime_error(message); }
static void selfTest() {
    require(decode(" aug gcU UAA ").protein()=="MA","RNA translation");
    require(decode("CCCATGTTTTGGTAGGGG").protein()=="MFW","start/stop/frame");
    require(decode("CCCCCC").protein().empty(),"noncoding sequence");
    auto multi=decode("ATGGCTTAAATGTTTTAG");
    require(std::count_if(multi.regions().begin(),multi.regions().end(),[](const ReadingRegion& r){return !r.reverse && r.frame==0 && r.complete;})==2,"all ORFs after first stop");
    auto reverseOnly=decode("TTACAT");
    require(reverseOnly.protein().empty() && reverseOnly.hasCodingCandidate(),"reverse strand candidates");
    auto genomeBefore=decode("ATGGCTTAACCCCCC"),genomeAfter=decode("ATGGCTTAAGGGAAA");
    require(genomeBefore.protein()==genomeAfter.protein() && genomeBefore.positionFeatures!=genomeAfter.positionFeatures && genomeBefore.codons!=genomeAfter.codons,"whole sequence descriptors after stop");
    DevelopmentModel wholeModel;auto beforeShape=wholeModel(genomeBefore),afterShape=wholeModel(genomeAfter);
    require(beforeShape.morphology.length!=afterShape.morphology.length,"whole sequence affects native model");
    require(decode("ATGGCTA").protein()=="MA" && decode("ATGGCTA").trailing==1,"partial codon");
    for(const auto& bad: {"", "AT", "ATXG", "ATUG", ">one\nATG\n>two\nATG", "123"}) {
        bool rejected=false;try{decode(bad);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"invalid sequence accepted");
    }
    require(decode(std::string(12001,'A')).dna().size()==12001,"sequence beyond former limit");
    require(decode(">nom ignore\natg gct taa\n").dna()=="ATGGCTTAA","single FASTA normalization");
    SequenceEditor edit("ATGAAA");edit.place(3);edit.insert("cc");
    require(edit.text=="ATGCCAAA" && edit.caret==5,"insert at caret");
    edit.move(-2,true);require(edit.selection()=="CC","shift selection");edit.erase(false);
    require(edit.text=="ATGAAA","selection deletion");edit.undo();require(edit.text=="ATGCCAAA","undo");edit.redo();require(edit.text=="ATGAAA","redo");
    edit.selectAll();require(edit.text=="ATGAAA","select all must not clear");
    edit.insert(">sample\naug aac uaa\n");require(edit.text=="AUGAACUAA","FASTA paste replaces selection");
    const auto before=edit.text;bool atomic=false;
    try{edit.insert(">one\nATG\n>two\nATG");}catch(const std::invalid_argument&){atomic=true;}
    require(atomic && edit.text==before,"invalid FASTA leaves buffer intact");
    edit.clear();edit.undo();require(edit.text==before,"clear undo");
    edit.replaceAll(std::string(12000,'A'));edit.place(12000);atomic=false;
    edit.insert("G");
    require(edit.text.size()==12001,"editor beyond former limit without truncation");
    edit.place(0);require(edit.topRow==0,"cursor viewport");edit.place(12000);require(edit.topRow>0,"long sequence scrolling");
    auto mesh=organicSurface({{0,0,0},{12,0,0}});
    require(mesh.size()>100 && mesh.size()%3==0,"organic 3D mesh");
    bool front=false,back=false;
    for(const auto& v:mesh){require(std::isfinite(v.p.x+v.p.y+v.p.z) && std::abs(dot(v.n,v.n)-1)<1e-4f,"surface normals");front|=v.p.z>1;back|=v.p.z<-1;}
    require(front && back,"volumetric mesh");
    const std::vector<BodyEnvelopePart> envelopeParts={{{-10,0,0},{18,8,6}},{{12,0,0},{13,6,5}}};
    require(envelopeDistance({0,0,0},envelopeParts)<0 && envelopeDistance({0,30,0},envelopeParts)>0,"continuous anatomical envelope with exterior preserved");
    auto envelopeMesh=bodyEnvelope(envelopeParts,2.f);
    require(!envelopeMesh.empty() && bodyEnvelope({}).empty(),"body envelope requires occupied anatomical volumes");
    float envelopeLowZ=100,envelopeHighZ=-100;
    for(const auto& vertex:envelopeMesh){
        require(std::isfinite(vertex.p.x+vertex.p.y+vertex.p.z+vertex.n.x+vertex.n.y+vertex.n.z),"finite anatomical surface");
        require(std::abs(dot(vertex.n,vertex.n)-1)<1.e-4f,"anatomical unit normals");
        require(std::abs(envelopeDistance(vertex.p,envelopeParts))<.65f,"anatomical surface follows volume boundary");
        envelopeLowZ=std::min(envelopeLowZ,vertex.p.z);envelopeHighZ=std::max(envelopeHighZ,vertex.p.z);
    }
    require(envelopeLowZ< -5 && envelopeHighZ>5,"anatomical thickness is preserved");
    Camera3D camera;auto original=camera.project({20,0,0});camera.yaw+=1;
    auto rotated=camera.project({20,0,0});require(std::abs(original[0]-rotated[0])>1,"3D camera orbit");
    Expression expr;auto g=decode(defaultDNA);auto t=expr(g);
    const float output[4]={t.growth,t.adhesion,t.movement,t.efficiency};
    for(size_t o=0;o<4;++o) {
        float v=Expression::rules[o][8];
        for(size_t i=0;i<8;++i)v+=Expression::rules[o][i]*g.features[i];
        require(std::abs(output[o]-1/(1+std::exp(-v)))<1e-5f,"Mimir graph parity");
    }
    World a,b;a.reset(defaultDNA);b.reset(defaultDNA);
    require(a.cells.size()==1 && a.cells[0].id==1 && a.cells[0].parent==0 && a.cells[0].genome.dna()==g.dna(),"founding ovule sequence");
    a.mutation=b.mutation=0;
    for(int i=0;i<1400;++i){a.step(.05f);b.step(.05f);}
    require(a.births>3 && a.cells.size()>4,"multiple generations");
    require(a.cells.size()==a.births+1 && a.deaths==0,"two daughters replace each mother");
    require(std::none_of(a.cells.begin(),a.cells.end(),[](const Cell& c){return c.id==1;}),"ovule replaced by daughters");
    require(a.cells.size()==b.cells.size(),"deterministic count");
    for(size_t i=0;i<a.cells.size();++i) {
        require(a.cells[i].genome.dna()==g.dna(),"faithful inheritance");
        require(a.cells[i].x==b.cells[i].x && a.cells[i].y==b.cells[i].y && a.cells[i].z==b.cells[i].z,"deterministic motion");
    }
    for(int i=0;i<2600;++i)a.step(.05f);
    require(a.mature(),"organism did not mature under automatic supply");
    require(std::any_of(a.cells.begin(),a.cells.end(),[](const Cell& c){return c.z>10;}) && std::any_of(a.cells.begin(),a.cells.end(),[](const Cell& c){return c.z<-10;}),"volumetric development");
    require(a.digestion>.4f,"functional digestive tissue during growth");
    require(a.circulation>.4f && a.respiration>.4f && a.skeletalSupport>.4f,"functional organs during post-embryonic growth");
    const auto adultTime=a.time;const auto adultBody=a.body.size();
    for(int i=0;i<100;++i)a.step(.05f);
    require(a.time>adultTime && a.body.size()>=adultBody && a.cells.size()<=a.effectiveCellBudget(),"post-embryonic simulation continues within resource budget");
    require(std::abs(a.neuralSignal)>0 && std::abs(a.contraction)>0,"neural muscle coupling");
    std::array<int,tissueCount> tissues{};
    for(const auto& c:a.cells){++tissues[static_cast<size_t>(c.tissue)];require(c.energy>.3f,"automatic energy supply");}
    for(size_t i=1;i<=static_cast<size_t>(Tissue::Pulmonary);++i)require(tissues[i]>0,"missing differentiated tissue");
    require(a.environment.water>.9f && a.environment.food>.9f && a.environment.nutrients>.9f,"automatic replenishment");
    require(a.environment.light>.6f && std::abs(a.environment.temperature-37)<.01f,"light and heat supply");
    World stress;stress.reset(defaultDNA);stress.environment.water=0;stress.environment.food=0;
    for(int i=0;i<100;++i)stress.step(.05f);
    require(stress.environment.water>.95f && stress.environment.food>.95f && stress.deaths==0,"automatic recovery");
    World cold;cold.reset(defaultDNA);cold.environment.automatic=false;cold.environment.temperature=0;
    for(int i=0;i<100;++i)cold.step(.05f);
    require(cold.cells.empty(),"temperature affects survival");
    World dry;dry.reset(defaultDNA);dry.environment.automatic=false;dry.environment.water=0;
    for(int i=0;i<100;++i)dry.step(.05f);
    require(dry.cells.empty(),"water affects survival");
    World alternate;alternate.reset("ATGGCTGCTGGTTAA");
    require(alternate.body.size()!=a.body.size() || alternate.appendagePairs!=a.appendagePairs,"sequence affects body plan");
    a.mutation=1;auto child=a.daughter(a.cells[0]);
    require(child.genome.dna().size()==g.dna().size(),"mutation length");
    for(size_t i=0;i<g.dna().size();++i)require(child.genome.dna()[i]!=g.dna()[i],"substitution");
    require(child.parent==a.cells[0].id && child.generation==a.cells[0].generation+1,"lineage");
    World empty;empty.reset("CCCCCC");for(int i=0;i<400;++i)empty.step(.05f);
    require(empty.births==0,"noncoding genome divided");
    a.environment.automatic=false;a.environment.food=0;for(int i=0;i<200;++i)a.step(.05f);
    require(a.cells.empty() && a.deaths>0,"starvation");
    DevelopmentModel program;
    auto mouseShape=program(decode(exampleSequence(Organism::Mouse))).morphology,catShape=program(decode(exampleSequence(Organism::Cat))).morphology;
    require(std::abs(mouseShape.length-catShape.length)>.05f,"genetic organizer controls native Mimir morphology");
    auto changedShape=program(decode("ATGAAAAAAAAAAAATAA")).morphology;
    require(std::abs(mouseShape.length-changedShape.length)>1e-4f,"sequence-conditioned morphology");
    for(size_t profile=1;profile<=static_cast<size_t>(Organism::Jellyfish);++profile) {
        const auto kind=static_cast<Organism>(profile);World specimen;specimen.reset(exampleSequence(kind));
        require(specimen.kind==kind,"sequence-only native Mimir decoding");
        require(specimen.cells.size()==1 && specimen.cells[0].parent==0,"animal starts from founding egg");
        for(int i=0;i<4400;++i)specimen.step(.05f);
        require(specimen.mature() && specimen.hasVitalSigns() && specimen.deaths==specimen.naturalTurnovers,"profile development failed");
        size_t boneCount=0,gills=0,lungs=0;
        for(const auto& c:specimen.cells){boneCount+=c.tissue==Tissue::Bone;gills+=c.tissue==Tissue::Gill;lungs+=c.tissue==Tissue::Pulmonary;require(c.genome.dna()==specimen.foundingGenome.dna(),"profile genome inheritance");}
        require(vertebrate(kind)?boneCount>0:boneCount==0,"vertebrate/invertebrate skeleton distinction");
        if(kind==Organism::Mouse || kind==Organism::Cat || kind==Organism::Dolphin)require(lungs>0 && specimen.respiration>.99f,"mammal pulmonary anatomy");
        if(kind==Organism::Loach)require(gills>0 && lungs==0,"fish branchial anatomy");
        if(kind==Organism::Jellyfish)require(lungs==0 && specimen.circulation==0,"jellyfish has no vertebrate organs");
        std::cout<<"PROFILE_OK "<<organismKey(kind)<<" cells="<<specimen.cells.size()<<" bones="<<boneCount<<"\n";
    }
    World bacteria;bacteria.reset(exampleSequence(Organism::Bacterium));
    require(bacteria.cells[0].tissue==Tissue::Microbial,"bacterium is not an egg");
    for(int i=0;i<1800;++i)bacteria.step(.05f);
    require(bacteria.cells.size()<=64 && bacteria.births>=63 && bacteria.cells.size()==1+bacteria.births-bacteria.releasedCells-bacteria.deaths,"binary fission population");
    for(const auto& c:bacteria.cells)require(c.tissue==Tissue::Microbial && c.genome.dna()==bacteria.foundingGenome.dna(),"no bacterial organs");
    World virus;auto viralRNA=exampleSequence(Organism::Virus);std::replace(viralRNA.begin(),viralRNA.end(),'T','U');virus.reset(viralRNA);virus.hostAvailable=false;
    for(int i=0;i<1200;++i)virus.step(.05f);
    require(virus.cells.empty() && virus.particles.size()==1 && virus.births==0,"virus cannot replicate without host");
    virus.hostAvailable=true;
    for(int i=0;i<1200;++i)virus.step(.05f);
    require(virus.particles.size()==65 && virus.hostsRemaining==0 && virus.cells.empty(),"host-dependent viral assembly");
    for(const auto& p:virus.particles)require(p.genome.dna()==virus.foundingGenome.dna() && p.genome.rna,"viral genome inheritance");
    for(size_t p=0;p<organismCount;++p) {
        auto kind=static_cast<Organism>(p);auto dna=exampleSequence(kind);auto rna=dna;std::replace(rna.begin(),rna.end(),'T','U');
        World left,right;left.reset(dna);right.kind=Organism::Virus;right.reset(">misleading_cat_filename\n"+rna);
        require(left.kind==kind && right.kind==kind,"only normalized sequence selects anatomy");
        require(left.body.size()==right.body.size() && left.morphology.length==right.morphology.length,"ADN ARN equivalent morphology");
        for(int i=0;i<260;++i){left.step(.05f);right.step(.05f);}
        require(left.entityCount()==right.entityCount(),"sequence-only deterministic development");
        for(size_t i=0;i<left.cells.size();++i)require(left.cells[i].x==right.cells[i].x && left.cells[i].z==right.cells[i].z,"genome-derived RNG");
    }
    require(program(decode("ATGTTTTAA")).kind==Organism::Generic,"unknown organizer generic fallback");
    chromosomeTests();
    assemblyTests();
    reflectionTests();
    geneticsTests();
    biologyTests();
    lifecycleTests();
    std::cout<<"EVOLUTION_OK translation, validation, Mimir parity, inheritance, mutations, generations, determinism, ovule, morphogenesis, differentiated tissues, skeleton, organ functions, 3D mesh, camera, automatic environment, sequence-only generation, FASTA, editor, profiles, fission, host-dependent virus, starvation\n";
}
static std::string number(float n,int precision=2){std::ostringstream s;s<<std::fixed<<std::setprecision(precision)<<n;return s.str();}
static nlohmann::json readChromosomes(const std::string& path){
    std::ifstream input(path);if(!input)throw std::runtime_error("Fichier de chromosomes illisible : "+path);
    nlohmann::json config;input>>config;
    if(config.at("schema_version")!=1||!config.at("chromosomes").is_array())throw std::invalid_argument("Chromosomes : schema_version 1 et liste chromosomes requis.");
    return config;
}
static void applyChromosomes(GeneRegulation& regulation,const nlohmann::json& config){
    if(config.is_null())return;
    regulation.chromosomeAnnotations=config.at("chromosomes");
    regulation.speciesTag=config.value("species_tag",regulation.speciesTag);
}
static void knowledgeGui(const std::string& fontPath,int frames,const std::string& screenshot) {
    sf::Font font;if(!font.openFromFile(fontPath))throw std::runtime_error("Police introuvable : utiliser --font chemin.ttf");
    sf::RenderWindow window(sf::VideoMode({1200,800}),"Mimir | Atelier du vivant | Base biologique",sf::Style::Titlebar|sf::Style::Close);
    window.setFramerateLimit(60);
    KnowledgeBrowser browser(std::filesystem::path(MIMIR_EVOLUTION_DATA_DIR)/"knowledge/biology_rules.json");browser.open=true;
    int rendered=0;
    while(window.isOpen()&&browser.open) {
        while(auto event=window.pollEvent()){if(event->is<sf::Event::Closed>())window.close();else browser.event(*event);}
        if(!window.isOpen())break;
        window.clear({12,20,31});browser.draw(window,font);window.display();
        if(frames>0&&++rendered>=frames) {
            if(!screenshot.empty()){sf::Texture texture(window.getSize());texture.update(window);if(!texture.copyToImage().saveToFile(screenshot))throw std::runtime_error("Capture impossible.");}
            window.close();
        }
    }
}
static void configureReasoner(CellAssemblyReasoner& reasoner,const std::string& mode,const std::string& input) {
    if(!input.empty())reasoner.load(input);
    reasoner.neuralRanking=mode!="rules";reasoner.learningEnabled=mode=="adaptive";
}
static void gui(const std::string& initial,const std::string& fontPath,int frames,const std::string& screenshot,float warmup,View3D initialView,float yaw,bool hostAvailable,int initialPanel,const std::string& reasonerOut,const std::string& geneticConfig,const std::string& proteins,const nlohmann::json& chromosomes,const std::string& mateFile,const std::string& mateConfig,const LifeCourseConfig& lifeConfig,const std::string& reasonerIn,const std::string& decisionMode) {
    sf::Font font;if(!font.openFromFile(fontPath))throw std::runtime_error("Police introuvable : utiliser --font chemin.ttf");
    auto subject=std::make_unique<World>();subject->lifeCourse.config=lifeConfig;subject->proteinReferenceFile=proteins;if(!geneticConfig.empty())subject->regulation=GeneRegulation::load(geneticConfig);applyChromosomes(subject->regulation,chromosomes);subject->reset(initial);configureReasoner(subject->reasoner,decisionMode,reasonerIn);subject->hostAvailable=hostAvailable;
    std::vector<std::pair<uint64_t,std::unique_ptr<World>>> retainedSubjects;
    uint64_t subjectId=1,nextSubjectId=3;
    nlohmann::json offspringRecords=nlohmann::json::array();
    std::unique_ptr<World> partner;
    if(!mateFile.empty()){partner=std::make_unique<World>();partner->lifeCourse.config=lifeConfig;if(!mateConfig.empty())partner->regulation=GeneRegulation::load(mateConfig);partner->reset(readSequenceFile(mateFile));configureReasoner(partner->reasoner,decisionMode,reasonerIn);}
    for(int i=0;i<static_cast<int>(warmup*40);++i){subject->step(.025f);if(partner&&partner->running())partner->step(.025f);}
    KnowledgeBrowser knowledge(std::filesystem::path(MIMIR_EVOLUTION_DATA_DIR)/"knowledge/biology_rules.json");
    std::optional<Zygote> pendingZygote;
    sf::ContextSettings settings;settings.depthBits=24;settings.antiAliasingLevel=4;
    settings.majorVersion=2;settings.minorVersion=1;
    sf::RenderWindow window(sf::VideoMode({1200,800}),"Mimir | Atelier du vivant 3D",sf::Style::Titlebar|sf::Style::Close,sf::State::Windowed,settings);
    window.setTitle(std::string("Mimir | Atelier du vivant 3D | ")+organismName(subject->kind)+" | "+std::to_string(subject->foundingGenome.dna().size())+" bases"+(subject->sexuality.genome?" | 2n="+std::to_string(subject->sexuality.genome->chromosomeCount()):""));
    Scene3D scene;Camera3D camera;camera.yaw=yaw;if(subject->kind==Organism::Human)camera.zoom=1.05f;if(initialView==View3D::Cells)camera.zoom=subject->kind==Organism::Bacterium?2.6f:3.2f;View3D mode=initialView;
    auto frameView=[&](){
        camera.target={};camera.zoom=subject->kind==Organism::Human?1.05f:1.8f;
        if(mode==View3D::Cells)camera.zoom=subject->kind==Organism::Bacterium?2.6f:3.2f;
        if(subject->kind==Organism::Human && mode==View3D::Reproductive){camera.target={0,-28,10};camera.zoom=4;}
        if(subject->kind==Organism::Human && mode==View3D::Integument){
            auto head=std::find_if(subject->anatomy.begin(),subject->anatomy.end(),[](const AnatomyPart& p){return p.role==PartRole::Head;});
            if(head!=subject->anatomy.end())camera.target={head->x,-head->y,head->z};
            camera.zoom=3.2f;
        }
    };
    frameView();
    bool orbit=false;sf::Vector2i previousMouse;
    window.setFramerateLimit(60);
    bool editing=false,paused=false,selecting=false,pathDialog=false,chromosomeDialog=false;
    nlohmann::json pendingChromosomes;
    int speed=1,rendered=0,sidebarTab=initialPanel,organScroll=0,chromosomeScroll=0;size_t inspectedOrgan=0;uint64_t selected=1;
    SequenceEditor editor(initial);editor.place(0);
    std::string error,filePath,modalError,lastValidated;
    bool valid=false;Genome draft;DevelopmentModel previewModel;Organism draftKind=subject->kind;
    sf::Clock clock,caretClock;float accumulator=0;LifeState titleState=subject->lifeState;
    auto clipboard=[](){auto utf8=sf::Clipboard::getString().toUtf8();return std::string(utf8.begin(),utf8.end());};
    auto copy=[](const std::string& value){sf::Clipboard::setString(sf::String(value));};
    auto validate=[&](){
        if(lastValidated==editor.text && !lastValidated.empty())return;
        lastValidated=editor.text;
        try{draft=decode(editor.text);draftKind=previewModel(draft,humanReferenceSpeciesTag(subject->regulation.speciesTag)?std::optional<Organism>(Organism::Human):std::nullopt).kind;valid=true;error.clear();}
        catch(const std::exception& e){valid=false;error=e.what();}
    };
    auto reset=[&](){auto oldRegulation=subject->regulation;try{applyChromosomes(subject->regulation,pendingChromosomes);subject->reset(editor.text);configureReasoner(subject->reasoner,decisionMode,reasonerIn);retainedSubjects.clear();offspringRecords=nlohmann::json::array();subjectId=1;nextSubjectId=3;pendingZygote.reset();pendingChromosomes=nullptr;chromosomeScroll=0;subject->hostAvailable=hostAvailable;window.setTitle(std::string("Mimir | Atelier du vivant 3D | ")+organismName(subject->kind)+" | "+std::to_string(subject->foundingGenome.dna().size())+" bases"+(subject->sexuality.genome?" | 2n="+std::to_string(subject->sexuality.genome->chromosomeCount()):""));selected=1;error.clear();editing=false;accumulator=0;titleState=LifeState::Running;}catch(const std::exception& e){subject->regulation=std::move(oldRegulation);error=e.what();editing=true;}};
    auto load=[&](){try{
        if(chromosomeDialog){auto candidate=readChromosomes(filePath);auto genome=decode(editor.text);auto storage=std::shared_ptr<const std::string>(genome.sequence,&genome.dna());
            DiploidGenome::fromSequence(storage,candidate.at("chromosomes"),candidate.value("species_tag",std::string("game")));pendingChromosomes=std::move(candidate);}
        else editor.replaceAll(readSequenceFile(filePath));
        pathDialog=false;editing=true;modalError.clear();
    }catch(const std::exception& e){modalError=e.what();}};
    auto atPosition=[&](int x,int y){
        int row=std::clamp((y-68)/19,0,2),best=0;float distance=1e9f;
        for(int c=0;c<=72;++c){float px=90+c*10.f+(c/3)*4.f;float d=std::abs(px-x);if(d<distance){best=c;distance=d;}}
        return std::min(editor.text.size(),(editor.topRow+static_cast<size_t>(row))*72+static_cast<size_t>(best));
    };
    auto rect=[&](float x,float y,float w,float h,sf::Color color){sf::RectangleShape r({w,h});r.setPosition({x,y});r.setFillColor(color);window.draw(r);};
    auto text=[&](const std::string& s,float x,float y,unsigned size=16,sf::Color color=sf::Color(207,219,233)){
        sf::Text t(font,s,size);t.setPosition({x,y});t.setFillColor(color);window.draw(t);
    };
    auto button=[&](const char* label,float x,float y,float width){rect(x,y,width,32,{39,57,75});text(label,x+10,y+5,15);};
    while(window.isOpen()) {
        while(auto event=window.pollEvent()) {
            if(event->is<sf::Event::Closed>())window.close();
            if(knowledge.open){knowledge.event(*event);clock.restart();accumulator=0;continue;}
            if(auto click=event->getIf<sf::Event::MouseButtonPressed>();click&&click->button==sf::Mouse::Button::Left&&click->position.x>=1050&&click->position.x<1180&&click->position.y>=15&&click->position.y<47){knowledge.open=true;editing=false;selecting=false;accumulator=0;continue;}
            if(pathDialog) {
                if(auto key=event->getIf<sf::Event::KeyPressed>()) {
                    if(key->code==sf::Keyboard::Key::Escape)pathDialog=false;
                    if(key->code==sf::Keyboard::Key::Enter)load();
                    if(key->control && key->code==sf::Keyboard::Key::A)filePath.clear();
                    if(key->control && key->code==sf::Keyboard::Key::V)filePath+=clipboard();
                    if(key->code==sf::Keyboard::Key::Backspace && !filePath.empty()){
                        do {auto c=static_cast<unsigned char>(filePath.back());filePath.pop_back();if((c&0xc0)!=0x80)break;}while(!filePath.empty());
                    }
                }
                if(auto typed=event->getIf<sf::Event::TextEntered>();typed && typed->unicode>=32 && typed->unicode!=127 && !sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LControl) && !sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RControl)){
                    sf::String character(typed->unicode);auto bytes=character.toUtf8();if(filePath.size()<4096)filePath.append(bytes.begin(),bytes.end());
                }
                if(auto m=event->getIf<sf::Event::MouseButtonPressed>();m && m->button==sf::Mouse::Button::Left && m->position.y>=345 && m->position.y<377){
                    if(chromosomeDialog&&m->position.x>=600&&m->position.x<780){pendingChromosomes={{"schema_version",1},{"chromosomes",nlohmann::json::array()}};pathDialog=false;editing=true;}
                    if(m->position.x>=800 && m->position.x<900)load();
                    if(m->position.x>=910 && m->position.x<1020)pathDialog=false;
                }
                continue;
            }
            if(auto wheel=event->getIf<sf::Event::MouseWheelScrolled>()) {
                if(wheel->position.x>=20 && wheel->position.x<920 && wheel->position.y>=65 && wheel->position.y<130)editor.scroll(static_cast<int>(-wheel->delta*3));
                else if(wheel->position.x>=740&&wheel->position.y>=370&&sidebarTab==6)chromosomeScroll=std::clamp(chromosomeScroll-static_cast<int>(wheel->delta*3),0,std::max(0,static_cast<int>(subject->sexuality.genome?subject->sexuality.genome->pairs.size():0)-9));
                else if(wheel->position.x>=740 && wheel->position.y>=370 && sidebarTab==1)organScroll=std::clamp(organScroll-static_cast<int>(wheel->delta*3),0,std::max(0,static_cast<int>(subject->physiology.organs.size())-12));
                else if(wheel->position.x<720 && wheel->position.y>=215 && wheel->position.y<680){
                    if(mode==View3D::Cells&&(sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LShift)||sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RShift)))camera.focus=std::clamp(camera.focus+wheel->delta*5.f,-160.f,160.f);
                    else camera.zoom=std::clamp(camera.zoom+wheel->delta*.2f,.7f,4.f);
                }
            }
            if(auto m=event->getIf<sf::Event::MouseButtonPressed>();m && m->button==sf::Mouse::Button::Right && m->position.x>=20 && m->position.x<720 && m->position.y>=215 && m->position.y<680){orbit=true;previousMouse=m->position;}
            if(auto m=event->getIf<sf::Event::MouseButtonReleased>()){
                if(m->button==sf::Mouse::Button::Right)orbit=false;
                if(m->button==sf::Mouse::Button::Left)selecting=false;
            }
            if(event->is<sf::Event::FocusLost>()){orbit=false;selecting=false;}
            if(auto m=event->getIf<sf::Event::MouseMoved>()){
                if(orbit){camera.yaw+=(m->position.x-previousMouse.x)*.008f;camera.pitch=std::clamp(camera.pitch+(m->position.y-previousMouse.y)*.008f,-1.4f,1.4f);previousMouse=m->position;}
                if(selecting){if(m->position.y<65)editor.scroll(-1);if(m->position.y>=130)editor.scroll(1);editor.place(atPosition(m->position.x,m->position.y),true);}
            }
            if(auto key=event->getIf<sf::Event::KeyPressed>()) {
                if(key->code==sf::Keyboard::Key::Escape){editing=false;selecting=false;}
                if(editing) {
                    caretClock.restart();
                    try {
                        if(key->control) {
                            if(key->code==sf::Keyboard::Key::A)editor.selectAll();
                            if(key->code==sf::Keyboard::Key::C)copy(editor.selected()?editor.selection():editor.text);
                            if(key->code==sf::Keyboard::Key::X && editor.selected()){copy(editor.selection());editor.erase(false);}
                            if(key->code==sf::Keyboard::Key::V)editor.insert(clipboard());
                            if(key->code==sf::Keyboard::Key::Z){if(key->shift)editor.redo();else editor.undo();}
                            if(key->code==sf::Keyboard::Key::Y)editor.redo();
                        }
                        if(key->code==sf::Keyboard::Key::Left)editor.move(key->control?-3:-1,key->shift);
                        if(key->code==sf::Keyboard::Key::Right)editor.move(key->control?3:1,key->shift);
                        if(key->code==sf::Keyboard::Key::Up)editor.move(-72,key->shift);
                        if(key->code==sf::Keyboard::Key::Down)editor.move(72,key->shift);
                        if(key->code==sf::Keyboard::Key::PageUp)editor.move(-216,key->shift);
                        if(key->code==sf::Keyboard::Key::PageDown)editor.move(216,key->shift);
                        if(key->code==sf::Keyboard::Key::Home)editor.place(key->control?0:(editor.caret/72)*72,key->shift);
                        if(key->code==sf::Keyboard::Key::End)editor.place(key->control?editor.text.size():std::min(editor.text.size(),(editor.caret/72+1)*72),key->shift);
                        if(key->code==sf::Keyboard::Key::Backspace)editor.erase(true);
                        if(key->code==sf::Keyboard::Key::Delete)editor.erase(false);
                        if(key->code==sf::Keyboard::Key::Enter)reset();
                    }catch(const std::exception& e){error=e.what();}
                } else {
                    auto oldView=mode;
                    if(key->code==sf::Keyboard::Key::Space)paused=!paused;
                    if(key->code==sf::Keyboard::Key::Num1)mode=View3D::Anatomy;
                    if(key->code==sf::Keyboard::Key::Num2)mode=View3D::Skeleton;
                    if(key->code==sf::Keyboard::Key::Num3)mode=View3D::Cells;
                    if(key->code==sf::Keyboard::Key::Num4)mode=View3D::Surface;
                    if(key->code==sf::Keyboard::Key::Num5)mode=View3D::Nervous;
                    if(key->code==sf::Keyboard::Key::Num6)mode=View3D::Fluids;
                    if(key->code==sf::Keyboard::Key::Num7)mode=View3D::Fibres;
                    if(key->code==sf::Keyboard::Key::Num8)mode=View3D::Reproductive;
                    if(key->code==sf::Keyboard::Key::Num9)mode=View3D::Integument;
                    if(mode!=oldView)frameView();
                    if(key->code==sf::Keyboard::Key::R){camera=Camera3D{};frameView();}
                    if(key->code==sf::Keyboard::Key::H && subject->kind==Organism::Virus){hostAvailable=!hostAvailable;subject->hostAvailable=hostAvailable;}
                }
            }
            if(auto typed=event->getIf<sf::Event::TextEntered>();typed && editing && typed->unicode>=32 && typed->unicode<127 && !sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LControl) && !sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RControl)){
                try{editor.insert(std::string(1,static_cast<char>(typed->unicode)));}catch(const std::exception& e){error=e.what();}
            }
            if(auto m=event->getIf<sf::Event::MouseButtonPressed>();m && m->button==sf::Mouse::Button::Left) {
                int x=m->position.x,y=m->position.y;
                try {
                    if(x>=20 && x<920 && y>=65 && y<130){editing=true;selecting=true;editor.place(atPosition(x,y),sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LShift)||sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RShift));caretClock.restart();}
                    else if(y>=65 && y<97 && x>=940 && x<1055){editor.insert(clipboard());editing=true;}
                    else if(y>=65 && y<97 && x>=1065){copy(editor.selected()?editor.selection():editor.text);}
                    else if(y>=98 && y<130 && x>=940 && x<1055){chromosomeDialog=false;pathDialog=true;modalError.clear();}
                    else if(y>=98 && y<130 && x>=1065){editor.clear();editing=true;}
                    else if(sidebarTab==1 && x>=750 && x<1180 && y>=400 && y<676){inspectedOrgan=static_cast<size_t>(organScroll+(y-400)/23);editing=false;
                        if(inspectedOrgan<subject->physiology.organs.size()){auto id=subject->physiology.organs[inspectedOrgan].id;auto found=std::find_if(subject->cells.begin(),subject->cells.end(),[&](const Cell& c){return c.organ==id;});if(found!=subject->cells.end())selected=found->id;}}
                    else if(sidebarTab==1 && x>=760 && x<980 && y>=680 && y<714){editing=false;if(inspectedOrgan<subject->physiology.organs.size()){
                        auto id=subject->physiology.organs[inspectedOrgan].id;auto found=std::find_if(subject->cells.begin(),subject->cells.end(),[&](const Cell& c){return c.organ==id;});if(found!=subject->cells.end())found->damage=1;}}
                    else if(sidebarTab==7&&x>=990&&x<1165&&y>=680&&y<714&&!retainedSubjects.empty()){
                        std::swap(subject,retainedSubjects.back().second);std::swap(subjectId,retainedSubjects.back().first);
                        editor.replaceAll(subject->foundingGenome.dna());selected=1;editing=false;titleState=subject->lifeState;
                        window.setTitle("Mimir | Atelier du vivant 3D | Sujet "+std::to_string(subjectId));
                    }
                    else if(sidebarTab==8&&x>=760&&x<970&&y>=692&&y<724){sidebarTab=9;editing=false;}
                    else if(x>=1000&&x<1165&&y>=218&&y<252){sidebarTab=8;editing=false;}
                    else if(x>=385&&x<535&&y>=220&&y<252){sidebarTab=7;editing=false;}
                    else if((x>=550&&x<705&&y>=220&&y<252)||(sidebarTab==6&&x>=760&&x<980&&y>=690&&y<721)){chromosomeDialog=true;pathDialog=true;modalError.clear();filePath.clear();}
                    else if(sidebarTab==5&&x>=990&&x<1165&&y>=680&&y<714){
                        if(pendingZygote){
                            auto child=std::make_unique<World>();child->lifeCourse.config=lifeConfig;child->regulation=subject->regulation;child->startZygote(*pendingZygote);configureReasoner(child->reasoner,decisionMode,reasonerIn);
                            offspringRecords.push_back({{"parent_subject",subjectId},{"other_parent_subject",2},{"mother_subject",pendingZygote->mother==subject->sexuality.parentId?subjectId:uint64_t(2)},{"offspring_subject",nextSubjectId},{"time",subject->time}});
                            retainedSubjects.emplace_back(subjectId,std::move(subject));subject=std::move(child);subjectId=nextSubjectId++;
                            editor.replaceAll(subject->foundingGenome.dna());pendingZygote.reset();selected=1;editing=false;accumulator=0;titleState=subject->lifeState;window.setTitle("Mimir | Atelier du vivant 3D | Zygote diploide");}
                        else{if((subject->lifeCourse.active&&!subject->lifeCourse.canReproduce)||(partner&&partner->lifeCourse.active&&!partner->lifeCourse.canReproduce))throw std::invalid_argument("Les deux sujets doivent conserver une fonction reproductive disponible.");if(!partner)throw std::invalid_argument("Ajouter un second parent avec --mate fichier.fasta et --mate-config annotations.json.");pendingZygote=subject->sexuality.mateWith(partner->sexuality);}
                    }
                    else if(sidebarTab==5&&x>=760&&x<980&&y>=680&&y<714){editing=false;if(auto* vessel=subject->physiology.find(OrganId::Vessels))vessel->damage=.8f;}
                    else if(x>=750 && x<1180 && y>=727 && y<758){sidebarTab=std::clamp((x-750)/61,0,6);editing=false;}
                    else if(y>=135 && y<167) {
                        editing=false;
                        if(x>=20 && x<160)reset();
                        else if(x>=170 && x<285)paused=!paused;
                        else if(x>=295 && x<410)speed=speed==1?4:speed==4?16:1;
                        else if(x>=580 && x<730){subject->stopGeneration();if(partner)partner->stopGeneration();for(auto& retained:retainedSubjects)retained.second->stopGeneration();}
                        else if(x>=420 && x<570)subject->mutation=subject->mutation==0?.002f:subject->mutation<.01f?.02f:0;
                        else if(x>=880 && x<1180){mode=static_cast<View3D>((static_cast<int>(mode)+1)%view3DCount);frameView();}
                    }else {editing=false;if(x>=20 && x<720 && y>=215 && y<680){auto id=scene.pick((*subject),camera,mode,static_cast<float>(x),static_cast<float>(y));if(id)selected=id;}}
                }catch(const std::exception& e){error=e.what();}
            }
        }
        if(!window.isOpen()) break;
        float elapsed=std::min(.1f,clock.restart().asSeconds());
        bool anyRunning=subject->running()||(partner&&partner->running());for(const auto& retained:retainedSubjects)anyRunning|=retained.second->running();
        if(!paused && !editing && !pathDialog && !knowledge.open && anyRunning)accumulator+=elapsed*speed;
        if(!anyRunning)accumulator=0;
        auto findSubject=[&](uint64_t id)->World*{if(id==subjectId)return subject.get();if(id==2)return partner.get();for(auto& retained:retainedSubjects)if(retained.first==id)return retained.second.get();return nullptr;};
        auto maternalCoupling=[&](){for(const auto& relation:offspringRecords){auto* child=findSubject(relation.at("offspring_subject").get<uint64_t>());auto* mother=findSubject(relation.at("mother_subject").get<uint64_t>());
            if(child&&mother&&child->lifeCourse.active&&!child->lifeCourse.born)child->lifeCourse.maternalSupport=mother->hasVitalSigns()?mother->vitality*mother->physiology.delivery():0;
        }};
        while(accumulator>=.025f){maternalCoupling();subject->step(.025f);if(partner&&partner->running())partner->step(.025f);for(auto& retained:retainedSubjects)if(retained.second->running())retained.second->step(.025f);accumulator-=.025f;}
        if(titleState!=subject->lifeState){titleState=subject->lifeState;window.setTitle(std::string("Mimir | Atelier du vivant 3D | ")+organismName(subject->kind)+" | "+std::to_string(subject->foundingGenome.dna().size())+" bases | "+(subject->lifeState==LifeState::UserStopped?"arrete":"signes vitaux absents"));}
        window.clear({12,20,31});
        text("ATELIER DU VIVANT",20,16,26,{112,231,189});
        validate();
        text(subject->kind==Organism::Human?"Humain | Atlas anatomique BodyParts3D":std::string("Depuis le genome : ")+organismName(subject->kind)+" | Regles de jeu Mimir",370,25,17);
        text("SEQUENCE ADN / ARN | Clic : curseur | Maj : selection | Ctrl+A/C/X/V | Ctrl+Z/Y | Entree : generer",20,46,13);
        rect(20,65,900,65,editing?sf::Color(29,48,63):sf::Color(23,37,51));
        for(size_t row=0;row<SequenceEditor::rows;++row) {
            size_t start=(editor.topRow+row)*SequenceEditor::columns;
            if(start>editor.text.size())break;
            text(std::to_string(start+1),28,68+row*19.f,12,{114,146,162});
            for(size_t col=0;col<72 && start+col<editor.text.size();++col){
                size_t i=start+col;float x=90+col*10.f+(col/3)*4.f,y=68+row*19.f;
                if(i>=editor.begin() && i<editor.end())rect(x-1,y,11,18,{49,92,134});
                char c=editor.text[i];auto color=c=='A'?sf::Color(118,224,158):c=='T'||c=='U'?sf::Color(245,178,122):c=='C'?sf::Color(120,191,245):c=='G'?sf::Color(225,184,242):sf::Color(255,95,95);
                text(std::string(1,c),x,y,14,color);
            }
        }
        if(editing && std::fmod(caretClock.getElapsedTime().asSeconds(),1.f)<.65f){
            size_t row=editor.caret/72,col=editor.caret%72;
            if(row>=editor.topRow && row<editor.topRow+3)rect(89+col*10.f+(col/3)*4.f,68+(row-editor.topRow)*19.f,1.5f,18,{237,246,250});
        }
        button("Coller",940,65,115);button("Copier",1065,65,115);
        button("Importer",940,98,115);button("Effacer",1065,98,115);
        button("Generer",20,135,140);button(paused?"Reprendre":"Pause",170,135,115);
        button(("Vitesse x"+std::to_string(speed)).c_str(),295,135,115);
        button(("Mutation "+number(subject->mutation*100,1)+"%").c_str(),420,135,150);
        button(subject->running()?"Arreter":"Arrete",580,135,150);
        text(subject->kind==Organism::Virus?"Cycle acellulaire":"Vie "+number(subject->vitality*100,0)+"%",742,143,13,{112,231,189});
        button((std::string("Vue 3D : ")+viewName(mode)).c_str(),880,135,300);
        if(!error.empty())text(error.substr(0,150),20,174,13,{255,137,137});
        else {
            const bool dirty=valid && (draft.dna()!=subject->foundingGenome.dna() || draft.rna!=subject->foundingGenome.rna);
            text(std::string(draft.rna?"ARN":"ADN")+" | "+std::to_string(editor.text.size())+" bases | GC "+number(draft.features[6]*100,1)+"% | Forme "+std::string(organismName(draftKind))+" | ORF candidates "+std::to_string(draft.regions().size())+" | Curseur "+std::to_string(editor.caret+1)+" | Selection "+std::to_string(editor.end()-editor.begin())+(dirty?" | Modifie : generer pour appliquer":" | Applique"),20,174,13);
        }
        text(subject->kind==Organism::Virus?"H : hote | Clic droit : tourner | Molette : zoom (ou defiler la sequence) | 1-9 : couches":"Clic droit glisse : tourner | Molette : zoom (ou defiler la sequence) | 1-9 : couches | R : camera",20,194,12,{145,164,182});
        rect(20,215,700,550,{17,32,43});
        if(mode==View3D::Cells&&subject->kind==Organism::Bacterium&&!subject->cells.empty()){
            camera.target={};
            for(const auto& cell:subject->cells)camera.target=camera.target+position(cell);
            camera.target=camera.target*(1.f/subject->cells.size());
        }
        scene.draw(window,(*subject),camera,mode,selected);
        text(std::string("SCENE 3D | ")+viewName(mode),34,224,14,mode==View3D::Cells&&subject->kind!=Organism::Virus?sf::Color(68,86,73):sf::Color(143,199,191));
        if(mode==View3D::Cells&&subject->kind!=Organism::Virus)text("Contraste de phase illustre | Maj+molette : mise au point "+number(camera.focus,0),34,268,12,{90,105,89});
        if(embryonicMedium((*subject)).presence>0)text("Milieu liquide protecteur",34,650,13,mode==View3D::Cells&&subject->kind!=Organism::Virus?sf::Color(85,101,86):sf::Color(175,198,191));
        if(!subject->regulation.rules.empty())text("Regulation annotee : "+std::to_string(subject->regulation.rules.size())+" transcrits",34,628,13,mode==View3D::Cells&&subject->kind!=Organism::Virus?sf::Color(85,101,86):sf::Color(175,198,191));
        if(subject->kind==Organism::Human){const auto& atlas=humanAtlas();
            text(atlas.available()?std::string("BodyParts3D, (c) The Database Center for Life Science - CC Attribution 4.0 International"):std::string("Atlas humain absent : importer BodyParts3D (voir README)"),34,665,9,{166,189,183});
        }
        button("Cycle simule",385,220,150);button("Chromosomes",550,220,155);
        if(!pendingChromosomes.is_null())text("Chromosomes charges : Generer pour appliquer",34,248,12,{115,107,70});
        rect(30,685,680,70,{23,42,53});
        const auto& env=subject->environment;
        text("APPORTS DU SYSTEME (renouveles automatiquement)",40,691,13,{112,231,189});
        text("Nourriture "+number(env.food*100,0)+"%  |  Nutriments "+number(env.nutrients*100,0)+"%  |  Eau "+number(env.water*100,0)+"%",40,714,14);
        text("Lumiere "+number(env.light*100,0)+"%  |  Temperature "+number(env.temperature,1)+" C | Digestion "+number(subject->digestion*100,0)+"%",40,736,13);
        rect(740,215,440,550,{23,35,49});
        text("DEVELOPPEMENT",760,230,21,{112,231,189});button("Anatomie",1000,220,165);
        text("Age rel. "+EntityAge::format(subject->age.seconds),760,258,12,{225,201,158});
        text("Temps "+number(subject->time,1)+" s | "+(subject->kind==Organism::Virus?"Virions ":"Cellules ")+std::to_string(subject->entityCount())+" / "+std::to_string(subject->capacity()),760,280,14);
        text(std::string(subject->kind==Organism::Virus?"Assemblages ":subject->kind==Organism::Bacterium?"Fissions ":"Divisions ")+std::to_string(subject->births)+"   Morts "+std::to_string(subject->deaths),760,304,14);
        const auto bones=std::count_if(subject->cells.begin(),subject->cells.end(),[](const Cell& c){return c.tissue==Tissue::Bone;});
        text((subject->kind==Organism::Virus?"Hotes restants "+std::to_string(subject->hostsRemaining):"Cellules osseuses "+std::to_string(bones))+" | Mutations "+std::to_string(subject->mutationEvents),760,328,13);
        text(subject->stage(),760,346,14,{112,231,189});
        if(sidebarTab==0){
        const Cell* chosen=nullptr;for(const auto& c:subject->cells)if(c.id==selected)chosen=&c;
        if(!chosen && !subject->cells.empty()){selected=subject->cells.front().id;chosen=&subject->cells.front();}
        if(chosen) {
            const Cell& c=*chosen;
            text("Cellule #"+std::to_string(c.id)+" | parent #"+std::to_string(c.parent)+" | gen. "+std::to_string(c.generation),760,374,15);
            text(subject->cycleName(c.cycle),760,395,19,{244,198,117});
            rect(760,426,390,6,{44,61,80});rect(760,426,390*c.cycle,6,{112,231,189});
            text("Energie "+number(c.energy)+" | Voisines "+std::to_string(c.neighbours),760,448);
            text(std::string(organName(c.organ))+" | "+potencyName(c.potency),760,476,13);
            text("Mimir : croissance "+number(c.traits.growth)+" | adhesion "+number(c.traits.adhesion),760,511,14);
            text("Mobilite "+number(c.traits.movement)+" | efficacite "+number(c.traits.efficiency),760,536,14);
            text("ADN "+std::to_string(c.genome.dna().size())+" bases | mutations "+std::to_string(c.mutations)+(c.chromosomes?" | 2n="+std::to_string(c.chromosomes->chromosomeCount()):""),760,571,12);
            text("O2 "+number(c.oxygen)+" | Lesion "+number(c.damage)+" | Dechets "+number(c.waste),760,597,13);
            if(!c.geneState.genes.empty()){const auto& gene=c.geneState.genes.front();text("ARN "+number(gene.rna)+" | Proteine "+number(gene.protein)+" | Meth. "+number(gene.methylation),760,622,12);}
            else text("Entree vesicules "+number(c.endocytosis,3)+" | Sortie "+number(c.exocytosis,3),760,622,13);
            text(subject->kind==Organism::Bacterium?"Fission procaryote ; pas de cytosquelette animal":"Actine "+number(c.actin)+" | Tubules "+number(c.microtubules)+" | FI "+number(c.intermediate),760,647,12);
            text("Circulation "+number(subject->circulation*100,0)+"% | Respiration "+number(subject->respiration*100,0)+"%",760,678,13);
        } else if(subject->kind==Organism::Virus && !subject->particles.empty()) {
            const ViralParticle* particle=&subject->particles.front();for(const auto& p:subject->particles)if(p.id==selected)particle=&p;
            text("Virion #"+std::to_string(particle->id)+" | parent #"+std::to_string(particle->parent),760,374,15);
            text(subject->cycleName(subject->viralCycle),760,401,16,{244,198,117});
            text(!hostAvailable?"Aucun hote : replication suspendue":subject->hostsRemaining?"Hote disponible (H pour retirer)":"Hotes epuises : repartir pour renouveler",760,448,14);
            text("Capside proteique ; aucun tissu ni noyau",760,476,14);
            text("Genomes copies : "+std::to_string(subject->births),760,511,14);
            text("Sequence "+std::string(subject->foundingGenome.rna?"ARN":"ADN")+" : "+std::to_string(particle->genome.dna().size())+" bases",760,571,14);
            text(particle->genome.dna().substr(0,40),760,604,13);
        }else text("Cliquer sur une cellule pour l'inspecter.",760,375,15);
        } else if(sidebarTab==1) {
            text("ORGANES : formation / activite (molette)",760,374,14,{112,231,189});
            if(subject->physiology.organs.empty())text("Aucun organe pour cet organisme.",760,411,14);
            for(size_t row=0;row<12 && static_cast<size_t>(organScroll)+row<subject->physiology.organs.size();++row){
                const auto& o=subject->physiology.organs[static_cast<size_t>(organScroll)+row];float y=400+row*23.f;
                if(static_cast<size_t>(organScroll)+row==inspectedOrgan)rect(753,y,410,22,{37,59,74});
                text(std::string(organName(o.id))+"  "+number(o.formation*100,0)+"% / "+number(o.activity*100,0)+"%",760,y,12);
                rect(760,y+18,390,3,{41,56,75});rect(760,y+18,390*o.activity,3,{116,204,164});
            }
            if(!subject->physiology.organs.empty())button("Tester une lesion",760,680,220);
        } else if(sidebarTab==2) {
            text("HORMONES (unites normalisees du jeu)",760,374,13,{112,231,189});
            size_t row=0;
            for(size_t i=0;i<hormoneCount;++i){const auto& h=subject->physiology.hormones[i];if(!h.enabled)continue;
                float x=760+(row/7)*200.f,y=398+(row%7)*20.f;++row;text(std::string(hormoneName(static_cast<HormoneId>(i)))+" "+number(h.level,2),x,y,11);
                rect(x+155,y+5,35,4,{41,56,75});rect(x+155,y+5,35*h.level,4,{211,151,195});
            }
            if(!row)text("Pas de systeme endocrinien simule.",760,401,13);
            text("FLUIDES : volume / O2 / nutriments",760,560,13,{112,231,189});row=0;
            for(size_t i=0;i<fluidCount;++i){const auto& f=subject->physiology.fluids[i];if(!f.enabled)continue;
                text(std::string(fluidName(static_cast<FluidId>(i)))+"  "+number(f.volume)+" / "+number(f.oxygen)+" / "+number(f.glucose),760,583+row++*15.f,11);
            }
        } else if(sidebarTab==3) {
            text("DYNAMIQUE CELLULAIRE ET MECANIQUE",760,374,13,{112,231,189});
            auto stem=std::count_if(subject->cells.begin(),subject->cells.end(),[](const Cell& c){return c.potency==Potency::Multipotent;});
            text("Souches multipotentes : "+std::to_string(stem),760,405,14);
            text("Regenerations : "+std::to_string(subject->physiology.repairDivisions)+" | Apoptoses : "+std::to_string(subject->physiology.apoptoses),760,434,13);
            text("Noeuds nerveux : "+std::to_string(subject->physiology.nodes.size())+" | Synapses : "+std::to_string(subject->physiology.synapses.size()),760,463,13);
            text("Impulsions : "+std::to_string(subject->physiology.spikes)+" | Commande : "+number(subject->physiology.neuralDrive),760,492,13);
            text("Endocytose : "+number(static_cast<float>(subject->physiology.endocytosed))+" | Exocytose : "+number(static_cast<float>(subject->physiology.exocytosed)),760,521,12);
            text("Filtration : "+number(static_cast<float>(subject->physiology.filteredWaste),3)+" | Excretion : "+number(static_cast<float>(subject->physiology.excretedUrine),3),760,550,12);
            text("Feuillets tissulaires : "+std::to_string(subject->mechanics.sheets.size())+" | Deformation : "+number(subject->mechanics.meanStrain),760,579,12);
            text("Choix IA bornes : "+std::to_string(subject->mechanics.decisions)+" | Cout "+number(subject->mechanics.lastDecision.measuredCost,3),760,608,12);
            text("Age post-embryon "+number(subject->postEmbryonicAge,0)+" s | Taille x"+number(subject->sizeScale())+" | Renouv. "+std::to_string(subject->naturalTurnovers),760,641,11,{225,185,132});
            text("10 fiches : sources et hypotheses au README.",760,667,12,{161,184,201});
        } else if(sidebarTab==4) {
            const auto& r=subject->reasoner;
            text(r.neuralRanking?(r.learningEnabled?"NN : DECISION ET APPRENTISSAGE":"NN : POIDS GELES, BILANS ACTIFS"):"REFERENCE : REGLES PHYSIOLOGIQUES",760,374,13,{112,231,189});
            text("Decisions "+std::to_string(r.decisions)+" | Bilans "+std::to_string(r.reflections)+" | MAJ "+std::to_string(r.onlineUpdates),760,398,12);
            auto mae=[&](const DecisionCalibration& c){return c.count?number(c.errorEMA,3)+" / "+number(c.priorErrorEMA,3):std::string("n/d");};
            text("MAE NN / prior : 0.5s "+mae(r.shortCalibration)+" | 4s "+mae(r.longCalibration),760,420,11);
            text("Influence NN "+number(r.lastConfidence*100,1)+"% | Choix NN "+std::to_string(r.neuralUses)+" | Replis "+std::to_string(r.rulesFallbacks),760,442,12);
            size_t row=0;
            for(auto it=r.episodes.rbegin();it!=r.episodes.rend()&&row<2;++it,++row){
                const auto& e=*it;float y=466+row*72.f;
                text("#"+std::to_string(e.decision)+" | "+e.target+" | "+std::to_string(e.alternatives)+" choix",760,y,12);
                text("0.5s prevu "+number(e.predictedCost,3)+" | observe "+(e.reflected?number(e.observedCost,3):"en attente"),760,y+18,12);
                text("4s prevu "+number(e.longPredictedCost,3)+" | observe "+(e.longReflected?number(e.longObservedCost,3):"en attente"),760,y+34,12);
                text(e.rationale.substr(0,64),760,y+50,10,{203,190,155});
            }
            const auto& generator=r.anatomy;
            text("Anatomie NN : "+std::to_string(generator.searches)+" recherches | "+std::to_string(generator.evaluations)+" candidats",760,616,12);
            text("Cout geometrique "+number(generator.beforeCost,3)+" -> "+number(generator.afterCost,3)+" | MAJ "+std::to_string(generator.updates),760,639,12);
            text("Graph "+std::to_string(generator.architectures.graph.observations)+" | GRU "+std::to_string(generator.architectures.temporal.calibration.count)+" | Experts "+std::to_string(generator.architectures.mixture.observations),760,662,11);
            auto brier=[&](const DecisionCalibration& c){return c.count?number(static_cast<float>(c.brier/c.count),3):std::string("n/d");};
            text("Brier pertes : "+brier(r.shortCalibration)+" / "+brier(r.longCalibration)+" | Memoire "+std::to_string(r.memorySize())+" | Relectures "+std::to_string(r.replays),760,686,11);
            text(r.lastRationale.substr(0,68),760,707,10,{161,184,201});
        }
        if(sidebarTab==5){
            const auto& a=subject->physiology.assembly;const auto& r=subject->physiology.reproduction;
            text("ASSEMBLAGES / CELLULES SPECIALISEES",760,374,13,{112,231,189});
            text("Filaments actine / myosine : "+number(a.actinFilaments)+" / "+number(a.myosinFilaments),760,400,12);
            text("Sarcomeres "+number(a.sarcomeres)+" | Force "+number(a.muscleCapacity()),760,423,12);
            text("Mucines liees "+number(a.mucinGel)+" | Viscosite "+number(a.salivaViscosity(subject->environment.water)),760,446,12);
            text("Albumine "+number(a.amount(ProteinRole::Albumin))+" | Hb liee "+number(a.boundHemoglobin),760,469,12);
            text("Hematies "+number(a.redCells)+" | Leucocytes "+number(a.whiteCells),760,492,12);
            text(std::string(a.mammalianPlatelets?"Plaquettes ":"Thrombocytes ")+number(a.platelets)+" | Activees "+number(a.activatedPlatelets),760,515,12);
            text("Fibrine "+number(a.fibrin)+" | Colmatage "+number(a.seal()),760,538,12);
            text(std::string("Profil reproducteur : ")+reproductiveName(r.plan),760,561,12);
            text("Germinales "+number(r.germCells)+" | Maturation "+number(r.maturity),760,584,12);
            text("Spermatocytes "+number(r.spermatocytes)+" | Sperm. "+number(r.sperm),760,607,12);
            text("Ovocytes I / II : "+number(r.primaryOocytes)+" / "+number(r.secondaryOocytes),760,630,12);
            text(r.plan==ReproductivePlan::Ovarian?"Granulosa / theque : "+number(r.granulosa)+" / "+number(r.theca):"Sertoli / Leydig : "+number(r.sertoli)+" / "+number(r.leydig),760,653,12);
            text(subject->physiology.gameProteinSources?"Sources tissulaires fictives | unites normalisees":"Sources : roles proteiques explicitement annotes",760,714,10,{203,190,155});
            if(a.bloodEnabled)button("Lesion vasculaire",760,680,220);
            button(pendingZygote?"Voir zygote":"Feconder",990,680,175);
        }
        if(sidebarTab==6){
            text("CHROMOSOMES : copies et homologues",760,374,13,{112,231,189});
            if(subject->sexuality.genome){const auto& genome=*subject->sexuality.genome;
                text("Diploide : "+std::to_string(genome.chromosomeCount())+" chromosomes modelises",760,400,13);
                text(genome.assumedHomologues?"Hypothese : homologue(s) identique(s)":"Deux homologues fournis / herites",760,425,12,{225,185,132});
                for(size_t k=0;k<9&&static_cast<size_t>(chromosomeScroll)+k<genome.pairs.size();++k){const auto& pair=genome.pairs[static_cast<size_t>(chromosomeScroll)+k];
                    text(pair.maternal.id.substr(0,24)+" : "+std::to_string(pair.maternal.length())+" / "+std::to_string(pair.paternal.length())+" bases",760,454+k*21.f,12);}
                text("Meioses "+std::to_string(subject->sexuality.meioticEvents)+" | Recombinaisons "+std::to_string(subject->sexuality.crossovers),760,650,12);
            }else text("Pas de modele diploide pour ce profil.",760,410,13);
            text("Gametes modelises "+std::to_string(subject->sexuality.gametes.size())+" | Zygotes "+std::to_string(subject->sexuality.zygotes.size()),760,669,11);
            button("Importer chromosomes",760,690,220);
        }
        if(sidebarTab==7){
            const auto& life=subject->lifeCourse;
            text("CYCLE EXECUTABLE | MODELE REDUIT",760,374,13,{112,231,189});
            if(!life.active)text("Pas de gestation placentaire pour ce profil.",760,402,12);
            else {
                const std::string rows[]={
                    std::string("Fecondation : ")+(life.fertilized?"deux contributions heritees":"activation autonome hypothetique"),
                    "Nidation "+number(life.implantation*100,0)+"% | Receptivite "+number(life.config.receptivity*100,0)+"%",
                    "Placenta "+number(life.placenta*100,0)+"% | Apport "+number(life.supply()*100,0)+"%",
                    "Parturition "+number(life.delivery*100,0)+"% | Ne : "+(life.born?"oui":"non"),
                    "Adaptation neonatale "+number(life.neonatal*100,0)+"%",
                    "Age postnatal "+number(life.postnatalAge,1)+" s simulees",
                    std::string("Fonction reproductive : ")+(life.canReproduce?"gametes disponibles":"non disponible"),
                    "Reserve fonctionnelle "+number(life.reserve*100,1)+"%",
                    "Charge de vieillissement "+number(life.damageLoad,3)};
                for(size_t i=0;i<9;++i)text(rows[i],760,400+i*24.f,12);
                text("Transitions suivies : "+std::to_string(life.events.size()),760,624,12);
            }
            const auto& age=subject->age;
            text("Age relatif : "+number(age.seconds,1)+" s | "+number(age.seconds/60,2)+" min",760,650,11,{226,190,135});
            text(number(age.seconds/3600,3)+" heures | "+number(age.seconds/EntityAge::day,4)+" jours",760,667,11);
            text(number(age.seconds/EntityAge::month,5)+" mois | "+number(age.seconds/EntityAge::year,5)+" annees",760,684,11);
            text("Sujet "+std::to_string(subjectId)+" | Conserves "+std::to_string(retainedSubjects.size())+" | Descendants "+std::to_string(offspringRecords.size()),760,710,12);
            if(!retainedSubjects.empty())button("Autre sujet",990,680,175);
        }
        if(sidebarTab==8){
            const auto& generator=subject->reasoner.anatomy;auto anatomy=generator.plan.json();
            text("STRUCTURES ANATOMIQUES GENEREES",760,374,13,{112,231,189});
            if(subject->kind==Organism::Human&&humanAtlas().available())text("Atlas humain : "+std::to_string(humanAtlas().parts.size())+" pieces de reference",760,393,11,{226,190,135});
            for(size_t i=0;i<anatomicalLayerCount;++i){auto name=anatomicalLayerName(static_cast<AnatomicalLayer>(i));
                text(std::string(name)+" : "+std::to_string(anatomy["layers"][name].get<size_t>()),760,412+i*19.f,12);}
            text("Recherche NN : "+std::to_string(generator.evaluations)+" candidats | MAJ "+std::to_string(generator.updates),760,655,12);
            text("Couverture : "+number((1-generator.plan.uncoveredFraction)*100,1)+"% | Cout "+number(generator.plan.cost,3),760,677,12);
            button("Architectures IA",760,692,210);
        }
        if(sidebarTab==9){
            const auto& ai=subject->reasoner.anatomy.architectures;
            text("ARCHITECTURES NATIVES MIMIR",760,374,14,{112,231,189});
            auto graph=ai.graph.metrics();auto gru=ai.temporal.metrics();auto mixture=ai.mixture.metrics();
            text("GraphSAGE : deux passages de messages",760,404,13);
            text("Bilans "+std::to_string(ai.graph.observations)+" | MAJ "+std::to_string(graph["head"]["updates"].get<size_t>()),760,429,12);
            text("Cibles cellulaires orientees : "+std::to_string(ai.steeringApplications),760,451,12);
            text("GRU : 4 observations, horizon 2 secondes",760,481,13);
            const auto& calibration=ai.temporal.calibration;
            text("MAE prevision / persistance : "+(calibration.count?number(calibration.error,6)+" / "+number(calibration.priorError,6):"en attente"),760,506,12);
            const auto& prediction=gru["prediction"];
            if(prediction.size()==3)text("Prevu E / O2 / contrainte : "+number(prediction[0].get<float>(),3)+" / "+number(prediction[1].get<float>(),3)+" / "+number(prediction[2].get<float>(),3),760,529,11);
            text("MoE : experts structures, vaisseaux, nerfs",760,562,12);
            auto probabilities=ai.mixture.probabilities;
            text("Poids : "+number(probabilities[0]*100,1)+"% / "+number(probabilities[1]*100,1)+"% / "+number(probabilities[2]*100,1)+"%",760,586,12);
            text("Propositions "+std::to_string(ai.mixture.proposals)+" | MAJ porte "+std::to_string(mixture["gate"]["updates"].get<size_t>()),760,610,12);
            text("Influence GRU : "+number(calibration.trust()*100,1)+"%",760,641,12);
            text("Details, contrats et poids dans --reasoner-out",760,675,11);
        }
        for(int i=0;i<7;++i){const char* names[]={"Cellule","Organes","Signaux","Tissus","Decisions","Assembl.","Chromos."};rect(750+i*61.f,727,59,31,i==sidebarTab?sf::Color(51,87,102):sf::Color(37,52,70));text(names[i],753+i*61.f,735,10);}
        if(subject->entityCount()==0)text("Developpement arrete : creer un nouvel ovule.",45,470,18,{255,171,140});
        text(subject->kind==Organism::Human?"Reference humaine BodyParts3D | Adaptation conditionnee par la sequence | Validation genomique non etablie.":subject->kind==Organism::Virus?"Agent acellulaire : assemblage dans un hote. Modele fictif, aucune prediction ni simulation moleculaire reelle.":subject->kind==Organism::Bacterium?"Organisme unicellulaire : fission binaire, sans ovule, noyau ou organes. Modele de jeu fictif.":"Forme issue de la sequence seule selon une grammaire fictive ; aucune identification biologique d'espece.",20,777,14,{152,166,185});
        if(mode==View3D::Skeleton && !vertebrate(subject->kind))text("Ce programme ne comporte pas de squelette osseux.",35,651,14);
        if(pathDialog) {
            rect(90,225,1020,180,{28,45,61});text(chromosomeDialog?"Importer chromosomes + homologues (JSON) ; puis Generer":"Importer une sequence texte ou FASTA (un seul enregistrement)",110,239,19);
            rect(110,276,980,40,{12,24,35});
            std::string visiblePath=filePath.size()>115?"..."+filePath.substr(filePath.size()-115):filePath;
            text(visiblePath+" |",120,285,15);
            text(modalError.empty()?"Chemin du fichier | Ctrl+V : coller | Entree : charger | Echap : annuler":modalError.substr(0,115),110,321,13,modalError.empty()?sf::Color(180,202,216):sf::Color(255,137,137));
            if(chromosomeDialog){button("Paire supposee",600,345,180);text("JSON : chromosomes [{id, begin, end, homologue}] ; intervalles [debut, fin)",110,382,12);}

            button("Charger",800,345,100);button("Annuler",910,345,110);
        }
        button("Base biologique",1050,15,130);
        if(knowledge.open)knowledge.draw(window,font);
        window.display();
        if(frames>0 && ++rendered>=frames) {
            if(!screenshot.empty()) {
                sf::Texture texture(window.getSize());texture.update(window);
                if(!texture.copyToImage().saveToFile(screenshot))throw std::runtime_error("Capture impossible.");
            }
            window.close();
        }
    }
    if(!reasonerOut.empty()){
        subject->reasoner.save(reasonerOut);
        nlohmann::json session={{"scope","reduced_model_subject_observations_not_restart_checkpoint"},{"offspring",offspringRecords},{"subjects",nlohmann::json::array()}};
        auto record=[&](uint64_t id,const World& specimen){session["subjects"].push_back({{"id",id},{"time",specimen.time},{"cells",specimen.cells.size()},{"life_state",static_cast<int>(specimen.lifeState)},{"life_course",specimen.lifeCourse.json()},{"age",specimen.age.json(specimen.lifeCourse.config.ageSecondsPerSimulationSecond)}});};
        record(subjectId,*subject);if(partner)record(2,*partner);for(const auto& retained:retainedSubjects)record(retained.first,*retained.second);
        std::ofstream output(std::filesystem::path(reasonerOut)/"subjects.json");output<<session.dump(2)<<'\n';if(!output)throw std::runtime_error("Export des sujets impossible.");
    }
}
int main(int argc,char** argv) {
    framework_log_set_stream(&std::clog);
    try {
        std::string sequence=defaultDNA,font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",screenshot,reasonerOut,genomeReport,geneticConfig,proteins,sequenceFile,chromosomeFile,mateFile,mateConfig,lifeConfigFile,lifeReport,reasonerIn,decisionMode="adaptive";
        LifeCourseConfig lifeConfig;float simulationDuration=0;bool simulationRequested=false;
        std::optional<double> ageScale;
        int frames=0;bool test=false,knowledgeOpen=false;float warmup=0,yaw=-.38f;View3D initialView=View3D::Surface;bool hostAvailable=true;int initialPanel=0;
        for(int i=1;i<argc;++i) {
            std::string arg=argv[i];
            auto value=[&](){if(i+1>=argc)throw std::invalid_argument("Valeur manquante : "+arg);return std::string(argv[++i]);};
            if(arg=="--sequence"){sequence=value();sequenceFile.clear();}
            else if(arg=="--file"){sequenceFile=value();sequence=readSequenceFile(sequenceFile);}
            else if(arg=="--proteins")proteins=value();
            else if(arg=="--age-scale")ageScale=std::stod(value());
            else if(arg=="--chromosomes")chromosomeFile=value();
            else if(arg=="--mate")mateFile=value();
            else if(arg=="--mate-config")mateConfig=value();
            else if(arg=="--genetic-config")geneticConfig=value();
            else if(arg=="--genome-report")genomeReport=value();
            else if(arg=="--font")font=value();
            else if(arg=="--frames"){frames=std::stoi(value());if(frames<=0)throw std::invalid_argument("--frames doit etre positif.");}
            else if(arg=="--screenshot")screenshot=value();
            else if(arg=="--organism")throw std::invalid_argument("--organism supprime : seul le genome determine la forme. Utiliser --file ou --sequence.");
            else if(arg=="--reasoner-out")reasonerOut=value();
            else if(arg=="--reasoner-in")reasonerIn=value();
            else if(arg=="--anatomy-architectures"){auto name=value();if(name=="all")AnatomyArchitectures::defaultMask=7;else if(name=="off")AnatomyArchitectures::defaultMask=0;else if(name=="graph")AnatomyArchitectures::defaultMask=1;else if(name=="temporal")AnatomyArchitectures::defaultMask=2;else if(name=="experts")AnatomyArchitectures::defaultMask=4;else throw std::invalid_argument("Architectures : all, off, graph, temporal ou experts.");}
            else if(arg=="--decision-mode"){decisionMode=value();if(decisionMode!="adaptive"&&decisionMode!="rules"&&decisionMode!="frozen")throw std::invalid_argument("--decision-mode : adaptive, rules ou frozen.");}
            else if(arg=="--no-host")hostAvailable=false;
            else if(arg=="--panel") {
                auto name=value();if(name=="cells")initialPanel=0;else if(name=="organs")initialPanel=1;else if(name=="signals")initialPanel=2;else if(name=="tissues")initialPanel=3;else if(name=="decisions")initialPanel=4;else if(name=="molecules")initialPanel=5;else if(name=="chromosomes")initialPanel=6;else if(name=="lifecycle")initialPanel=7;else if(name=="anatomy")initialPanel=8;else if(name=="architectures")initialPanel=9;else throw std::invalid_argument("Panneau : cells, organs, signals, tissues, decisions, molecules ou chromosomes.");
            }
            else if(arg=="--view") {
                auto name=value();
                if(name=="anatomy")initialView=View3D::Anatomy;
                else if(name=="skeleton")initialView=View3D::Skeleton;
                else if(name=="cells")initialView=View3D::Cells;
                else if(name=="surface")initialView=View3D::Surface;
                else if(name=="nervous")initialView=View3D::Nervous;
                else if(name=="fluids")initialView=View3D::Fluids;
                else if(name=="fibres")initialView=View3D::Fibres;
                else if(name=="reproductive")initialView=View3D::Reproductive;
                else if(name=="integument")initialView=View3D::Integument;
                else throw std::invalid_argument("Vue : anatomy, skeleton, cells, surface, nervous, fluids ou fibres.");
            }
            else if(arg=="--yaw") {yaw=std::stof(value())*.0174532925f;if(!std::isfinite(yaw))throw std::invalid_argument("Angle invalide.");}
            else if(arg=="--warmup") {
                warmup=std::stof(value());
                if(!std::isfinite(warmup) || warmup<0 || warmup>300)throw std::invalid_argument("--warmup : de 0 a 300 secondes.");
            }
            else if(arg=="--life-config")lifeConfigFile=value();
            else if(arg=="--life-report")lifeReport=value();
            else if(arg=="--simulate"){simulationDuration=std::stof(value());simulationRequested=true;if(!std::isfinite(simulationDuration)||simulationDuration<0||simulationDuration>1.e6f)throw std::invalid_argument("--simulate : secondes de modele entre 0 et 1000000.");}
            else if(arg=="--knowledge")knowledgeOpen=true;
            else if(arg=="--self-test")test=true;
            else if(arg=="--help"){std::cout<<"mimir_evolution [--sequence ATG... | --file sequence.txt] [--font police.ttf]\n  --life-config fichier.json : conditions et vitesses du cycle\n  --age-scale N : secondes d age relatif par seconde simulee\n  --life-report fichier.json --simulate secondes : simulation sans fenetre et trace du cycle\n  --knowledge : ouvrir la base biologique consultable\n  --chromosomes fichier.json : chromosomes et seconds homologues\n  --mate sequence.fasta --mate-config annotations.json : second parent simule\n  --proteins protein.faa : verifier les traductions annotees contre les references\n  --genetic-config annotations.json : exons, epigenetique et regulation annotee\n  --genome-report fichier.json : analyse genetique complete sans fenetre\n  --no-host : virus sans cellule hote\n  --self-test : controles sans affichage\n  --frames N --screenshot image.png : controle graphique borne\n  --view anatomy|skeleton|cells|surface|nervous|fluids|fibres|reproductive|integument --yaw degres : vue 3D\n  --panel cells|organs|signals|tissues|decisions|molecules|chromosomes|lifecycle|anatomy|architectures : observatoire\n  --reasoner-in dossier : recharger les poids du raisonneur v5\n  --decision-mode adaptive|rules|frozen : politique de decision et apprentissage\n  --reasoner-out dossier : checkpoints natifs et traces de decisions\n  --anatomy-architectures all|off|graph|temporal|experts : architectures actives\n  --warmup secondes : avancer la culture avant affichage (0..300)\n";return 0;}
            else throw std::invalid_argument("Option inconnue : "+arg);
        }
        if(!lifeConfigFile.empty()){std::ifstream input(lifeConfigFile);if(!input)throw std::invalid_argument("Configuration de cycle illisible.");nlohmann::json data;input>>data;lifeConfig=LifeCourseConfig::fromJson(data);}
        if(ageScale){lifeConfig.ageSecondsPerSimulationSecond=*ageScale;lifeConfig.validate();}
        if(simulationRequested&&lifeReport.empty())throw std::invalid_argument("--simulate necessite --life-report chemin.json.");
        nlohmann::json chromosomeConfig;if(!chromosomeFile.empty())chromosomeConfig=readChromosomes(chromosomeFile);
        if(!mateConfig.empty()&&mateFile.empty())throw std::invalid_argument("--mate-config necessite --mate.");
        if(!proteins.empty()&&!sequenceFile.empty()){
            std::error_code error;const bool same=std::filesystem::equivalent(sequenceFile,proteins,error);
            if(!error&&same)throw std::invalid_argument("--proteins doit designer un FASTA d'acides amines distinct du FASTA ADN de --file. Pour HBB : --proteins examples/evolution/sequences/hbb_protein.faa.");
        }
        if(!proteins.empty()&&geneticConfig.empty())throw std::invalid_argument("--proteins necessite --genetic-config annotations.json pour associer les CDS aux accessions proteiques.");
        if(!lifeReport.empty()) {
            if(!mateFile.empty())throw std::invalid_argument("Le rapport d'un sujet ne gere pas --mate ; utiliser la fecondation graphique.");
            World subject;subject.lifeCourse.config=lifeConfig;subject.proteinReferenceFile=proteins;
            if(!geneticConfig.empty())subject.regulation=GeneRegulation::load(geneticConfig);
            applyChromosomes(subject.regulation,chromosomeConfig);subject.reset(sequence);configureReasoner(subject.reasoner,decisionMode,reasonerIn);
            const auto ticks=static_cast<uint64_t>(std::llround(static_cast<double>(simulationDuration)/.05));
            for(uint64_t tick=0;tick<ticks&&subject.running();++tick)subject.step(.05f);
            if(!reasonerOut.empty())subject.reasoner.save(reasonerOut);
            auto report=subject.lifeCourse.json();report["decision_model"]=subject.reasoner.metrics();report["age"]=subject.age.json(subject.lifeCourse.config.ageSecondsPerSimulationSecond);report["anatomy"]=subject.reasoner.anatomy.plan.json(true);if(subject.kind==Organism::Human)report["anatomy_reference"]=humanReferenceReport();report["world"]={{"organism",organismKey(subject.kind)},{"time",subject.time},{"cells",subject.cells.size()},{"divisions",subject.births},{"deaths",subject.deaths},{"vitality",subject.vitality},{"running",subject.running()},{"requested_duration",simulationDuration},{"step",.05}};
            std::ofstream output(lifeReport);output<<report.dump(2)<<'\n';if(!output)throw std::runtime_error("Rapport de cycle impossible a ecrire.");
            std::cout<<"LIFE_COURSE_OK "<<lifePhaseName(subject.lifeCourse.phase)<<" events="<<subject.lifeCourse.events.size()<<'\n';
        }
        else if(!genomeReport.empty()) {
            const auto genome=decode(sequence);
            nlohmann::json report={{"schema_version",1},{"scope","syntactic_candidates_not_gene_annotation_or_viability"},
                {"bases",genome.dna().size()},{"all_bases_analyzed",true},{"rna",genome.rna},{"reading_frames",6},
                {"coordinates","zero_based_half_open_on_input_excluding_stop"},{"candidate_residue_sum",genome.translatedCandidates},
                {"aggregate_features",genome.features},{"triplet_frequencies_acgt",genome.codons},
                {"positional_base_frequencies_16_bins_acgt",genome.positionFeatures},{"regions",nlohmann::json::array()}};
            for(const auto& region:genome.regions())report["regions"].push_back({{"begin",region.begin},{"end",region.end},
                {"strand",region.reverse?"-":"+"},{"frame",region.frame},{"complete_stop",region.complete},
                {"amino_acids",(region.end-region.begin)/3}});
            GeneRegulation program;if(!geneticConfig.empty())program=GeneRegulation::load(geneticConfig);applyChromosomes(program,chromosomeConfig);
            auto storage=std::shared_ptr<const std::string>(genome.sequence,&genome.dna());auto chromosomeSet=DiploidGenome::fromSequence(storage,program.chromosomeAnnotations,program.speciesTag);
            report["chromosomes"]={{"ploidy",2},{"modelled_count",chromosomeSet->chromosomeCount()},{"model_scope","hypothetical_diploid_partition_not_inferred_karyotype"},{"assumed_homologues",chromosomeSet->assumedHomologues},{"pairs",nlohmann::json::array()}};
            for(const auto& pair:chromosomeSet->pairs)report["chromosomes"]["pairs"].push_back({{"id",pair.maternal.id},{"maternal_length",pair.maternal.length()},{"paternal_length",pair.paternal.length()}});
            if(!geneticConfig.empty()) {
                auto transcripts=program.splice(genome,amino);
                if(!program.chromosomeAnnotations.empty()){auto alternate=decode(chromosomeSet->haplotype(true));transcripts=program.spliceAlleles(genome,alternate,amino);}
                if(!proteins.empty())report["protein_validation"]=program.verifyProteins(*transcripts,GeneRegulation::readProteinReference(proteins));
                report["regulation_provenance"]=program.provenance;report["spliced_transcripts"]=nlohmann::json::array();
                for(const auto& transcript:*transcripts)report["spliced_transcripts"].push_back({{"id",transcript.id},{"genetic_code",transcript.geneticCode},{"mrna",transcript.mrna},{"peptide",transcript.peptide},{"alternate_peptide",transcript.alternatePeptide},{"functional_alleles",transcript.functionalAlleles},{"translatable",transcript.translatable}});
            }
            std::ofstream output(genomeReport);output<<report.dump(2)<<'\n';
            if(!output)throw std::runtime_error("Impossible d'ecrire le rapport genetique.");
            std::cout<<"GENOME_OK bases="<<genome.dna().size()<<" frames=6 candidates="<<genome.regions().size()<<'\n';
        }
        else if(test)selfTest();else if(knowledgeOpen)knowledgeGui(font,frames,screenshot);else gui(sequence,font,frames,screenshot,warmup,initialView,yaw,hostAvailable,initialPanel,reasonerOut,geneticConfig,proteins,chromosomeConfig,mateFile,mateConfig,lifeConfig,reasonerIn,decisionMode);
        return 0;
    }catch(const std::exception& e){std::cerr<<"Evolution : "<<e.what()<<'\n';return 1;}
}
