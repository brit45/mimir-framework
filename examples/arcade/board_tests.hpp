#pragma once
#include "board_learning.hpp"
namespace arcade {
inline void boardTests() {
    require(validOllamaModelName("qwen3.5:latest") && !validOllamaModelName("model with spaces"),
        "Nom de modèle Ollama invalide accepté");
    for(Game game:{Game::Chess,Game::Go,Game::Draughts}) {
        Board position(game);const auto moves=position.legal();
        const auto prompt=ollamaBoardPrompt(position,moves,{});
        require(!moves.empty() && prompt.find(gameTitle(game))!=std::string::npos &&
            prompt.find("Coups légaux")!=std::string::npos && prompt.find(position.label(moves.front()))!=std::string::npos,
            "Prompt Ollama incomplet pour un jeu de plateau");
        if(game==Game::Go)require(prompt.find("Passer")!=std::string::npos,"Passe légale de Go absente du prompt Ollama");
    }
    Board chess(Game::Chess);
    auto perft=[&](auto&& self,const Board& b,int depth)->uint64_t {
        if(!depth)return 1;
        uint64_t total=0;for(const auto& m:b.chessLegal()){auto c=b;c.chessApply(m);total+=self(self,c,depth-1);}return total;
    };
    require(chess.legal().size()==20 && perft(perft,chess,2)==400 && perft(perft,chess,3)==8902,"Chess perft incorrect");
    auto play=[&](Board& b,const std::string& from,const std::string& to){for(const auto& m:b.legal())if(b.square(m.from)==from && b.square(m.to)==to){b=b.after(m);return;}throw std::runtime_error("Coup de test absent : "+from+to);};
    play(chess,"f2","f3");play(chess,"e7","e5");play(chess,"g2","g4");play(chess,"d8","h4");
    require(chess.done && chess.winner==-1 && chess.inCheck(1),"Mat non detecte");
    chess.reset();play(chess,"e2","e4");play(chess,"a7","a6");play(chess,"e4","e5");play(chess,"d7","d5");play(chess,"e5","d6");
    require(chess.cells[27]==0 && chess.cells[19]==1,"Prise en passant incorrecte");
    Board castling(Game::Chess);castling.cells.assign(64,0);castling.cells[60]=6;castling.cells[63]=4;castling.cells[4]=-6;castling.castle=1;
    bool found=false;for(const auto& m:castling.legal())if(m.from==60 && m.to==62){auto c=castling.after(m);require(c.cells[61]==4 && c.cells[62]==6,"Tour du roque non deplacee");found=true;}require(found,"Roque absent");
    castling.cells[5]=-4;for(const auto& m:castling.legal())require(!(m.from==60 && m.to==62),"Roque traverse une attaque");
    Board promotion(Game::Chess);promotion.cells.assign(64,0);promotion.cells[60]=6;promotion.cells[4]=-6;promotion.cells[8]=1;promotion.castle=0;
    int promotions=0;for(const auto& m:promotion.legal())if(m.from==8 && m.to==0)++promotions;require(promotions==4,"Sous-promotions manquantes");
    Board checkers(Game::Draughts);require(std::count(checkers.cells.begin(),checkers.cells.end(),1)==20 && checkers.legal().size()==9,"Plateau dames initial incorrect");
    checkers.cells.assign(100,0);checkers.cells[61]=1;checkers.cells[52]=-1;checkers.cells[34]=-1;checkers.cells[67]=1;checkers.cells[58]=-1;
    for(const auto& m:checkers.legal()){require(m.captured.size()==2 && m.from==61,"Prise maximale non obligatoire");auto next=checkers.after(m);require(next.cells[52]==0 && next.cells[34]==0,"Rafle non appliquee");}
    require(!checkers.legal().empty(),"Rafle absente");
    checkers.cells.assign(100,0);checkers.cells[54]=1;checkers.cells[65]=-1;
    require(checkers.legal().size()==1 && checkers.legal()[0].to==76,"Capture arriere manquante");
    checkers.cells.assign(100,0);checkers.cells[81]=2;checkers.cells[63]=-1;
    found=false;for(const auto& m:checkers.legal())if(m.to==36)found=true;require(found,"Dame volante absente");
    Board go(Game::Go);go.cells[2*9+2]=-1;go.cells[3*9+1]=-1;go.cells[3*9+3]=-1;go.cells[4*9+2]=-1;
    go.cells[2*9+1]=1;go.cells[2*9+3]=1;go.cells[1*9+2]=1;go.history={go.hash(true)};
    require(go.goPlace(3*9+2) && go.cells[2*9+2]==0,"Capture Go incorrecte");
    go.side=-1;auto captured=go.cells;require(!go.goPlace(2*9+2) && go.cells==captured,"Ko/superko non applique");
    Board suicide(Game::Go);suicide.side=-1;suicide.cells[3*9+4]=suicide.cells[5*9+4]=suicide.cells[4*9+3]=suicide.cells[4*9+5]=1;
    require(!suicide.goPlace(4*9+4),"Suicide Go autorise");
    Board empty(Game::Go);BoardMove pass;pass.pass=true;empty=empty.after(pass);empty=empty.after(pass);
    require(empty.done && empty.winner==-1 && empty.goScore()==-7.5,"Passes/komi incorrects");
    for(Game game:{Game::Chess,Game::Go,Game::Draughts}){
        BoardSession live(game,123);const auto start=live.network.initialFingerprint;
        require(live.network.updates==0 && live.network.currentFingerprint==start,"Modele preentraine");
        live.advance(20);require(live.network.updates==0,"Apprentissage cache en pause");
        live.step();require(live.totalMoves==1 && live.network.updates>0 && live.network.currentFingerprint!=start,"Pas de vrai gradient live");
    }
    BoardSession terminalGo(Game::Go,81);terminalGo.move(pass);terminalGo.move(pass);
    require(terminalGo.board.done && terminalGo.episodes==1 && terminalGo.totalUpdates()==4 && terminalGo.totalSamples()==4,"Resultat final Go non appris");
    BoardSession tactical(Game::Chess,381);
    for(auto* value:{&tactical.network,&tactical.opponent})for(auto& layer:value->model->getMutableLayers())if(layer.getWeightsSize())std::fill_n(layer.getWeights(),layer.getWeightsSize(),0.f);
    play(tactical.board,"f2","f3");play(tactical.board,"e7","e5");play(tactical.board,"g2","g4");tactical.refresh();
    auto mate=tactical.board.after(tactical.candidates.front().move);
    require(mate.done && mate.winner==-1,"Recherche tactique ignore un mat immediat");
    require(tactical.reflectionNodes>int(tactical.candidates.size()),"Recherche tactique sans reponses");
    tactical.human=true;require(tactical.explorationRate()<.03f,"Trop d'exploration en duel humain");
    BoardSession terminalChess(Game::Chess,82);
    for(const auto& squares:{std::pair{"f2","f3"},std::pair{"e7","e5"},std::pair{"g2","g4"},std::pair{"d8","h4"}}){
        BoardMove chosen;bool exists=false;
        for(const auto& c:terminalChess.candidates)if(terminalChess.board.square(c.move.from)==squares.first && terminalChess.board.square(c.move.to)==squares.second){chosen=c.move;exists=true;break;}
        require(exists,"Coup terminal live absent");terminalChess.move(chosen);
    }
    require(terminalChess.board.done && terminalChess.totalUpdates()==6 && terminalChess.totalSamples()==8,"Resultat final des echecs non appris");
    BoardSession personal(Game::Draughts,46);personal.human=true;
    const auto humanMoves=personal.board.legal();const auto choice=humanMoves.front();
    const float initialChoice=personal.style->predict(personal.board,humanMoves).front();
    for(int i=0;i<20;++i)personal.style->observe(personal.board,choice);
    require(personal.style->predict(personal.board,humanMoves).front()>initialChoice+.1f,"Le modele de style n'apprend pas les choix humains");
    personal.move(choice,false,true);const auto observed=personal.style->observations;
    bool adjusted=false;for(const auto& c:personal.candidates){adjusted|=std::abs(c.styleDelta)>1e-6f;require(std::abs(c.score-c.value-c.bonus-c.styleDelta)<1e-5f,"Score personnel incoherent");}
    require(adjusted,"Le profil personnel n'influence pas les decisions");
    personal.step();require(personal.style->observations==observed,"L'auto-jeu contamine le style humain");
    personal.newGame();require(personal.style->observations==observed,"R oublie le profil humain");
    const auto folder=fs::temp_directory_path()/("mimir-style-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct StyleCleanup {fs::path path;~StyleCleanup(){std::error_code error;fs::remove_all(path,error);}} cleanup{folder};
    personal.savePlayer(folder);BoardSession restoredPlayer(Game::Draughts,99);restoredPlayer.human=true;restoredPlayer.loadPlayer(folder);
    require(restoredPlayer.style->predict(restoredPlayer.board,humanMoves)==personal.style->predict(personal.board,humanMoves),"Predictions personnelles non conservees");
    require(restoredPlayer.network.currentFingerprint==personal.network.currentFingerprint && restoredPlayer.style->optimizer.step==personal.style->optimizer.step,"Poids/Adam personnels perdus");
    personal.style->observe(personal.board,choice);restoredPlayer.style->observe(restoredPlayer.board,choice);
    require(boardFingerprint(*personal.style->model)==boardFingerprint(*restoredPlayer.style->model),"Reprise du style non deterministe");
    personal.savePlayer(folder);personal.savePlayer(folder);size_t snapshots=0;for(const auto& entry:fs::directory_iterator(folder/"snapshots"))if(entry.is_directory())++snapshots;
    require(snapshots==2,"Retention du profil non bornee");
    std::cout<<"PLAYER_STYLE_TEST_OK conditional_choices learned_predictions policy_influence human_only exact_Adam_resume bounded_snapshots\n";
    std::cout<<"BOARD_TEST_OK chess_perft_8902 mate castle en_passant promotions draughts_max_capture flying_king go_ko_suicide_area fresh_models real_live_gradients terminal_outcome_learning\n";
}
} // namespace arcade
