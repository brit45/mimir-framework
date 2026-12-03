#pragma once
#include "simulation.hpp"
#include <deque>

namespace evolution {
// Plain ASCII base buffer. Wrapping/codon gaps belong to rendering, never DNA.
class SequenceEditor {
    struct State {std::string text;size_t caret,anchor;};
    std::deque<State> undoStack,redoStack;
    void checkpoint() {
        undoStack.push_back({text,caret,anchor});if(undoStack.size()>100)undoStack.pop_front();redoStack.clear();
    }
    void restore(const State& s){text=s.text;caret=s.caret;anchor=s.anchor;reveal();}
public:
    static constexpr size_t columns=72,rows=3;
    std::string text;
    size_t caret=0,anchor=0,topRow=0;
    explicit SequenceEditor(const std::string& initial=""){set(initial);}
    size_t begin() const {return std::min(caret,anchor);}
    size_t end() const {return std::max(caret,anchor);}
    bool selected() const {return caret!=anchor;}
    std::string selection() const {return text.substr(begin(),end()-begin());}
    void reveal() {
        size_t row=caret/columns;
        if(row<topRow)topRow=row;
        if(row>=topRow+rows)topRow=row-rows+1;
    }
    void set(const std::string& value) {
        auto clean=sequenceText(value);text=std::move(clean);caret=text.size();anchor=caret;topRow=0;
        undoStack.clear();redoStack.clear();reveal();
    }
    void selectAll(){anchor=0;caret=text.size();reveal();}
    void place(size_t pos,bool extend=false){caret=std::min(pos,text.size());if(!extend)anchor=caret;reveal();}
    void move(long long amount,bool extend=false) {
        if(!extend && selected() && (amount==-1 || amount==1)){place(amount<0?begin():end());return;}
        auto pos=std::clamp(static_cast<long long>(caret)+amount,0LL,static_cast<long long>(text.size()));place(static_cast<size_t>(pos),extend);
    }
    void insert(const std::string& value) {
        auto clean=sequenceText(value);if(clean.empty())return;
        checkpoint();auto pos=begin();text.replace(pos,end()-pos,clean);caret=anchor=pos+clean.size();reveal();
    }
    void erase(bool backward) {
        if(!selected() && (backward?caret==0:caret==text.size()))return;
        checkpoint();
        if(selected()){auto pos=begin();text.erase(pos,end()-pos);caret=anchor=pos;}
        else if(backward){text.erase(--caret,1);anchor=caret;}
        else text.erase(caret,1);
        reveal();
    }
    void replaceAll(const std::string& value) {
        auto clean=sequenceText(value);if(clean==text)return;
        checkpoint();text=std::move(clean);caret=anchor=text.size();topRow=0;reveal();
    }
    void clear(){if(text.empty())return;checkpoint();text.clear();caret=anchor=topRow=0;}
    void undo(){if(undoStack.empty())return;redoStack.push_back({text,caret,anchor});auto s=undoStack.back();undoStack.pop_back();restore(s);}
    void redo(){if(redoStack.empty())return;undoStack.push_back({text,caret,anchor});auto s=redoStack.back();redoStack.pop_back();restore(s);}
    void scroll(int delta){const auto last=text.size()/columns;topRow=static_cast<size_t>(std::clamp(static_cast<long long>(topRow)+delta,0LL,static_cast<long long>(last)));}
};
} // namespace evolution
