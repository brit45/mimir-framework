#pragma once
#include <stdexcept>
#include <string>
#include <string_view>
namespace evolution {
// NCBI tables 1, 2, 11. T,C,A,G ordering at each codon position.
inline bool supportedGeneticCode(int code){return code==1||code==2||code==11;}
inline char translateCodon(const std::string& codon,int code=1) {
    if(!supportedGeneticCode(code))throw std::invalid_argument("Code genetique non pris en charge : "+std::to_string(code));
    constexpr std::string_view bases="TCAG";
    constexpr std::string_view standard="FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
    constexpr std::string_view mitochondrial="FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG";
    if(codon.size()!=3)throw std::invalid_argument("Codon incomplet.");
    auto a=bases.find(codon[0]),b=bases.find(codon[1]),c=bases.find(codon[2]);
    if(a==bases.npos||b==bases.npos||c==bases.npos)throw std::invalid_argument("Codon ambigu.");
    return (code==2?mitochondrial:standard)[a*16+b*4+c];
}
inline bool initiationCodon(const std::string& codon,int code=1) {
    if(!supportedGeneticCode(code))throw std::invalid_argument("Code genetique non pris en charge.");
    if(code==1)return codon=="ATG"||codon=="CTG"||codon=="TTG";
    if(code==2)return codon=="ATT"||codon=="ATC"||codon=="ATA"||codon=="ATG"||codon=="GTG";
    return codon=="TTG"||codon=="CTG"||codon=="ATT"||codon=="ATC"||codon=="ATA"||codon=="ATG"||codon=="GTG";
}
} // namespace evolution
