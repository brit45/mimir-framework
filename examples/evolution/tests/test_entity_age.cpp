#include "../entity_age.hpp"
#include <iostream>
#include <limits>
using namespace evolution;
int main(){
    auto check=[](bool ok){if(!ok)throw std::runtime_error("Age conversion failure");};
    EntityAge age;check(EntityAge::format(0)=="0 a 0 mois 0 j 0 h 0 min 0 s");
    double value=EntityAge::year+2*EntityAge::month+3*EntityAge::day+4*3600+5*60+6;
    check(EntityAge::format(value)=="1 a 2 mois 3 j 4 h 5 min 6 s");
    age.advance(.05,86400,false);check(std::abs(age.seconds-4320)<1.e-8&&age.postnatalSeconds==0);
    age.advance(.05,86400,true);check(std::abs(age.seconds-8640)<1.e-8&&age.postnatalSeconds==4320);
    auto json=age.json(86400);check(json["seconds"]==8640&&std::abs(json["days"].get<double>()-.1)<1.e-8);
    for(double invalid:{0.,-1.,std::numeric_limits<double>::infinity()}){bool rejected=false;try{age.advance(1,invalid,false);}catch(const std::invalid_argument&){rejected=true;}check(rejected);}
    std::cout<<"ENTITY_AGE_OK all_units scale postnatal invalid_values\n";
}
