#pragma once
#include "include/json.hpp"
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace evolution {
// Durations, not calendar dates: a model year is 365.25 days and a month 1/12 year.
struct EntityAge {
    static constexpr double day=86400,year=365.25*day,month=year/12;
    double seconds=0,postnatalSeconds=0;
    void advance(double dt,double scale,bool born){
        if(!std::isfinite(dt)||!std::isfinite(scale)||dt<0||scale<=0||scale>1.e9)
            throw std::invalid_argument("Horloge d'age : duree ou echelle invalide.");
        seconds+=dt*scale;if(born)postnatalSeconds+=dt*scale;
    }
    static std::string format(double value){
        if(!std::isfinite(value)||value<0)throw std::invalid_argument("Age invalide.");
        double years=std::floor(value/year);value-=years*year;
        double months=std::floor(value/month);value-=months*month;
        double days=std::floor(value/day);value-=days*day;
        double hours=std::floor(value/3600);value-=hours*3600;
        double minutes=std::floor(value/60);value-=minutes*60;
        std::ostringstream out;out<<std::fixed<<std::setprecision(0)<<years<<" a "<<months<<" mois "<<days<<" j "<<hours<<" h "<<minutes<<" min "<<std::floor(value)<<" s";
        return out.str();
    }
    nlohmann::json json(double scale=1) const{return {{"seconds",seconds},{"minutes",seconds/60},{"hours",seconds/3600},{"days",seconds/day},{"months",seconds/month},{"years",seconds/year},{"postnatal_seconds",postnatalSeconds},{"formatted",format(seconds)},{"seconds_per_simulation_second",scale},{"origin","founding_cell_or_zygote"},{"calendar","duration_year_365.25_days_month_one_twelfth_year"}};}
};
}
