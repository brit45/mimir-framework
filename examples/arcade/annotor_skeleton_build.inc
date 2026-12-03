// Member implementation for ArticulatedWorld. The Annotor sidecar is immutable.
void buildAnnotor(){
    const auto& sk=annotorSource.at("skeleton");require(sk.contains("points") && sk.at("points").is_array(),"Annotor : skeleton.points manquant");
    const auto& ps=sk.at("points");require(!ps.empty() && ps.size()<=256,"Annotor : nombre de points invalide");
    std::map<std::string,int> named,physical;std::vector<int> sourceIndices;
    auto facial=[](const json& p){return p.contains("facial_feature") || annotorJointRole(p)=="détail facial";};
    auto placed=[](const json& p){return p.contains("position") && !p.at("position").is_null();};
    for(size_t i=0;i<ps.size();++i){const auto& p=ps[i];require(p.is_object() && p.contains("name") && p.at("name").is_string(),"Annotor : nom de point invalide");auto name=p.at("name").get<std::string>();require(!name.empty() && named.emplace(name,int(i)).second,"Annotor : nom de point duplique");
        if(placed(p)){const auto& pos=p.at("position");require(pos.is_array() && pos.size()==2,"Annotor : position 2D invalide");for(const auto& v:pos)require(v.is_number() && std::isfinite(v.get<double>()) && v.get<double>()>=0 && v.get<double>()<=1,"Annotor : coordonnee hors image");}
        if(!facial(p) && placed(p)){physical.emplace(name,int(sourceIndices.size()));sourceIndices.push_back(int(i));}}
    require(sourceIndices.size()>=3 && sourceIndices.size()<=maxPoints,"Annotor : squelette physique incomplet ou trop grand");
    std::vector<int> parents(ps.size(),-1);
    for(size_t i=0;i<ps.size();++i){if(!ps[i].contains("parent") || ps[i].at("parent").is_null())continue;
        require(ps[i].at("parent").is_string(),"Annotor : parent invalide");auto it=named.find(ps[i].at("parent").get<std::string>());require(it!=named.end(),"Annotor : parent absent");parents[i]=it->second;}
    for(size_t i=0;i<ps.size();++i){std::set<int> seen;for(int p=int(i);p>=0;p=parents[p])require(seen.insert(p).second,"Annotor : cycle dans les parents");}
    int roots=0;std::vector<int> parent(sourceIndices.size(),-1);std::vector<std::vector<int>> children(sourceIndices.size());
    for(size_t i=0;i<sourceIndices.size();++i){int source=sourceIndices[i],up=parents[source];if(up<0){rootIndex=int(i);++roots;}
        else {auto it=physical.find(ps[up].at("name").get<std::string>());require(it!=physical.end(),"Annotor : parent physique non positionne");parent[i]=it->second;children[parent[i]].push_back(int(i));}}
    require(roots==1,"Annotor : un seul arbre physique enracine est requis");
    json settings=sk.value("physics",json::object());require(settings.is_object(),"Annotor : physics doit etre un objet");
    if(settings.contains("root"))require(settings.at("root")==ps[sourceIndices[rootIndex]].at("name"),"Annotor : physics.root doit etre la racine parent=null");
    for(size_t i=0;i<sourceIndices.size();++i){const auto& p=ps[sourceIndices[i]];if(annotorJointRole(p)=="support")feet.push_back(int(i));}
    if(apodal() && feet.empty())for(size_t i=0;i<sourceIndices.size();++i)feet.push_back(int(i));
    require(!feet.empty() && (apodal() || int(feet.size())==legCount()),"Annotor : roles support incompatibles avec la morphologie choisie");
    double minY=1,maxY=0;for(int source:sourceIndices)minY=std::min(minY,ps[source].at("position")[1].get<double>());
    for(int f:feet)maxY=std::max(maxY,ps[sourceIndices[f]].at("position")[1].get<double>());
    double imageW=annotorSource.at("width"),imageH=annotorSource.at("height"),height=settings.value("height_m",1.7);
    require((maxY>minY || settings.contains("scale_m_per_pixel")) && std::isfinite(height) && height>=.3 && height<=3,"Annotor : echelle physique invalide");
    double scale=settings.contains("scale_m_per_pixel")?settings.at("scale_m_per_pixel").get<double>():height/((maxY-minY)*imageH);
    require(std::isfinite(scale) && scale>0 && scale<1,"Annotor : echelle en metres/pixel invalide");
    double originX=ps[sourceIndices[rootIndex]].at("position")[0].get<double>()*imageW;
    for(size_t i=0;i<sourceIndices.size();++i){const auto& p=ps[sourceIndices[i]];auto name=p.at("name").get<std::string>(),role=annotorJointRole(p);
        double mass=int(i)==rootIndex?2:role=="tête"?.4:role=="support"?.15:role=="saisie"?.10:name=="torse"?1.5:.20;
        double r=role=="support"?.035:role=="tête"?.07:.025;
        if(settings.contains("points") && settings.at("points").contains(name)){auto cfg=settings.at("points").at(name);mass=cfg.value("mass",mass);r=cfg.value("radius",r);}
        require(std::isfinite(mass) && mass>0 && mass<=100 && std::isfinite(r) && r>0 && r<=.2,"Annotor : masse ou rayon invalide");
        float px=float((p.at("position")[0].get<double>()*imageW-originX)*scale),py=float((maxY-p.at("position")[1].get<double>())*imageH*scale+.035);
        addPoint(px,py,float(mass),float(r));pointNames.push_back(name);if(role=="tête")headIndex=int(i);}
    std::set<std::pair<int,int>> links;
    auto link=[&](int a,int b){auto pair=std::minmax(a,b);if(!links.emplace(pair.first,pair.second).second)return;require(norm(position[a]-position[b])>.0001f,"Annotor : os de longueur nulle");addBone(a,b);};
    for(size_t i=0;i<parent.size();++i)if(parent[i]>=0)link(parent[i],int(i));
    if(sk.contains("edges")){require(sk.at("edges").is_array(),"Annotor : edges invalide");for(const auto& e:sk.at("edges")){auto from=e.at("from").get<std::string>(),to=e.at("to").get<std::string>();require(named.count(from) && named.count(to),"Annotor : liaison vers un point absent");if(physical.count(from) && physical.count(to))link(physical.at(from),physical.at(to));}}
    require(!children[rootIndex].empty(),"Annotor : racine sans liaison");trunkIndex=children[rootIndex].front();
    if(physical.count("torse"))trunkIndex=physical.at("torse");
    if(settings.contains("trunk")){auto name=settings.at("trunk").get<std::string>();require(physical.count(name),"Annotor : physics.trunk absent");trunkIndex=physical.at(name);}
    require(trunkIndex!=rootIndex && norm(position[trunkIndex]-position[rootIndex])>.0001f,"Annotor : axe du corps invalide");
    for(size_t i=0;i<sourceIndices.size();++i){const auto& p=ps[sourceIndices[i]];std::string role=annotorJointRole(p);bool active=role=="articulation majeure";
        int reference=parent[i];if(reference<0)reference=trunkIndex;
        for(int child:children[i]){if(child==reference)continue;auto u=position[reference]-position[i],v=position[child]-position[i];require(norm(u)>.0001f && norm(v)>.0001f,"Annotor : angle articulaire degenere");
            float center=std::atan2(u.x*v.y-u.y*v.x,dot(u,v));double half=active?.95:.002,torque=active?2:0;
            std::string name=pointNames[i]+(children[i].size()>1?" → "+pointNames[child]:"");
            if(settings.contains("joints") && settings.at("joints").contains(name)){auto cfg=settings.at("joints").at(name);half=cfg.value("half_range",half);torque=cfg.value("max_torque",torque);}
            require(std::isfinite(half) && half>=.002 && half<=3.14 && std::isfinite(torque) && torque>=0 && torque<=100,"Annotor : limites de simulation invalides");
            joints.push_back({reference,int(i),child,center,float(half),active?float(torque):0,name,active && torque>0});}}
    require(joints.size()<=maxJoints && std::any_of(joints.begin(),joints.end(),[](auto j){return j.actuated;}),"Annotor : trop d'articulations ou aucun moteur");
    auto axis=position[trunkIndex]-position[rootIndex];restAxis=std::atan2(axis.y,axis.x);
}
