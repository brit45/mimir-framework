'use strict';
(function(root) {
  const human=[['bassin',null],['torse','bassin'],['cou','torse'],['tête','cou'],
    ...['gauche','droite'].flatMap(side=>{
      const masculine=side==='droite'?'droit':side;
      return [[`épaule ${side}`,'torse'],[`coude ${masculine}`,`épaule ${side}`],[`poignet ${masculine}`,`coude ${masculine}`],[`main ${side}`,`poignet ${masculine}`],
        [`hanche ${side}`,'bassin'],[`genou ${masculine}`,`hanche ${side}`],[`cheville ${side}`,`genou ${masculine}`],[`pied ${masculine}`,`cheville ${side}`]];
    })];
  const role=name=>name==='tête'?'tête':name.startsWith('main ')?'saisie':name.startsWith('pied ')?'support':name==='torse'?'point':'articulation majeure';
  const humanPreset=()=>({name:'humain',points:human.map(([name,parent])=>({name,parent,role:role(name),position:null,...(name.startsWith('main ')?{marker:'hand'}:name.startsWith('pied ')?{marker:'foot'}:{})}))});
  function upgradeHuman(skeleton) {
    const renames={'hanche':'bassin','bras gauche':'coude gauche','bras droit':'coude droit','jambe gauche':'genou gauche','jambe droite':'genou droit'};
    const names=new Set(skeleton.points.map(p=>p.name));
    const legacy=skeleton.points.some(p=>Object.hasOwn(renames,p.name));
    const rename=name=>Object.hasOwn(renames,name) && !names.has(renames[name])?renames[name]:name;
    const points=skeleton.points.map(p=>({...p,name:rename(p.name),parent:p.parent?rename(p.parent):null,position:p.position?[...p.position]:null,...(p.direction?{direction:copyDirection(p.direction)}:{})}));
    const legacyParents={'cou':'bassin','épaule gauche':'cou','épaule droite':'cou','main gauche':'coude gauche','main droite':'coude droit','pied gauche':'genou gauche','pied droit':'genou droit'};
    for(const definition of humanPreset().points) {
      const existing=points.find(p=>p.name===definition.name);
      if(!existing)points.push(definition);
      else {
        if(legacyParents[existing.name]===existing.parent)existing.parent=definition.parent;
        if(legacy && (!existing.role || existing.role==='point'))existing.role=definition.role;
      }
    }
    return {...skeleton,points,edges:(skeleton.edges || []).map(e=>({...e,from:rename(e.from),to:rename(e.to)}))};
  }
  const facialFeatures=[
    ['eye_left','œil gauche',[.25,-.15]],['eye_right','œil droit',[-.25,-.15]],
    ['nose','nez',[0,0]],['mouth','bouche',[0,.3]],
    ['ear_left','oreille gauche',[.5,0]],['ear_right','oreille droite',[-.5,0]]
  ];
  const topology=[['ear_left','eye_left','nose'],['eye_left','eye_right','nose'],['eye_right','ear_right','nose'],['ear_left','nose','mouth'],['nose','ear_right','mouth']];
  const valid=p=>Array.isArray(p) && p.length===2 && p.every(v=>Number.isFinite(v) && v>=0 && v<=1);
  const stances=Object.freeze({digitigrade:'Digitigrade',plantigrade:'Plantigrade',unguligrade:'Onguligrade'});
  const stanceLabel=point=>Object.hasOwn(stances,point?.stance)?stances[point.stance]:'';
  function markerKind(point) {
    if(['hand','foot','point'].includes(point.marker))return point.marker==='point'?null:point.marker;
    if(/^(main|hand)(\s|$)/i.test(point.name))return 'hand';
    if(/^(pied|foot)(\s|$)/i.test(point.name))return 'foot';
    return point.role==='saisie'?'hand':point.role==='support'?'foot':null;
  }
  const validDirection=d=>Boolean(d && valid(d.from) && valid(d.to) && (d.from[0]!==d.to[0] || d.from[1]!==d.to[1]));
  const copyDirection=d=>d?{...d,from:[...d.from],to:[...d.to]}:undefined;
  function directionGeometry(point,r) {
    if(!validDirection(point.direction))return null;
    const pixel=p=>[r.x+p[0]*r.w,r.y+p[1]*r.h],from=pixel(point.direction.from),to=pixel(point.direction.to);
    return {from,to,angle:Math.atan2(to[1]-from[1],to[0]-from[0]),kind:markerKind(point)};
  }
  function translatedGeometry(position,direction,target) {
    if(!valid(target))throw new Error('Position invalide');
    if(!valid(position) || !validDirection(direction))return {position:[...target]};
    const points=[position,direction.from,direction.to],xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
    const dx=Math.max(-Math.min(...xs),Math.min(1-Math.max(...xs),target[0]-position[0]));
    const dy=Math.max(-Math.min(...ys),Math.min(1-Math.max(...ys),target[1]-position[1]));
    const move=p=>[p[0]+dx,p[1]+dy];
    return {position:move(position),direction:{...direction,from:move(direction.from),to:move(direction.to)}};
  }
  function faceMeshes(skeleton) {
    const groups=new Map(),points=skeleton?.points || [];
    for(const p of points) {
      const feature=facialFeatures.find(([key,label])=>p.facial_feature===key || (!p.facial_feature && p.name===`${p.parent} · ${label}`))?.[0];
      if(!feature || !p.parent || !points.some(head=>head.name===p.parent))continue;
      if(!groups.has(p.parent))groups.set(p.parent,new Map());
      const group=groups.get(p.parent);group.set(feature,group.has(feature)?null:p.position);
    }
    return [...groups].map(([head,group])=>{
      const triangles=[],degenerate=[];
      for(const keys of topology) {
        const vertices=keys.map(key=>group.get(key));if(!vertices.every(valid))continue;
        const [a,b,c]=vertices,area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        if(Math.abs(area)<1e-8){degenerate.push(keys);continue;}
        triangles.push({vertices,area});
      }
      const signs=new Set(triangles.map(t=>Math.sign(t.area)));
      return {head,triangles,degenerate,folded:signs.size>1,placed:facialFeatures.filter(([key])=>valid(group.get(key))).length};
    });
  }
  const api={humanPreset,upgradeHuman,facialFeatures,faceMeshes,markerKind,stances,stanceLabel,validDirection,copyDirection,directionGeometry,translatedGeometry};
  if(typeof module!=='undefined' && module.exports)module.exports=api;else root.AnnotationSkeleton=api;
})(globalThis);
