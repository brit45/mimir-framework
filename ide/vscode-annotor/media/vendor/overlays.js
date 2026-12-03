'use strict';
// Presentation only: colors and visibility never alter annotation JSON.
(function(root) {
  const roles={primary_subject:'#55e6a5',secondary_subject:'#65b5ff',object:'#ffcc66',background:'#b89bff',text:'#ff8aa8',point:'#d8dee9','tête':'#ff785a',support:'#c4e66b',saisie:'#57dfdf','articulation majeure':'#e298ef','détail facial':'#deb79a'};
  function hash(text) {let n=2166136261;for(const c of text){n^=c.codePointAt(0);n=Math.imul(n,16777619);}return n>>>0;}
  function roleColor(role) {return roles[role] || `hsl(${hash(String(role))%360} 75% 70%)`;}
  function palette(initial=[],onChange=()=>{}) {
    const hues=new Map(),used=new Set();
    for(const entry of Array.isArray(initial)?initial.slice(0,10000):[]){
      if(!Array.isArray(entry) || typeof entry[0]!=='string' || !Number.isFinite(entry[1]) || entry[1]<0 || entry[1]>=360 || used.has(entry[1]) || hues.has(entry[0]))continue;
      hues.set(entry[0],entry[1]);used.add(entry[1]);
    }
    return id=>{
      id=String(id);
      if(!hues.has(id)){
        let hue=hash(id)%360;const gap=Math.min(24,120/(used.size+1));
        while([...used].some(h=>Math.min(Math.abs(h-hue),360-Math.abs(h-hue))<gap))hue=(hue+137.508)%360;
        hues.set(id,hue);used.add(hue);onChange([...hues]);
      }
      return `hsl(${hues.get(id)} 80% 67%)`;
    };
  }
  function bounds(entity) {
    if(entity?.mask?.points?.length>=3){const p=entity.mask.points;return [Math.min(...p.map(v=>v[0])),Math.min(...p.map(v=>v[1])),Math.max(...p.map(v=>v[0])),Math.max(...p.map(v=>v[1]))];}
    if(entity?.bbox)return entity.bbox;
    const points=(entity?.skeleton?.points || []).filter(p=>p.position).map(p=>p.position);
    if(points.length)return [Math.min(...points.map(p=>p[0])),Math.min(...points.map(p=>p[1])),Math.max(...points.map(p=>p[0])),Math.max(...points.map(p=>p[1]))];
    return null;
  }
  function relationPaths(entities,relations,r,visible=()=>true) {
    const byId=new Map(entities.map(e=>[e.id,e])),lanes=new Map(),paths=[];
    const pixel=b=>({x:r.x+(b[0]+b[2])/2*r.w,y:r.y+(b[1]+b[3])/2*r.h,w:(b[2]-b[0])*r.w,h:(b[3]-b[1])*r.h});
    function edge(b,t){const dx=t.x-b.x,dy=t.y-b.y,scale=1/Math.max(Math.abs(dx)/Math.max(4,b.w/2),Math.abs(dy)/Math.max(4,b.h/2),1);return {x:b.x+dx*scale,y:b.y+dy*scale};}
    for(const relation of relations){
      if(!relation.predicate?.trim())continue;
      const subject=byId.get(relation.subject),object=byId.get(relation.object),a=bounds(subject),b=bounds(object);
      if(!a || !b || !visible(subject) || !visible(object))continue;
      const p=pixel(a),q=pixel(b),key=JSON.stringify([subject.id,object.id].sort()),lane=lanes.get(key)||0;lanes.set(key,lane+1);
      const dx=q.x-p.x,dy=q.y-p.y,distance=Math.hypot(dx,dy);
      let start,end,control;
      if(subject===object || distance<1){start={x:p.x-8,y:p.y};end={x:p.x+8,y:p.y};control={x:p.x,y:p.y-Math.max(35,p.h/2+25)-lane*18};}
      else {const bend=20+lane*20;control={x:(p.x+q.x)/2-dy/distance*bend,y:(p.y+q.y)/2+dx/distance*bend};start=edge(p,control);end=edge(q,control);}
      const label={x:.25*start.x+.5*control.x+.25*end.x,y:.25*start.y+.5*control.y+.25*end.y};
      paths.push({subject,object,text:relation.predicate,start,end,control,label});
    }
    return paths;
  }
  const api={roles,roleColor,palette,bounds,relationPaths};
  if(typeof module!=='undefined' && module.exports)module.exports=api;else root.AnnotationOverlays=api;
})(globalThis);
