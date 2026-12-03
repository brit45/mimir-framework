(function(root,factory){
  if(typeof module==='object' && module.exports)module.exports=factory();
  else root.AnnotationCursors=factory();
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const resize=['nwse','nesw','nwse','nesw','ns','ew','ns','ew'];
  const hand='<path d="M4 14V7a1 1 0 0 1 2 0V3a1 1 0 0 1 2 0v3-4a1 1 0 0 1 2 0v4-3a1 1 0 0 1 2 0v4-1a1 1 0 0 1 2 0v5l-3 4H7z"/>';
  const foot='<path d="M5 14c-2-1-2-3 0-5l3-6c1-2 4-2 5 0s0 4-1 5l-3 6z"/>';
  const origin='<rect x="1" y="11" width="4" height="4" fill="#73e6ff"/>';
  const tip='<path d="M1 5h5V1m0 4L1 10" stroke="#73e6ff"/>';
  const tools={
    box:['Boîte rectangulaire','<rect x="2" y="3" width="12" height="10" stroke-dasharray="3 2"/>'],
    'mask-decor':['Masque de décor','<path d="M2 12 3 3 9 1 14 8 10 14z"/>'],
    'mask-track':['Masque du personnage suivi','<circle cx="8" cy="4" r="3"/><path d="M2 15v-3a6 5 0 0 1 12 0v3z"/>'],
    'mask-ocr':['Zone de texte · OCR','<path d="M2 4V1h3m6 0h3v3m0 8v3h-3m-6 0H2v-3M5 5h6M8 5v7"/>'],
    joint:['Point du squelette','<path d="m2 13 6-5 6 5M8 8V2"/><circle cx="8" cy="8" r="3" fill="#73e6ff"/>'],
    face:['Repères du visage','<ellipse cx="8" cy="8" rx="6" ry="7"/><path d="M4 5h1m6 0h1M8 6v3M5 11q3 3 6 0"/>'],
    hand:['Point de la main',hand],foot:['Point du pied',foot],
    'hand-origin':['Main · départ au poignet',hand+origin],
    'hand-tip':['Main · direction vers les doigts',hand+tip],
    'foot-origin':['Pied · départ au talon',foot+origin],
    'foot-tip':['Pied · direction vers les orteils',foot+tip]
  };
  const native={default:['default','Sélection'],wait:['wait','Chargement en cours'],grab:['grab','Déplacer le repère ou la boîte'],grabbing:['grabbing','Déplacement en cours'],select:['pointer','Sélectionner le masque']};
  const cache=new Map();
  function appearance(key){
    if(cache.has(key))return cache.get(key);
    let result;
    if(tools[key]){
      // Small SVGs stay within browser cursor limits; the crosshair hotspot is (6,6).
      const svg='<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'+
        '<path d="M6 0v12M0 6h12" fill="none" stroke="#102033" stroke-width="3"/>'+
        '<path d="M6 0v12M0 6h12" fill="none" stroke="white"/>'+
        '<rect x="13" y="13" width="18" height="18" rx="3" fill="#102033" stroke="white"/>'+
        '<g transform="translate(14 14)" fill="none" stroke="white" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round">'+tools[key][1]+'</g></svg>';
      result={key,label:tools[key][0],cursor:'url("data:image/svg+xml,'+encodeURIComponent(svg)+'") 6 6, crosshair',drawing:true};
    }else if(key.startsWith('resize-') && resize.includes(key.slice(7))){
      result={key,label:'Redimensionner la boîte',cursor:key.slice(7)+'-resize',drawing:false};
    }else{
      if(!native[key])key='default';
      result={key,label:native[key][1],cursor:native[key][0],drawing:false};
    }
    Object.freeze(result);cache.set(key,result);return result;
  }
  function maskKey(mask){return 'mask-'+(['track','ocr'].includes(mask?.kind)?mask.kind:'decor');}
  function resolve(state){
    if(state.busy)return 'wait';
    if(!state.enabled)return 'default';
    const g=state.gesture;
    if(g){
      if(g.type==='mask')return maskKey(g);
      if(g.type==='new')return 'box';
      if(g.type==='resize')return 'resize-'+resize[g.handle];
      if(['move','joint','direction'].includes(g.type))return 'grabbing';
    }
    if(state.inside===false)return 'default';
    if(state.mask)return maskKey(state.mask);
    const target=state.target;
    if(target){
      if(target.direction)return (target.marker==='hand'?'hand':'foot')+(target.from?'-tip':'-origin');
      if(target.face)return 'face';
      return ['hand','foot'].includes(target.marker)?target.marker:'joint';
    }
    if(state.forceDraw && state.boxes)return 'box';
    const hit=state.hit;
    if(hit){
      if(hit.type==='resize')return 'resize-'+resize[hit.handle];
      if(['joint','direction','move'].includes(hit.type))return 'grab';
      if(hit.type==='mask')return 'select';
      if(hit.type==='new' && state.boxes)return 'box';
    }
    return 'default';
  }
  return {resolve,appearance};
});
