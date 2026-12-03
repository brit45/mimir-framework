'use strict';
(() => {
  const vscode=acquireVsCodeApi(),$=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
  const saved=vscode.getState() || {};
  const options={boxes:true,masks:true,skeletons:true,faces:true,relations:true,labels:true,...saved.layers};
  const hidden=new Set(saved.hidden || []);let selected=saved.selected ?? -1,zoom=saved.zoom || 'fit',activeTab=saved.activeTab || 'overview',item=null,player=null,width=1,height=1,currentTime=0,renderGeneration=0;
  const identity=AnnotationOverlays.palette();
  const color=e=>e.track?.id?identity(String(e.track.id)):AnnotationOverlays.roleColor(e.role || 'point');
  const valid=p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&v>=0&&v<=1);
  const pointRole=p=>p.role || (p.facial_feature?'détail facial':/^(tête|tete|head)(\s|$)/i.test(p.name)?'tête':/^(main|hand)(\s|$)/i.test(p.name)?'saisie':/^(pied|foot)(\s|$)/i.test(p.name)?'support':/^(hanche|hanches|bassin|pelvis|hip|épaule|epaule|coude|poignet|genou|cheville|cou)(\s|$)/i.test(p.name)?'articulation majeure':'point');
  const store=()=>vscode.setState({zoom,layers:options,hidden:[...hidden],selected,activeTab});
  const element=(tag,text,className)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=String(text);if(className)e.className=className;return e;};
  const svg=(tag,attrs={},text)=>{const e=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));if(text!==undefined)e.textContent=String(text);return e;};
  const px=p=>[p[0]*width,p[1]*height];
  const visible=(e,i)=>!hidden.has(i);
  function message(text,error=false){$('message').textContent=text || '';$('message').hidden=!text;$('message').classList.toggle('error',error);}
  const tabs=['overview','entities','relations'];
  function selectTab(name,focus=false){
    activeTab=name;
    for(const tab of tabs){const button=$(`tab-${tab}`),panel=$(`panel-${tab}`),active=tab===name;button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;panel.hidden=!active;}
    store();if(focus)$(`tab-${name}`).focus();
  }
  for(const tab of tabs){$(`tab-${tab}`).onclick=()=>selectTab(tab);$(`tab-${tab}`).onkeydown=event=>{
    const index=tabs.indexOf(tab);let next=null;
    if(event.key==='ArrowRight')next=(index+1)%tabs.length;else if(event.key==='ArrowLeft')next=(index+tabs.length-1)%tabs.length;else if(event.key==='Home')next=0;else if(event.key==='End')next=tabs.length-1;
    if(next!==null){event.preventDefault();selectTab(tabs[next],true);}
  };}
  selectTab(tabs.includes(activeTab)?activeTab:'overview');
  for(const [key,label] of Object.entries({boxes:'Boîtes',masks:'Masques',skeletons:'Squelettes',faces:'Visages',relations:'Relations',labels:'Noms'})){
    const l=element('label'),input=element('input');input.type='checkbox';input.checked=options[key];input.dataset.layer=key;input.onchange=()=>{options[key]=input.checked;store();draw();};l.append(input,document.createTextNode(label));$('layers').append(l);
  }
  $('open-dataset').onclick=()=>vscode.postMessage({type:'openDataset'});$('open-json').onclick=()=>vscode.postMessage({type:'openJson'});$('refresh').onclick=()=>vscode.postMessage({type:'refresh'});
  $('fit').onclick=()=>{zoom='fit';store();resize();};$('zoom-reset').onclick=()=>{zoom=1;store();resize();};
  const scale=direction=>{if(zoom==='fit')zoom=Math.min(($('viewport').clientWidth-32)/width,($('viewport').clientHeight-32)/height,1);zoom=Math.max(.02,Math.min(10,zoom*(direction>0?1.25:.8)));store();resize();};
  $('zoom-in').onclick=()=>scale(1);$('zoom-out').onclick=()=>scale(-1);
  $('all-entities').onclick=()=>{hidden.clear();store();renderEntities();draw();};
  function resize(){if(!item || ['text','audio'].includes(item.kind))return;const viewport=$('viewport');let factor=zoom==='fit'?Math.min(Math.max(100,viewport.clientWidth-32)/width,Math.max(150,viewport.clientHeight-32)/height,1):zoom;
    $('stage').style.width=Math.max(1,width*factor)+'px';$('stage').style.height=Math.max(1,height*factor)+'px';$('zoom-reset').textContent=Math.round(factor*100)+' %';}
  new ResizeObserver(resize).observe($('viewport'));
  function label(group,x,y,text,fill){if(!options.labels)return;const node=svg('text',{x,y,fill,'font-size':Math.max(width,height)/100,'paint-order':'stroke',stroke:'#151820','stroke-width':Math.max(width,height)/450,'stroke-linejoin':'round'},text);group.append(node);}
  function arrow(group,a,b,fill){if(!valid(a)||!valid(b))return;const [x1,y1]=px(a),[x2,y2]=px(b),size=Math.max(width,height)/100;const angle=Math.atan2(y2-y1,x2-x1);
    group.append(svg('line',{x1,y1,x2,y2,stroke:fill,'stroke-width':Math.max(width,height)/450}));
    group.append(svg('path',{d:`M${x2},${y2} L${x2-size*Math.cos(angle-.45)},${y2-size*Math.sin(angle-.45)} L${x2-size*Math.cos(angle+.45)},${y2-size*Math.sin(angle+.45)} Z`,fill}));}
  function draw(){
    if(!item)return;if(item.kind==='text'){renderText();return;}const root=$('overlay');if(!root)return;root.replaceChildren();let bones=0,placed=0;
    const entities=item.annotation.entities || [],weight=Math.max(width,height)/500;
    entities.forEach((entity,i)=>{if(!entity || !visible(entity,i))return;const c=color(entity),g=svg('g',{'data-entity':i,class:i===selected?'selected':''});root.append(g);
      if(options.masks){const mask=entity.mask;if(Array.isArray(mask?.points)&&mask.points.length>=3&&mask.points.every(valid))g.append(svg('polygon',{points:mask.points.map(p=>px(p).join(',')).join(' '),fill:c,'fill-opacity':.18,stroke:c,'stroke-width':weight,'data-kind':'mask'}));
        if(item.masks[i])g.append(svg('image',{href:item.masks[i],x:0,y:0,width,height,opacity:.35,'data-kind':'mask-image'}));}
      if(options.boxes && Array.isArray(entity.bbox)&&entity.bbox.length===4 && entity.bbox.every(Number.isFinite)){const [x1,y1,x2,y2]=entity.bbox;if(x1>=0&&y1>=0&&x2<=1&&y2<=1&&x2>x1&&y2>y1){g.append(svg('rect',{x:x1*width,y:y1*height,width:(x2-x1)*width,height:(y2-y1)*height,stroke:c,'stroke-width':weight,class:'entity-bounds','data-kind':'bbox'}));label(g,x1*width+3,y1*height-5,entity.id || `Entité ${i+1}`,c);}}
      const points=Array.isArray(entity.skeleton?.points)?entity.skeleton.points:[],byName=new Map(points.filter(p=>p&&typeof p.name==='string').map(p=>[p.name,p]));
      if(options.faces)for(const mesh of AnnotationSkeleton.faceMeshes(entity.skeleton))for(const triangle of mesh.triangles)g.append(svg('polygon',{points:triangle.vertices.map(p=>px(p).join(',')).join(' '),fill:AnnotationOverlays.roleColor('détail facial'),'fill-opacity':.15,stroke:AnnotationOverlays.roleColor('détail facial'),'stroke-width':weight*.5,'data-kind':'face'}));
      if(options.skeletons){
        const line=(a,b)=>{if(!valid(a)||!valid(b))return;g.append(svg('line',{x1:a[0]*width,y1:a[1]*height,x2:b[0]*width,y2:b[1]*height,stroke:c,'stroke-width':weight,'data-kind':'bone'}));++bones;};
        for(const edge of entity.skeleton?.edges || [])line(byName.get(edge.from)?.position,byName.get(edge.to)?.position);
        for(const p of points){if(!p || !valid(p.position) || (!options.faces && pointRole(p)==='détail facial'))continue;
          const parent=byName.get(p.parent);line(parent?.position,p.position);const fill=AnnotationOverlays.roleColor(pointRole(p));const [x,y]=px(p.position);++placed;
          g.append(svg('circle',{cx:x,cy:y,r:weight*1.6,fill,stroke:'#151820','stroke-width':weight*.3,'data-kind':'point','data-point':p.name}));
          label(g,x+weight*3,y-weight*2,p.name+(AnnotationSkeleton.stanceLabel(p)?' · '+AnnotationSkeleton.stanceLabel(p):''),fill);
          if(p.direction)arrow(g,p.direction.from,p.direction.to,fill);
          for(const id of p.entities || []){const other=entities.find(e=>e.id===id),index=entities.indexOf(other),bounds=AnnotationOverlays.bounds(other);if(other && visible(other,index)&&bounds)arrow(g,p.position,[(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2],fill);}
        }
      }
    });
    if(options.relations){const paths=AnnotationOverlays.relationPaths(entities,item.annotation.relations || [],{x:0,y:0,w:width,h:height},e=>visible(e,entities.indexOf(e)));
      for(const path of paths){const c=color(path.subject),g=svg('g',{'data-kind':'relation'});root.append(g);g.append(svg('path',{d:`M${path.start.x},${path.start.y} Q${path.control.x},${path.control.y} ${path.end.x},${path.end.y}`,fill:'none',stroke:c,'stroke-width':weight}));
        arrow(g,[(path.control.x)/width,path.control.y/height],[path.end.x/width,path.end.y/height],c);label(g,path.label.x,path.label.y,path.text,c);}}
    root.dataset.bones=String(bones);root.dataset.points=String(placed);vscode.postMessage({type:'rendered',media:item.mediaKey,kind:item.kind,width,height,bones,points:placed});$('media-status').textContent=`${width} × ${height} · ${placed} points placés · ${bones} liaisons visibles${item.dirty?' · JSON non enregistré':''}`;
  }
  function renderText(){const text=item.text || '',chars=Array.from(text),spans=(item.annotation.entities || []).map((e,i)=>({e,i,span:e.text_span})).filter(({i,span})=>!hidden.has(i)&&span&&Number.isInteger(span.start)&&Number.isInteger(span.end)&&span.start>=0&&span.end>span.start&&span.end<=chars.length);
    const cuts=[...new Set([0,chars.length,...spans.flatMap(({span})=>[span.start,span.end])])].sort((a,b)=>a-b);$('text').replaceChildren();
    for(let i=1;i<cuts.length;++i){const start=cuts[i-1],end=cuts[i],active=spans.filter(({span})=>span.start<=start&&span.end>=end),piece=chars.slice(start,end).join('');
      if(active.length){const mark=element('mark',piece);mark.title=active.map(({e})=>e.phrase || e.id).join(' · ');mark.dataset.entities=active.map(({i})=>i).join(',');$('text').append(mark);}else $('text').append(document.createTextNode(piece));}
    $('media-status').textContent=`${chars.length} caractères Unicode · ${spans.length} passages annotés${item.dirty?' · JSON non enregistré':''}`;
  }
  function details(index){selected=index;store();const e=item.annotation.entities[index];$('details-section').hidden=!e;if(!e)return;$('entity-title').textContent=e.id || `Entité ${index+1}`;const target=$('entity-details');target.replaceChildren();
    target.append(element('p',e.phrase || ''),element('p',e.role || '','muted'));if(e.track)target.append(element('p','Suivi : '+(e.track.name || e.track.id),'muted'));
    if(e.ocr)target.append(element('pre',JSON.stringify(e.ocr,null,2)));if(e.text_span)target.append(element('pre',JSON.stringify(e.text_span,null,2)));
    if(e.skeleton){target.append(element('p','Squelette : '+(e.skeleton.name || 'sans nom')));const table=element('table',undefined,'point-list');
      for(const p of e.skeleton.points || []){const row=element('tr');row.append(element('td',p.name),element('td',(valid(p.position)?p.position.map(v=>v.toFixed(4)).join(', '):'Non placé')+'\n'+pointRole(p)+(p.parent?'\n← '+p.parent:'')));table.append(row);}target.append(table);}
    const extra=element('details'),summary=element('summary','Données complètes de l’entité');extra.append(summary,element('pre',JSON.stringify(e,null,2)));target.append(extra);selectTab('entities');draw();renderEntities();}
  function renderEntities(){const target=$('entities');target.replaceChildren();(item.annotation.entities || []).forEach((e,i)=>{const row=element('div',undefined,'entity');row.setAttribute('aria-current',String(i===selected));const check=element('input');check.type='checkbox';check.checked=!hidden.has(i);check.setAttribute('aria-label','Afficher '+(e.id || `entité ${i+1}`));check.onchange=()=>{check.checked?hidden.delete(i):hidden.add(i);store();draw();};
      const swatch=element('span',undefined,'swatch');swatch.style.backgroundColor=color(e);const button=element('button',(e.id || `Entité ${i+1}`)+(e.phrase?' — '+e.phrase:''));button.onclick=()=>details(i);row.append(check,swatch,button);target.append(row);});}
  function renderSegments(){const segments=item.annotation.segments || [];const target=$('segments');target.replaceChildren();target.hidden=!segments.length;
    for(const segment of segments){const button=element('button',`${segment.start}–${segment.end} s · ${segment.text || ''}`);button.dataset.start=String(segment.start);button.dataset.end=String(segment.end);button.onclick=()=>{if(player && Number.isFinite(segment.start)){player.currentTime=segment.start;player.play().catch(()=>{});}};target.append(button);}}
  function timeline(){currentTime=player?.currentTime || 0;for(const button of $('segments').children)button.classList.toggle('active',currentTime>=Number(button.dataset.start)&&currentTime<Number(button.dataset.end));}
  function render(data){
    const generation=++renderGeneration;const previousMedia=item?.mediaKey,previousTime=player?.currentTime || 0;item=data;message(item.warnings.join('\n'));$('filename').textContent=item.name;$('open-json').disabled=!item.hasAnnotation;
    const identity=item.annotation.identity,name=typeof identity?.name==='string'?identity.name.trim():'',work=typeof identity?.work==='string'?identity.work.trim():'';
    $('identity-card').hidden=!name;$('identity-name').textContent=name;$('identity-work').textContent=work?`Œuvre / contexte : ${work}`:'';$('identity-work').hidden=!work;
    $('caption').textContent=item.annotation.captions?.primary || 'Description vide';const alternatives=item.annotation.captions?.alternatives || [];$('alternatives').hidden=!alternatives.length;$('alternative-list').replaceChildren(...alternatives.map(a=>element('p',a)));
    const points=(item.annotation.entities || []).flatMap(e=>e.skeleton?.points || []);$('summary').textContent=`${item.annotation.entities.length} entités · ${points.length} points · ${points.filter(p=>!valid(p.position)).length} non placés`;
    $('metadata').textContent=JSON.stringify({relations:item.annotation.relations || [],attributes:item.annotation.attributes || [],lighting:item.annotation.lighting,composition:item.annotation.composition,quality:item.annotation.quality},null,2);
    $('stage').replaceChildren();$('stage').style.width='';$('stage').style.height='';$('stage').hidden=item.kind==='text' || !item.media;$('text').hidden=item.kind!=='text';$('empty').hidden=!!item.media;$('empty').textContent='Média introuvable — consultez les annotations ou ouvrez le JSON.';player=null;
    if(item.media && item.kind!=='text'){
      const media=element(item.kind==='image'?'img':item.kind);media.src=item.media;
      if(item.kind==='image'){media.alt=item.annotation.captions?.primary || item.name;media.onload=()=>{if(generation!==renderGeneration)return;width=media.naturalWidth;height=media.naturalHeight;resize();overlay();draw();};}
      else {media.controls=true;media.preload='metadata';player=media;media.ontimeupdate=timeline;media.onloadedmetadata=()=>{if(generation!==renderGeneration)return;if(item.mediaKey===previousMedia && previousTime<media.duration)media.currentTime=previousTime;if(item.kind==='video'){width=media.videoWidth;height=media.videoHeight;resize();overlay();draw();}};}
      media.onerror=()=>{if(generation!==renderGeneration)return;message('Ce média ne peut pas être décodé par VS Code. Le format ou le codec peut ne pas être pris en charge. Les annotations restent disponibles.',true);};
      $('stage').append(media);if(item.kind==='audio'){$('stage').style.width='100%';$('stage').style.margin='16px 0';}
    }
    renderEntities();renderSegments();if(item.annotation.entities[selected])details(selected);else {$('details-section').hidden=true;draw();}
    if(item.kind==='text')renderText();if(item.kind==='audio')$('media-status').textContent='Audio · segments temporels consultables';
  }
  function overlay(){let root=$('overlay');if(root)root.remove();root=svg('svg',{id:'overlay',viewBox:`0 0 ${width} ${height}`,width,height,'aria-label':'Annotations superposées'});$('stage').append(root);}
  window.addEventListener('message',event=>{const messageData=event.data;if(messageData?.type==='item')render(messageData.item);else if(messageData?.type==='error'){
    ++renderGeneration;item=null;player=null;$('stage').replaceChildren();$('text').replaceChildren();$('entities').replaceChildren();for(const id of ['caption','summary','metadata','segments','media-status','alternative-list','identity-name','identity-work'])$(id).replaceChildren();$('identity-card').hidden=true;$('alternatives').hidden=true;$('segments').hidden=true;$('details-section').hidden=true;$('open-json').disabled=!messageData.hasSource;message(messageData.message,true);}});
  vscode.postMessage({type:'ready'});
})();
