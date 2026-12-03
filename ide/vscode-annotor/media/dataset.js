'use strict';
(()=>{
  const vscode=acquireVsCodeApi(),$=id=>document.getElementById(id);
  let dataset=null,state={profile:'',split:'',folder:'',query:'',page:0,...vscode.getState()},view=null;
  function button(label,action){const b=document.createElement('button');b.textContent=label;b.onclick=action;return b;}
  function select(id,options,current){$(id).replaceChildren(...options.map(([value,label])=>{const option=document.createElement('option');option.value=value;option.textContent=label;return option;}));$(id).value=current;}
  function render(){
    if(!dataset)return;
    if(!dataset.profiles.includes(state.profile))state.profile=dataset.defaultProfile;
    const splits=[...new Set(dataset.entries.filter(e=>e.profile===state.profile).map(e=>e.split))];
    if(!splits.includes(state.split))state.split='';
    select('profile',dataset.profiles.map(p=>[p,p]),state.profile);select('split',[['','Toutes'],...splits.map(p=>[p,p])],state.split);$('query').value=state.query;
    view=AnnotorDataset.browse(dataset,state);state.page=view.page;vscode.setState(state);
    $('breadcrumbs').replaceChildren(button('Dataset',()=>{state.folder='';state.page=0;render();}));
    let path='';for(const part of state.folder.split('/').filter(Boolean)){path+=(path?'/':'')+part;const folder=path;$('breadcrumbs').append(' / ',button(part,()=>{state.folder=folder;state.page=0;render();}));}
    $('rows').replaceChildren();
    const folders=view.rows.filter(entry=>entry.folder),files=view.rows.filter(entry=>!entry.folder);
    if(folders.length){const heading=document.createElement('tr'),label=document.createElement('th');heading.className='group-row';label.colSpan=5;label.scope='rowgroup';label.textContent=`Dossiers (${folders.length})`;heading.append(label);$('rows').append(heading);}
    for(const entry of folders){const row=document.createElement('tr');row.className='folder-row';
      const cells=Array.from({length:5},()=>document.createElement('td'));row.append(...cells);
      cells[0].append(button('📁 '+entry.name,()=>{state.folder=entry.folder;state.page=0;render();}));cells[1].textContent='Dossier';
      $('rows').append(row);
    }
    if(files.length){const heading=document.createElement('tr'),label=document.createElement('th');heading.className='group-row';label.colSpan=5;label.scope='rowgroup';label.textContent=`Fichiers (${files.length})`;heading.append(label);$('rows').append(heading);}
    for(const entry of files){const row=document.createElement('tr'),cells=Array.from({length:5},()=>document.createElement('td'));row.append(...cells);
      cells[0].append(button(entry.name,()=>vscode.postMessage({type:'open',id:entry.id})));cells[1].textContent=entry.kind;cells[2].textContent=entry.split;
      cells[3].textContent=entry.bytes===null?'—':new Intl.NumberFormat('fr').format(entry.bytes)+' o';
      if(entry.annotationUri)cells[4].append(button('JSON',()=>vscode.postMessage({type:'open',id:entry.id,annotation:true})));else cells[4].textContent='—';
      $('rows').append(row);
    }
    $('status').textContent=view.rows.length?`${view.items} élément(s) correspondant(s) · ${view.total} entrée(s) dans ce dossier`:'Aucun élément dans ce dossier ou pour ces filtres.';
    $('page').textContent=`${view.page+1} / ${view.pages}`;$('previous').disabled=view.page===0;$('next').disabled=view.page+1===view.pages;
    vscode.postMessage({type:'datasetRendered',rows:view.rows.length,folder:state.folder});
  }
  for(const id of ['profile','split'])$(id).onchange=()=>{state[id]=$(id).value;state.page=0;state.folder='';render();};
  $('query').oninput=()=>{state.query=$('query').value;state.page=0;render();};
  $('previous').onclick=()=>{state.page--;render();};$('next').onclick=()=>{state.page++;render();};
  $('source').onclick=()=>vscode.postMessage({type:'source'});$('refresh').onclick=()=>vscode.postMessage({type:'refresh'});$('open-item').onclick=()=>vscode.postMessage({type:'openItem'});
  window.addEventListener('message',({data})=>{if(data.type==='dataset'){dataset=data.dataset;$('error').hidden=true;render();}else if(data.type==='error'){dataset=null;$('rows').replaceChildren();$('error').hidden=false;$('error').textContent=data.message;$('status').textContent='Dataset inaccessible';}});
  vscode.postMessage({type:'ready'});
})();
