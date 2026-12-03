'use strict';
function browseDataset(entries,{folder='',query='',kind='',page=0,pageSize=100}={}) {
  const search=String(query).trim().toLocaleLowerCase();
  const matching=entries.filter(entry=>
    (!kind || entry.kind===kind) && (!search || entry.path.toLocaleLowerCase().includes(search)));
  const prefix=folder?folder+'/':'',folders=new Set(),files=[];
  for(const entry of matching) {
    if(!entry.path.startsWith(prefix))continue;
    const rest=entry.path.slice(prefix.length),slash=rest.indexOf('/');
    if(slash>=0)folders.add(prefix+rest.slice(0,slash));
    else files.push(entry);
  }
  const rows=[
    ...[...folders].sort((a,b)=>a.localeCompare(b,'fr',{numeric:true,sensitivity:'base'}))
      .map(path=>({folder:path,name:path.slice(prefix.length)})),
    ...files.sort((a,b)=>a.path.localeCompare(b.path,'fr',{numeric:true,sensitivity:'base'}))
      .map(entry=>({...entry,name:entry.path.slice(prefix.length)}))
  ];
  const pages=Math.max(1,Math.ceil(rows.length/pageSize));
  const current=Math.max(0,Math.min(pages-1,Number.isInteger(page)?page:0));
  return {rows:rows.slice(current*pageSize,(current+1)*pageSize),page:current,pages,total:rows.length,items:matching.length};
}
if(typeof module!=='undefined')module.exports={browseDataset};
else globalThis.AnnotatorDatasetBrowser={browseDataset};
