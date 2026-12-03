'use strict';
function browse(dataset,{profile=dataset.defaultProfile,split='',folder='',query='',page=0}={}){
  const entries=dataset.entries.filter(e=>e.profile===profile&&(!split||e.split===split)&&e.path.toLowerCase().includes(String(query).toLowerCase()));
  const prefix=folder?folder+'/':'',folders=new Set(),files=[];
  for(const entry of entries){if(!entry.path.startsWith(prefix))continue;const rest=entry.path.slice(prefix.length),slash=rest.indexOf('/');if(slash>=0)folders.add(rest.slice(0,slash));else files.push(entry);}
  const rows=[...[...folders].sort().map(name=>({folder:prefix+name,name})),...files.sort((a,b)=>a.path.localeCompare(b.path)).map(entry=>({...entry,name:entry.path.slice(prefix.length)}))];
  const pages=Math.max(1,Math.ceil(rows.length/100)),current=Math.max(0,Math.min(pages-1,Number.isInteger(page)?page:0));
  return {rows:rows.slice(current*100,(current+1)*100),page:current,pages,total:rows.length,items:entries.length};
}
if(typeof module!=='undefined')module.exports={browse};else globalThis.AnnotorDataset={browse};
