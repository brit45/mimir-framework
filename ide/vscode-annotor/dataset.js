'use strict';
const model=require('./model');
function parseDataset(text,uri){
  let data;try{data=JSON.parse(text.replace(/^\uFEFF/,''));}catch(e){throw new Error('Index Annotor invalide : '+e.message);}
  if(data?.schema!=='mimir.dataset_index'||data.version!==1||!data.profiles||Array.isArray(data.profiles)||typeof data.profiles!=='object')throw new Error('Un index mimir.dataset_index version 1 est attendu.');
  const root=model.parent(uri),entries=[],profiles=Object.keys(data.profiles);
  function reference(value){
    if(typeof value!=='string'||!value.trim()||/^(?:[a-z][a-z0-9+.-]*:|[\\/])/i.test(value))throw new Error('Chemin relatif attendu dans l’index.');
    const target=model.join(root,value);
    if(!model.within(target,root))throw new Error('Chemin hors du dataset : '+value);
    return target;
  }
  for(const [profile,config] of Object.entries(data.profiles)){
    if(!config?.splits||Array.isArray(config.splits)||typeof config.splits!=='object')throw new Error('Partitions invalides : '+profile);
    for(const [split,files] of Object.entries(config.splits)){
      if(!Array.isArray(files))throw new Error('Liste attendue : '+profile+'/'+split);
      for(const file of files){
        const uri=reference(file?.path),path=decodeURIComponent(new URL(uri).pathname).slice(decodeURIComponent(new URL(root).pathname).replace(/\/$/,'').length+1);
        entries.push({id:entries.length,profile,split,path,uri,annotationUri:file.annotation?.path?reference(file.annotation.path):null,kind:model.kind(uri)||file.media_type||'file',bytes:Number.isFinite(file.bytes)?file.bytes:null});
      }
    }
  }
  return {root,profiles,defaultProfile:profiles.includes(data.default_profile)?data.default_profile:profiles[0]||'',entries};
}
const {browse}=require('./media/dataset-browser');
module.exports={parseDataset,browse};
