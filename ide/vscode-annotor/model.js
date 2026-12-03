'use strict';
const path = require('node:path').posix;
const IMAGE = new Set(['.jpg','.jpeg','.png','.webp','.gif','.bmp','.tif','.tiff','.avif','.heic','.heif','.ppm','.pgm','.pnm','.tga','.ico','.svg']);
const AUDIO = new Set(['.wav','.mp3','.ogg','.flac','.m4a']);
const VIDEO = new Set(['.mp4','.webm','.mov','.mkv']);
const TEXT = new Set(['.txt','.md','.csv']);
const MAX_JSON = 16 * 1024 * 1024, MAX_TEXT = 4 * 1024 * 1024;
function pathname(uri) { return decodeURIComponent(new URL(uri).pathname); }
function at(uri, location) { const u=new URL(uri);u.pathname=location.split('/').map(encodeURIComponent).join('/');u.search='';u.hash='';return u.toString(); }
function parent(uri) { return at(uri,path.dirname(pathname(uri))); }
function name(uri) { return path.basename(pathname(uri)); }
function ext(uri) { return path.extname(name(uri)).toLowerCase(); }
function join(uri, reference) {
  if(typeof reference!=='string' || /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(reference) || reference.includes('\0'))throw new Error('Une référence de média doit être un chemin local.');
  return at(uri,path.resolve(pathname(uri),reference.replaceAll('\\','/')));
}
function within(uri, root) { const a=new URL(uri),b=new URL(root);const p=path.normalize(pathname(uri)),r=path.normalize(pathname(root));return a.protocol===b.protocol && a.host===b.host && (p===r || p.startsWith(r.endsWith('/')?r:r+'/')); }
function same(a,b) { return within(a,b)&&within(b,a); }
function kind(uri) { const e=ext(uri);return IMAGE.has(e)?'image':AUDIO.has(e)?'audio':VIDEO.has(e)?'video':TEXT.has(e)?'text':null; }
function annotation(value) { return value && !Array.isArray(value) && typeof value==='object' && Array.isArray(value.entities) && value.captions && typeof value.captions==='object'; }
function validate(value) {
  const object=v=>v && typeof v==='object' && !Array.isArray(v);
  const point=p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&v>=0&&v<=1);
  if(value.captions.primary!==undefined && typeof value.captions.primary!=='string')throw new Error('Description Annotor invalide.');
  if(value.identity!==undefined && (!object(value.identity)||typeof value.identity.name!=='string'||!value.identity.name.trim()||(value.identity.work!==undefined&&typeof value.identity.work!=='string')))throw new Error('Identification Annotor invalide.');
  for(const key of ['relations','attributes','segments'])if(value[key]!==undefined && !Array.isArray(value[key]))throw new Error(`Annotor : ${key} doit être une liste.`);
  if(value.captions.alternatives!==undefined && !Array.isArray(value.captions.alternatives))throw new Error('Descriptions alternatives invalides.');
  for(const e of value.entities){if(!object(e))throw new Error('Entité Annotor invalide.');
    if(e.bbox && (!Array.isArray(e.bbox)||e.bbox.length!==4||!e.bbox.every(Number.isFinite)))throw new Error('Boîte Annotor invalide.');
    if(e.mask?.points && (!Array.isArray(e.mask.points)||!e.mask.points.every(point)))throw new Error('Polygone Annotor invalide.');
    if(e.skeleton){if(!object(e.skeleton)||!Array.isArray(e.skeleton.points))throw new Error('Squelette Annotor invalide.');
      for(const p of e.skeleton.points)if(!object(p)||typeof p.name!=='string'||(p.position!=null&&!point(p.position)))throw new Error('Point de squelette Annotor invalide.');
      if(e.skeleton.edges!==undefined && (!Array.isArray(e.skeleton.edges)||e.skeleton.edges.some(edge=>!object(edge)||typeof edge.from!=='string'||typeof edge.to!=='string')))throw new Error('Liaison de squelette invalide.');}
  }
  for(const r of value.relations || [])if(!object(r)||typeof r.predicate!=='string')throw new Error('Relation Annotor invalide.');
  for(const segment of value.segments || [])if(!object(segment)||!Number.isFinite(segment.start)||!Number.isFinite(segment.end)||segment.end<=segment.start)throw new Error('Segment temporel Annotor invalide.');
  return value;
}
function sidecar(uri){return ext(uri)==='.json'?uri:at(uri,path.join(path.dirname(pathname(uri)),path.basename(pathname(uri),path.extname(pathname(uri)))+'.json'));}
function parse(text) { let value;try{value=JSON.parse(text.replace(/^\uFEFF/,''));}catch(e){throw new Error('JSON Annotor invalide : '+e.message);}if(!annotation(value))throw new Error('Ce JSON n’est pas un item Annotor (captions et entities attendus).');return validate(value); }
async function readBounded(io,uri,limit) { const stat=await io.stat(uri);if(stat.size>limit)throw new Error(`${name(uri)} dépasse la limite de lecture (${limit/1024/1024} Mio).`);return io.readText(uri); }
async function resolveReference(io,base,reference,roots,wanted=kind) {
  const candidates=[join(base,reference),...roots.map(root=>join(root,reference))];
  for(const candidate of [...new Set(candidates)])if(roots.some(root=>within(candidate,root)) && wanted(candidate) && await io.exists(candidate))return candidate;
  return null;
}
async function loadItem(uri,io,workspaceRoots=[]) {
  const folder=parent(uri),roots=[...new Set([folder,...workspaceRoots])];
  if(ext(uri)!=='.json' && !kind(uri))throw new Error('Ce type de fichier n’est pas un média Annotor.');
  const annotationFile=sidecar(uri);
  const exists=await io.exists(annotationFile);let data=null;
  if(exists)data=parse(await readBounded(io,annotationFile,MAX_JSON));
  const warnings=[],dependencies=new Set([uri,annotationFile]);let media=ext(uri)==='.json'?null:uri;
  if(data && typeof data.image==='string' && data.image.trim()) {
    const referenced=await resolveReference(io,parent(annotationFile),data.image,roots);
    if(media && referenced && !same(media,referenced))throw new Error('Le JSON voisin désigne un autre média : '+data.image);
    if(media && !referenced && name(media)!==path.basename(data.image.replaceAll('\\','/')))throw new Error('Le JSON voisin ne correspond pas au média ouvert.');
    if(!media)media=referenced;
    if(!referenced)warnings.push('Média référencé introuvable ou hors des dossiers ouverts : '+data.image);
  }
  if(!media && data) {
    const stem=path.basename(name(annotationFile),'.json');const siblings=await io.list(folder);
    const candidates=siblings.filter(file=>path.basename(file,path.extname(file))===stem).map(file=>join(folder,file)).filter(file=>kind(file));
    if(candidates.length>1)throw new Error('Plusieurs médias portent ce nom : renseignez image dans le JSON.');
    if(candidates.length===1 && !(typeof data.image==='string' && data.image.trim()))media=candidates[0];
  }
  if(!exists)warnings.push('Aucune annotation voisine : aperçu du média seul.');
  if(!media)warnings.push('Le média ne peut pas être affiché. Les annotations restent consultables.');
  if(media)dependencies.add(media);
  const masks={};
  for(let i=0;i<(data?.entities || []).length;++i){const ref=data.entities[i]?.mask?.path;if(typeof ref!=='string')continue;
    try{const mask=await resolveReference(io,parent(annotationFile),ref,roots,u=>IMAGE.has(ext(u)));if(mask){masks[i]=mask;dependencies.add(mask);}else warnings.push('Masque introuvable : '+ref);}catch{warnings.push('Référence de masque non locale ignorée.');}}
  let mediaVersion=0;if(media)mediaVersion=(await io.stat(media)).mtime || 0;
  let text=null;if(media && kind(media)==='text')text=await readBounded(io,media,MAX_TEXT);
  return {input:uri,annotationUri:exists?annotationFile:null,sidecarUri:annotationFile,mediaUri:media,mediaVersion,kind:media?kind(media):data?.media?.kind || 'image',text,
    annotation:data || {captions:{primary:'',alternatives:[]},entities:[],relations:[],attributes:[]},masks,warnings,dependencies:[...dependencies]};
}
module.exports={loadItem,parse,sidecar,kind,parent,name,join,within,same,ext,IMAGE,MAX_JSON,MAX_TEXT};
