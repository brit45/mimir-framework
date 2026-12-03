'use strict';
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs/promises'),os=require('node:os'),path=require('node:path');
const {pathToFileURL,fileURLToPath}=require('node:url');const model=require('../model');
const uri=p=>pathToFileURL(p).toString();
const io={async stat(u){const s=await fs.stat(fileURLToPath(u));return {size:s.size,mtime:s.mtimeMs};},async exists(u){try{return (await fs.stat(fileURLToPath(u))).isFile();}catch{return false;}},readText:u=>fs.readFile(fileURLToPath(u),'utf8'),list:u=>fs.readdir(fileURLToPath(u))};
async function fixture(t){const dir=await fs.mkdtemp(path.join(os.tmpdir(),'annotor-model-'));t.after(()=>fs.rm(dir,{recursive:true,force:true}));return dir;}
const annotation=image=>({image,captions:{primary:'',alternatives:[]},entities:[],relations:[],attributes:[]});
test('The supplied Annotor item is paired from either JPG or JSON without mutation',async()=>{
 const example=path.resolve(__dirname,'../../../examples/personnage_exemple.json'),before=await fs.readFile(example),jpg=example.replace(/json$/,'jpg');
 for(const source of [example,jpg]){const result=await model.loadItem(uri(source),io,[uri(path.dirname(example))]);assert.equal(result.mediaUri,uri(jpg));assert.deepEqual(result.annotation.identity,{name:'Sakura Haruno',work:'Naruto'});assert.equal(result.annotation.entities[0].skeleton.points.length,26);assert.equal(result.annotation.entities[0].skeleton.points.filter(p=>p.position===null).length,2);assert.equal(result.annotation.entities[0].skeleton.points.filter(p=>p.direction).length,4);}
 assert.deepEqual(await fs.readFile(example),before);
});
test('Lexical symlink folders, spaces, accents and literal percent names retain sidecars',async t=>{
 const dir=await fixture(t),data=path.join(dir,'source');await fs.mkdir(data);await fs.symlink(data,path.join(dir,'linked'),'dir');const name='été %20 # image.jpg';await fs.writeFile(path.join(data,name),'fake');await fs.writeFile(path.join(data,'été %20 # image.json'),JSON.stringify(annotation(name)));
 const result=await model.loadItem(uri(path.join(dir,'linked',name)),io,[uri(dir)]);assert.equal(result.mediaUri,uri(path.join(dir,'linked',name)));assert.ok(result.annotationUri.includes('/linked/'));assert.equal(result.warnings.length,0);
});
test('JSON paths and masks may resolve under a dataset/workspace root',async t=>{
 const dir=await fixture(t);await fs.mkdir(path.join(dir,'items'));await fs.writeFile(path.join(dir,'items','photo.png'),'fake');await fs.writeFile(path.join(dir,'mask.png'),'fake');const a=annotation('items/photo.png');a.entities=[{id:'one',mask:{path:'mask.png'}}];await fs.writeFile(path.join(dir,'items','photo.json'),JSON.stringify(a));
 const result=await model.loadItem(uri(path.join(dir,'items','photo.json')),io,[uri(dir)]);assert.equal(result.mediaUri,uri(path.join(dir,'items','photo.png')));assert.equal(result.masks[0],uri(path.join(dir,'mask.png')));
});
test('Network references and lexical escapes never become readable webview resources',async t=>{
 const dir=await fixture(t);await fs.writeFile(path.join(dir,'bad.json'),JSON.stringify(annotation('https://example.test/a.jpg')));await assert.rejects(model.loadItem(uri(path.join(dir,'bad.json')),io,[uri(dir)]),/chemin local/);
 await fs.writeFile(path.join(dir,'bad.json'),JSON.stringify(annotation('../secret.txt')));const result=await model.loadItem(uri(path.join(dir,'bad.json')),io,[uri(dir)]);assert.equal(result.mediaUri,null);assert.ok(result.warnings.length);
 assert.equal(model.within('vscode-remote://ssh-remote+host/project/a.jpg','vscode-remote://ssh-remote+host/project'),true);assert.equal(model.within('vscode-remote://other/project/a.jpg','vscode-remote://ssh-remote+host/project'),false);
});
test('Unrelated JSON, broken JSON, invalid points and mismatched sidecars fail explicitly',async t=>{
 assert.throws(()=>model.parse('{'),/JSON Annotor invalide/);assert.throws(()=>model.parse('{"name":"package"}'),/pas un item/);
 for(const identity of [{},{name:'',work:'Naruto'},{name:'Sakura Haruno',work:12}]){const a=annotation('a.jpg');a.identity=identity;assert.throws(()=>model.parse(JSON.stringify(a)),/Identification Annotor invalide/);}
 const a=annotation('a.jpg');a.entities=[{skeleton:{points:[{name:'bad',position:[NaN,0]}]}}];assert.throws(()=>model.parse(JSON.stringify(a)),/Point/);
 const dir=await fixture(t);await fs.writeFile(path.join(dir,'a.jpg'),'a');await fs.writeFile(path.join(dir,'b.jpg'),'b');await fs.writeFile(path.join(dir,'a.json'),JSON.stringify(annotation('b.jpg')));await assert.rejects(model.loadItem(uri(path.join(dir,'a.jpg')),io,[uri(dir)]),/autre média/);
});
test('No sidecar creates no file; Unicode text and time segments are read unchanged',async t=>{
 const dir=await fixture(t);await fs.writeFile(path.join(dir,'plain.png'),'fake');let result=await model.loadItem(uri(path.join(dir,'plain.png')),io,[uri(dir)]);assert.equal(result.annotationUri,null);assert.equal(await io.exists(uri(path.join(dir,'plain.json'))),false);
 const text='Bonjour 😀 Annotor';await fs.writeFile(path.join(dir,'document.txt'),text);const a=annotation('document.txt');a.entities=[{id:'emoji',text_span:{start:8,end:9,text:'😀'}}];await fs.writeFile(path.join(dir,'document.json'),JSON.stringify(a));result=await model.loadItem(uri(path.join(dir,'document.json')),io,[uri(dir)]);assert.equal(result.kind,'text');assert.equal(result.text,text);
 await fs.writeFile(path.join(dir,'voice.wav'),'fake');const b=annotation('voice.wav');b.segments=[{start:0,end:1,text:'Parole'}];await fs.writeFile(path.join(dir,'voice.json'),JSON.stringify(b));result=await model.loadItem(uri(path.join(dir,'voice.json')),io,[uri(dir)]);assert.equal(result.kind,'audio');assert.deepEqual(result.annotation.segments,b.segments);
});
