'use strict';
const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {parseDataset,browse}=require('../dataset');
const uri='file:///dataset%20example/dataset.index.json';
const make=files=>JSON.stringify({schema:'mimir.dataset_index',version:1,default_profile:'images',profiles:{images:{splits:{train:files,validation:[]}},media:{splits:{test:[{path:'text.txt'}]}}}});
test('real Annotor index: profiles, splits and annotation links',()=>{
 const dataset=parseDataset(fs.readFileSync(path.join(__dirname,'../../../examples/dataset.index.json'),'utf8'),uri);
 assert.equal(dataset.entries.length,2);assert.equal(dataset.defaultProfile,'annotations');assert.match(dataset.entries[0].annotationUri,/personnage_exemple.json$/);
 assert.equal(browse(dataset).rows.length,1);assert.equal(browse(dataset,{profile:'media'}).rows[0].kind,'text');
});
test('folder navigation, query, split and pagination',()=>{
 const dataset=parseDataset(make([{path:'nested/deeper/a.jpg'},{path:'nested/b.jpg'},...Array.from({length:105},(_,i)=>({path:`file${String(i).padStart(3,'0')}.png`}))]),uri);
 assert.equal(browse(dataset).total,106);assert.equal(browse(dataset).rows.length,100);assert.equal(browse(dataset,{page:99}).page,1);
 assert.equal(browse(dataset,{folder:'nested'}).rows[0].folder,'nested/deeper');assert.equal(browse(dataset,{folder:'nested/deeper'}).rows[0].name,'a.jpg');
 assert.equal(browse(dataset,{query:'file001'}).total,1);assert.equal(browse(dataset,{split:'validation'}).total,0);
});
test('relative unicode paths and lexical symlink names remain unchanged',()=>{
 const dataset=parseDataset(make([{path:'lien/été 100%.jpg'}]),uri);
 assert.equal(dataset.entries[0].uri,'file:///dataset%20example/lien/%C3%A9t%C3%A9%20100%25.jpg');
});
test('reject malformed indexes and nonlocal or escaping paths',()=>{
 for(const source of ['{}','null','[1]','{',make([{path:'../private.jpg'}]),make([{path:'https://example.com/a.jpg'}]),make([{path:'/tmp/a.jpg'}]),make([{path:'C:\\private.jpg'}]),make([{path:'a.jpg',annotation:{path:'../../secret.json'}}])])assert.throws(()=>parseDataset(source,uri));
});
