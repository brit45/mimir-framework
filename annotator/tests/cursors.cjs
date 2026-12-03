'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const C=require('../assets/cursors.js');

const base={enabled:true,busy:false,inside:true,gesture:null,mask:null,target:null,forceDraw:false,hit:null,boxes:true};
function freeze(value) {
  if(value && typeof value==='object') { Object.values(value).forEach(freeze);Object.freeze(value); }
  return value;
}
function resolve(patch,expected,label) {
  const state=freeze({...base,...patch}),before=JSON.stringify(state);
  assert.equal(C.resolve(state),expected,label);
  assert.equal(JSON.stringify(state),before,'Cursor resolution must leave annotation and interaction state untouched');
}

// Precedence is user-visible: active drawing must win over the shape below it.
resolve({},'default','An unknown pointer location has no implicit drawing target');
resolve({hit:{type:'new'}},'box','The empty image accepts an implicit box gesture');
resolve({boxes:false},'default','No implicit drawing when the boxes layer is hidden');
resolve({boxes:false,hit:{type:'new'}},'default','An empty-space hit cannot restore a hidden boxes layer');
resolve({boxes:false,forceDraw:true},'default','Explicit box mode still respects layer visibility');
resolve({busy:true,enabled:false,gesture:{type:'new'},mask:{kind:'ocr'}},'wait');
resolve({enabled:false,gesture:{type:'new'},forceDraw:true,hit:{type:'move'}},'default');
resolve({inside:false,mask:{kind:'ocr'},target:{face:true},forceDraw:true},'default');
resolve({gesture:{type:'new'},inside:false,mask:{kind:'ocr'}},'box','Pointer capture keeps the active gesture cursor outside the image');
resolve({mask:{kind:'ocr'},target:{face:true},forceDraw:true,hit:{type:'move'}},'mask-ocr');
resolve({target:{face:true},forceDraw:true,hit:{type:'move'}},'face');
resolve({forceDraw:true,hit:{type:'move'}},'box');

for(const kind of ['decor','track','ocr']) {
  resolve({mask:{kind}},'mask-'+kind);
  resolve({gesture:{type:'mask',kind},inside:false,hit:{type:'move'}},'mask-'+kind);
}
for(const [target,key] of [[{},'joint'],[{face:true},'face'],[{marker:'hand'},'hand'],[{marker:'foot'},'foot']])resolve({target},key);
for(const marker of ['hand','foot']) {
  resolve({target:{marker,direction:true}},marker+'-origin');
  resolve({target:{marker,direction:true,from:[0,0]}},marker+'-tip','A valid origin at the image corner starts the second step');
}
for(const type of ['joint','direction','move']) {
  resolve({hit:{type}},'grab');
  resolve({gesture:{type},inside:false,mask:{kind:'ocr'}},'grabbing');
}
resolve({hit:{type:'mask'}},'select','Masks support selection without promising a drag');
resolve({hit:{type:'new'}},'box');
const resizeKeys=['resize-nwse','resize-nesw','resize-nwse','resize-nesw','resize-ns','resize-ew','resize-ns','resize-ew'];
resizeKeys.forEach((key,handle)=>{
  resolve({hit:{type:'resize',handle}},key);
  resolve({gesture:{type:'resize',handle},inside:false,hit:{type:'move'}},key);
});

// Consecutive calls cover the full two-click lifecycle and cancellation reset.
for(const marker of ['hand','foot']) {
  const target={marker,direction:true};
  const states=[{target},{target:{...target,from:[.2,.3]}},{hit:{type:'direction'}},{gesture:{type:'direction'}},{hit:{type:'direction'}},{}];
  const expected=[marker+'-origin',marker+'-tip','grab','grabbing','grab','default'];
  states.forEach((state,i)=>resolve(state,expected[i]));
}

const tools=['box','mask-decor','mask-track','mask-ocr','joint','face','hand','foot','hand-origin','hand-tip','foot-origin','foot-tip'];
const uris=new Set();
for(const key of tools) {
  const appearance=C.appearance(key);
  assert.equal(appearance.key,key);
  assert.equal(typeof appearance.label,'string');assert.ok(appearance.label.trim());
  assert.equal(appearance.drawing,true,key+' identifies a drawing operation');
  assert.equal(C.appearance(key),appearance,'Repeated appearance lookups reuse their cached descriptor');
  const match=/^url\((["']?)(data:image\/svg\+xml.*?)\1\)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*,\s*[a-z-]+$/i.exec(appearance.cursor);
  assert.ok(match,key+' supplies an SVG cursor, explicit hotspot and native fallback');
  const uri=match[2],comma=uri.indexOf(',');
  assert.ok(comma>0);
  const svg=/;base64/i.test(uri.slice(0,comma))?Buffer.from(uri.slice(comma+1),'base64').toString('utf8'):decodeURIComponent(uri.slice(comma+1));
  assert.match(svg,/<svg\b/);assert.match(svg,/<\/svg>\s*$/);
  const width=/\bwidth=["'](\d+(?:\.\d+)?)(?:px)?["']/.exec(svg),height=/\bheight=["'](\d+(?:\.\d+)?)(?:px)?["']/.exec(svg);
  assert.ok(width && height,key+' defines a bounded cursor image');
  const x=Number(match[3]),y=Number(match[4]);
  assert.ok(x>=0 && x<Number(width[1]) && y>=0 && y<Number(height[1]),key+' hotspot stays within its SVG');
  assert.ok(Number(width[1])<=128 && Number(height[1])<=128,key+' stays within browser cursor size limits');
  uris.add(uri);
}
assert.equal(uris.size,tools.length,'Each tool and each direction step has a distinct visual cursor');
for(const [key,cursor] of Object.entries({default:'default',wait:'wait',grab:'grab',grabbing:'grabbing',select:'pointer','resize-nwse':'nwse-resize','resize-nesw':'nesw-resize','resize-ns':'ns-resize','resize-ew':'ew-resize'})) {
  const appearance=C.appearance(key);
  assert.equal(appearance.key,key);assert.equal(appearance.cursor,cursor);assert.equal(appearance.drawing,false);
  assert.equal(C.appearance(key),appearance);
}

// The browser module must be usable without a CommonJS loader or canvas/DOM.
const context={};vm.createContext(context);
vm.runInContext(fs.readFileSync(require.resolve('../assets/cursors.js'),'utf8'),context);
assert.equal(typeof context.AnnotationCursors?.resolve,'function');
assert.equal(context.AnnotationCursors.resolve({...base,target:{marker:'hand',direction:true,from:[.1,.2]}}),'hand-tip');
assert.equal(context.AnnotationCursors.appearance('mask-ocr').cursor,C.appearance('mask-ocr').cursor);
console.log('PASS: cursor precedence, drawing modes, two-step hand/foot transitions, hover/drag/resize, disabled layers, distinct bounded SVG hotspots, cached appearance, browser export and immutable state.');
