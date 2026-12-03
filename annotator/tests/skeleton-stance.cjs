'use strict';
const assert=require('node:assert/strict'),S=require('../assets/skeleton-model.js');
assert.deepEqual(S.stances,{digitigrade:'Digitigrade',plantigrade:'Plantigrade',unguligrade:'Onguligrade'});
assert.ok(S.humanPreset().points.every(point=>!Object.hasOwn(point,'stance')),'Presets never invent an anatomical support type');
for(const marker of ['hand','foot'])for(const stance of Object.keys(S.stances)){
  const point={name:'repère personnalisé',marker,stance,position:[.3,.4],direction:{from:[.2,.4],to:[.5,.4]}};
  const before=JSON.stringify(point);
  assert.equal(S.stanceLabel(point),S.stances[stance]);assert.equal(S.markerKind(point),marker);
  const geometry=S.directionGeometry(point,{x:0,y:0,w:600,h:400});
  assert.deepEqual(geometry.from,[120,160]);assert.deepEqual(geometry.to,[300,160]);
  const skeleton={name:'humain',points:[point]};
  assert.equal(S.upgradeHuman(skeleton).points[0].stance,stance);
  assert.equal(JSON.stringify(point),before);
}
assert.equal(S.stanceLabel({name:'main gauche'}),'');
assert.equal(S.stanceLabel({stance:'constructor'}),'');
assert.equal(S.stanceLabel({stance:null}),'');
assert.equal(S.stanceLabel({marker:'point',stance:'digitigrade'}),'Digitigrade','Changing a visual marker does not erase anatomical metadata');
console.log('PASS: optional limb stance, three explicit types, legacy defaults, preserved directions/upgrade, independent visual markers and immutable metadata.');
