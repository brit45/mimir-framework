'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {browseDataset}=require('../assets/dataset-browser');

const entries=[
  {path:'images/portrait 2.png',kind:'image'},
  {path:'images/portrait 10.png',kind:'image'},
  {path:'images/nested/detail.png',kind:'image'},
  {path:'notes/readme.md',kind:'text'}
];

test('filesystem browsing groups folders before resources and sorts naturally',()=>{
  const view=browseDataset(entries);
  assert.deepEqual(view.rows.map(row=>row.name),['images','notes']);
  const images=browseDataset(entries,{folder:'images'});
  assert.deepEqual(images.rows.map(row=>row.name),['nested','portrait 2.png','portrait 10.png']);
  assert.equal(browseDataset(entries,{folder:'images/nested'}).rows[0].path,'images/nested/detail.png');
});

test('filesystem filters resources by path and media type',()=>{
  const view=browseDataset(entries,{folder:'images',query:'PORTRAIT 10',kind:'image'});
  assert.equal(view.items,1);
  assert.equal(view.rows[0].path,'images/portrait 10.png');
  assert.equal(browseDataset(entries,{kind:'audio'}).total,0);
});

test('filesystem pagination clamps out-of-range pages',()=>{
  const many=Array.from({length:105},(_,i)=>({path:`file${String(i).padStart(3,'0')}.png`,kind:'image'}));
  const view=browseDataset(many,{page:99,pageSize:100});
  assert.equal(view.page,1);
  assert.equal(view.pages,2);
  assert.equal(view.rows.length,5);
});
