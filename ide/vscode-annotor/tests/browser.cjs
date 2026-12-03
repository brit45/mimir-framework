'use strict';
const {spawn,spawnSync}=require('node:child_process'),fs=require('node:fs'),os=require('node:os'),path=require('node:path'),http=require('node:http'),net=require('node:net'),assert=require('node:assert/strict');
const {html}=require('../html');
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function port(){const s=net.createServer();await new Promise(r=>s.listen(0,'127.0.0.1',r));const p=s.address().port;await new Promise(r=>s.close(r));return p;}
(async()=>{
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'annotor-webview-browser-')),root=path.resolve(__dirname,'..'),example=path.resolve(root,'../../examples');let chrome,server,ws;
 try{
  const wave=Buffer.alloc(44+4000);wave.write('RIFF');wave.writeUInt32LE(wave.length-8,4);wave.write('WAVEfmt ',8);wave.writeUInt32LE(16,16);wave.writeUInt16LE(1,20);wave.writeUInt16LE(1,22);wave.writeUInt32LE(8000,24);wave.writeUInt32LE(16000,28);wave.writeUInt16LE(2,32);wave.writeUInt16LE(16,34);wave.write('data',36);wave.writeUInt32LE(4000,40);fs.writeFileSync(path.join(temp,'tone.wav'),wave);
  const video=spawnSync('/usr/bin/ffmpeg',['-v','error','-f','lavfi','-i','color=c=black:s=32x24:d=1','-c:v','libvpx','-y',path.join(temp,'clip.webm')]);assert.equal(video.status,0,'ffmpeg creates video fixture');
  const httpPort=await port(),debugPort=await port(),origin=`http://127.0.0.1:${httpPort}`;
  server=http.createServer((req,res)=>{const pathname=new URL(req.url,origin).pathname;
   if(pathname==='/'){res.setHeader('Content-Type','text/html');res.end(html({nonce:'YnJvd3Nlci10ZXN0',csp:origin,asset:file=>origin+'/media/'+file}));return;}
   const file=pathname==='/example.jpg'?path.join(example,'personnage_exemple.jpg'):pathname==='/tone.wav'?path.join(temp,'tone.wav'):pathname==='/clip.webm'?path.join(temp,'clip.webm'):pathname.startsWith('/media/')?path.join(root,pathname):null;
   if(!file || !fs.existsSync(file)){res.writeHead(404);res.end();return;}
   const type=path.extname(file);res.setHeader('Content-Type',({'.js':'text/javascript','.css':'text/css','.jpg':'image/jpeg','.wav':'audio/wav','.webm':'video/webm'})[type] || 'application/octet-stream');res.end(fs.readFileSync(file));
  });await new Promise(r=>server.listen(httpPort,'127.0.0.1',r));
  chrome=spawn(process.env.CHROME_BIN || '/usr/bin/google-chrome',['--headless=new','--no-sandbox','--disable-gpu','--autoplay-policy=no-user-gesture-required','--no-first-run',`--user-data-dir=${temp}/chrome`,`--remote-debugging-port=${debugPort}`],{stdio:'ignore'});
  let target;for(let i=0;i<100;++i){try{target=(await(await fetch(`http://127.0.0.1:${debugPort}/json`)).json()).find(t=>t.type==='page');if(target)break;}catch{}await sleep(100);}assert.ok(target);
  ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});let id=0;const pending=new Map(),errors=[];
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);if(m.id){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(m.error):p.resolve(m.result);}};
  const send=(method,params={})=>new Promise((resolve,reject)=>{const current=++id;pending.set(current,{resolve,reject});ws.send(JSON.stringify({id:current,method,params}));});
  const evaluate=async expression=>{const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true});if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
  const wait=async expression=>{for(let i=0;i<150;++i){if(await evaluate(expression))return;await sleep(75);}throw new Error('DOM timeout '+expression+'\n'+JSON.stringify(errors)+'\n'+await evaluate('JSON.stringify({bridge:typeof acquireVsCodeApi,vendor:typeof AnnotationSkeleton,href:location.href,scripts:[...document.scripts].map(s=>s.src),body:document.body.innerText})'));};
  await send('Runtime.enable');await send('Page.enable');await send('Page.addScriptToEvaluateOnNewDocument',{source:'window.bridgeMessages=[];window.acquireVsCodeApi=()=>({getState:()=>null,setState:s=>{window.saved=s;},postMessage:m=>bridgeMessages.push(m)});'});
  await send('Emulation.setDeviceMetricsOverride',{width:1200,height:850,deviceScaleFactor:1,mobile:false});await send('Page.navigate',{url:origin});await wait("window.bridgeMessages?.some(m=>m.type==='ready')");
  assert.equal(await evaluate("document.querySelector('.page-tag')?.textContent"),'ANNOTATION');assert.ok(await evaluate("document.getElementById('open-dataset') && getComputedStyle(document.body).display==='flex'"));
  assert.ok(await evaluate("document.querySelector('.annotator-layout') && getComputedStyle(document.querySelector('.tools-panel')).overflowY==='auto' && getComputedStyle(document.querySelector('.annotation-panel')).overflowY==='auto'"));
  assert.ok(await evaluate("(()=>{const ids=['fit','zoom-out','zoom-in','zoom-reset'],ys=ids.map(id=>document.getElementById(id).getBoundingClientRect().top);return Math.max(...ys)-Math.min(...ys)<2})()"));
  assert.equal(await evaluate("document.querySelector('[role=tab][aria-selected=true]')?.id"),'tab-overview');
  const annotation=JSON.parse(fs.readFileSync(path.join(example,'personnage_exemple.json'),'utf8')),before=JSON.stringify(annotation);
  const show=async(kind,data=annotation,media='/example.jpg',text=null)=>evaluate(`window.fixture=${JSON.stringify(data)};window.postMessage({type:'item',item:{name:'exemple',annotation:fixture,kind:${JSON.stringify(kind)},text:${JSON.stringify(text)},media:${JSON.stringify(origin+media)},mediaKey:'example',masks:{},warnings:[],hasAnnotation:true,dirty:false}},'*')`);
  await show('image');await wait("document.querySelector('#overlay')?.dataset.points==='24'");
  assert.equal(await evaluate("document.getElementById('identity-name').textContent"),'Sakura Haruno');assert.equal(await evaluate("document.getElementById('identity-work').textContent"),'Œuvre / contexte : Naruto');
  assert.equal(await evaluate("document.querySelectorAll('[data-kind=bone]').length"),23);assert.equal(await evaluate("document.querySelectorAll('[data-point]').length"),24);
  assert.equal(await evaluate("document.querySelector('img').naturalWidth"),736);assert.equal(await evaluate("document.querySelector('img').naturalHeight"),1276);assert.ok((await evaluate("document.getElementById('summary').textContent")).includes('2 non placés'));
  await wait("(()=>{const v=document.getElementById('viewport').getBoundingClientRect(),r=document.querySelector('img').getBoundingClientRect();return Math.abs((v.left+v.right-r.left-r.right)/2)<2 && Math.abs((v.top+v.bottom-r.top-r.bottom)/2)<2})()");
  await evaluate("document.getElementById('tab-entities').click();document.querySelector('.entity button').click()");assert.equal(await evaluate("document.querySelectorAll('.point-list tr').length"),26);assert.equal(await evaluate("document.querySelector('[role=tab][aria-selected=true]')?.id"),'tab-entities');
  await evaluate("document.querySelector('[data-layer=skeletons]').click()");assert.equal(await evaluate("document.querySelectorAll('[data-kind=bone]').length"),0);
  await evaluate("document.querySelector('[data-layer=skeletons]').click();document.querySelector('.entity input').click()");assert.equal(await evaluate("document.querySelectorAll('[data-point]').length"),0);
  await evaluate("document.getElementById('all-entities').click()");await wait("document.querySelectorAll('[data-point]').length===24");assert.equal(await evaluate('JSON.stringify(fixture)'),before);
  await send('Emulation.setDeviceMetricsOverride',{width:550,height:850,deviceScaleFactor:1,mobile:false});await sleep(100);
  assert.ok(await evaluate("(()=>{const r=document.querySelector('img').getBoundingClientRect();return r.width<=innerWidth && Math.abs(r.width/r.height-736/1276)<.005})()"));
  await send('Emulation.setDeviceMetricsOverride',{width:1200,height:850,deviceScaleFactor:1,mobile:false});
  await sleep(100);const screenshot=await send('Page.captureScreenshot',{format:'png'});fs.writeFileSync(process.env.ANNOTOR_PREVIEW_SCREENSHOT || '/tmp/annotor-vscode-preview.png',Buffer.from(screenshot.data,'base64'));
  const evil=structuredClone(annotation);evil.captions.primary='<img src=x onerror="window.injected=true">';evil.entities[0].phrase='<script>window.injected=true</script>';
  await show('image',evil);await wait("document.getElementById('caption').textContent.startsWith('<img')");assert.equal(await evaluate('window.injected===true'),false);assert.equal(await evaluate("document.querySelectorAll('img[src=x]').length"),0);
  const text='Bonjour 😀 Annotor <script>oops</script>',a={captions:{primary:''},entities:[{id:'emoji',phrase:'Emoji',text_span:{start:8,end:9,text:'😀'}}]};await show('text',a,'/document.txt',text);await wait("document.querySelector('#text mark')?.textContent==='😀'");assert.equal(await evaluate("document.getElementById('text').textContent"),text);assert.equal(await evaluate("document.getElementById('identity-card').hidden"),true);
  const b={captions:{primary:'Audio'},entities:[],segments:[{start:.05,end:.15,text:'Parole'}]};await show('audio',b,'/tone.wav');await wait("document.querySelector('audio')?.readyState>=1");assert.equal(await evaluate("document.querySelectorAll('#segments button').length"),1);await evaluate("document.querySelector('#segments button').click()");
  await show('video',{captions:{primary:'Vidéo'},entities:[{id:'box',bbox:[.1,.1,.9,.9]}]},'/clip.webm');await wait("document.querySelector('video')?.videoWidth===32 && document.querySelectorAll('[data-kind=bbox]').length===1");
  assert.equal(errors.length,0,JSON.stringify(errors));console.log('ANNOTOR_BROWSER_OK actual_example 24_placed_2_null 23_links entity_and_layer_visibility zoom aspect_ratio CSP textContent_XSS unicode_spans audio_video_segments no_annotation_mutation');
 }finally{ws?.close();if(chrome && chrome.exitCode===null){const closed=new Promise(r=>chrome.once('close',r));chrome.kill();await Promise.race([closed,sleep(2000)]);}if(server){server.closeAllConnections();await new Promise(r=>server.close(r));}fs.rmSync(temp,{recursive:true,force:true,maxRetries:5,retryDelay:100});}
})().catch(e=>{console.error(e);process.exitCode=1;});
