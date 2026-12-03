// Browser smoke: node Tests/test_model_report_browser.mjs <causal report fixture directory>
import {spawn} from 'node:child_process';
import {mkdtemp,rm,mkdir,readFile,readdir,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const root=resolve(process.argv[2]);
const profile=await mkdtemp(join(tmpdir(),'mimir-model-report-browser-'));
const downloads=join(profile,'downloads');await mkdir(downloads);
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function until(fn){for(let i=0;i<150;i++){const result=await fn();if(result)return result;await delay(100)}throw Error('timeout')}
let browser,ws,logs='';
try {
 browser=spawn('google-chrome',['--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage',
  '--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank']);
 browser.stderr.on('data',data=>logs+=data);
 const port=await until(()=>logs.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/)?.[1]);
 const page=await(await fetch(`http://127.0.0.1:${port}/json/new?about:blank`,{method:'PUT'})).json();
 ws=new WebSocket(page.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let id=0;const pending=new Map();
 ws.onmessage=event=>{const message=JSON.parse(event.data);if(!message.id)return;
  const promise=pending.get(message.id);pending.delete(message.id);
  message.error?promise.reject(Error(JSON.stringify(message.error))):promise.resolve(message.result)};
 const cdp=(method,params={},sessionId)=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params,sessionId}))});
 const evaluate=async(expression,context={})=>{const result=await cdp('Runtime.evaluate',{expression,contextId:context.id,returnByValue:true,awaitPromise:true},context.sessionId);
  if(result.exceptionDetails)throw Error(JSON.stringify(result.exceptionDetails));return result.result.value};
 await cdp('Page.enable');await cdp('Runtime.enable');
 await cdp('Target.setDiscoverTargets',{discover:true});
 await cdp('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
 await cdp('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads});
 await cdp('Page.navigate',{url:pathToFileURL(join(root,'report.html')).href});
 await until(()=>evaluate(`document.querySelectorAll('#model-3d-views details[data-view]').length===6`));
 for(const key of ['structural','correlations','neurons','live_weights','organic','heatspots']) {
  const iframeSessions=new Map();
  await evaluate(`{const view=document.querySelector('[data-view="${key}"]');view.open=true;view.scrollIntoView();}`);
  const context=await until(async()=>{
   const owner=await cdp('DOM.getDocument');
   const element=await cdp('DOM.querySelector',{nodeId:owner.root.nodeId,selector:`[data-view="${key}"] iframe`});
   const result=await cdp('DOM.describeNode',{nodeId:element.nodeId});const frameId=result.node.frameId;
   if(!frameId)return false;
   let sessionId;
   try {
    // Chrome may move a sandboxed srcdoc frame to its own renderer process.
    try {await cdp('Page.createIsolatedWorld',{frameId,worldName:'report-probe'});}
    catch {
     sessionId=iframeSessions.get(frameId);
     if(!sessionId) {
      const {targetInfos}=await cdp('Target.getTargets');
      if(!targetInfos.some(target=>target.targetId===frameId))return false;
      ({sessionId}=await cdp('Target.attachToTarget',{targetId:frameId,flatten:true}));
      iframeSessions.set(frameId,sessionId);await cdp('Page.enable',{},sessionId);
     }
    }
    const {executionContextId}=await cdp('Page.createIsolatedWorld',{frameId,worldName:'report-check'},sessionId);
    const context={id:executionContextId,sessionId};
    return await evaluate(`Boolean(document.getElementById('camera')?.textContent.includes('liens affichés'))`,context)?context:false;
   } catch(error) {return false;}
  });
  await until(()=>evaluate(`Boolean(document.getElementById('canvas')?.width>0&&document.getElementById('camera')?.textContent.includes('liens affichés'))`,context));
  assert.equal(await evaluate(`JSON.parse(document.getElementById('graph-data').textContent).model.optimizer_step`,context),6);
  if(key==='heatspots')assert(await evaluate(`document.getElementById('heatspots').checked`,context));
  // Exercise the embedded camera, rather than only checking generated markup.
  assert(await evaluate(`(()=>{const before=document.getElementById('camera').textContent;document.getElementById('zoom-in').click();return new Promise(resolve=>requestAnimationFrame(()=>resolve(document.getElementById('camera').textContent!==before)))})()`,context));
  await evaluate(`document.querySelector('[data-view="${key}"]').open=false`);
 }
 await evaluate(`document.getElementById('download-model-debug').click()`);
 await until(async()=>(await readdir(downloads)).includes('model.debug.json'));
 const debug=JSON.parse(await readFile(join(downloads,'model.debug.json'),'utf8'));
 assert.equal(debug.model_config.training_state.global_step,6);assert.equal(debug.visualizations_3d.length,6);
 await evaluate(`document.querySelector('[data-view="structural"]').open=true;document.getElementById('model-inspection').scrollIntoView()`);
 const screenshot=await cdp('Page.captureScreenshot',{format:'png'});
 await writeFile(join(root,'report-3d.png'),Buffer.from(screenshot.data,'base64'));
 await cdp('Page.navigate',{url:pathToFileURL(join(root,'escaped.html')).href});
 await until(()=>evaluate(`document.querySelectorAll('#model-3d-views details[data-view]').length===6`));
 assert.equal(await evaluate(`window.injectedReport===true`),false);
 console.log('PASS Chromium: six embedded 3D canvases, current snapshot step, camera zoom, heatspot mode, JSONDEBUG download, escaped model text');
} finally {
 ws?.close();if(browser&&browser.exitCode===null){browser.kill();await delay(400)}
 await rm(profile,{recursive:true,force:true,maxRetries:5,retryDelay:100});
}
