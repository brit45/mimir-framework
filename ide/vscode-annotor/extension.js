'use strict';
const vscode=require('vscode');
const crypto=require('node:crypto');
const model=require('./model');
const {html}=require('./html');
const VIEW='mimir.annotorItem';
function activate(context){
  const previews=new Map();
  const io={
    async stat(uri){return vscode.workspace.fs.stat(vscode.Uri.parse(uri));},
    async exists(uri){try{return !!((await this.stat(uri)).type & vscode.FileType.File);}catch{return false;}},
    async readText(uri){const open=vscode.workspace.textDocuments.find(doc=>doc.uri.toString()===uri && doc.isDirty);if(open)return open.getText();return new TextDecoder('utf-8',{fatal:true}).decode(await vscode.workspace.fs.readFile(vscode.Uri.parse(uri)));},
    async list(uri){return (await vscode.workspace.fs.readDirectory(vscode.Uri.parse(uri))).filter(([,type])=>type & (vscode.FileType.File|vscode.FileType.SymbolicLink)).map(([name])=>name);}
  };
  const datasetSnapshot=require('./dataset-provider').register(vscode,context,io);
  const provider={
    openCustomDocument(uri){return {uri,dispose(){}};},
    async resolveCustomEditor(document,panel){
      const key=document.uri.toString(),mediaRoot=vscode.Uri.joinPath(context.extensionUri,'media');
      const state={document,panel,ready:false,model:null,rendered:null,error:null,dependencies:[key],disposed:false,revision:0,timer:null};previews.set(key,state);
      panel.webview.options={enableScripts:true,enableCommandUris:false,localResourceRoots:[mediaRoot]};
      const refresh=async()=>{
        const revision=++state.revision;
        try{
          const roots=(vscode.workspace.workspaceFolders || []).map(folder=>folder.uri.toString());
          const item=await model.loadItem(key,io,roots);if(state.disposed || revision!==state.revision)return;
          state.model=item;state.rendered=null;state.error=null;state.dependencies=item.dependencies;
          panel.webview.options={...panel.webview.options,localResourceRoots:[mediaRoot,...[...new Set(item.dependencies.map(model.parent))].map(uri=>vscode.Uri.parse(uri))]};
          const resource=(uri,version)=>panel.webview.asWebviewUri(vscode.Uri.parse(uri).with({query:"annotorVersion="+encodeURIComponent(version)})).toString();
          const masks=Object.fromEntries(Object.entries(item.masks).map(([id,uri])=>[id,resource(uri,revision)]));
          await panel.webview.postMessage({type:'item',item:{name:model.name(item.mediaUri || key),annotation:item.annotation,kind:item.kind,text:item.text,mediaKey:item.mediaUri,media:item.mediaUri?resource(item.mediaUri,item.mediaVersion):null,masks,warnings:item.warnings,hasAnnotation:!!item.annotationUri,dirty:vscode.workspace.textDocuments.some(doc=>doc.uri.toString()===item.annotationUri && doc.isDirty)}});
        }catch(error){if(state.disposed || revision!==state.revision)return;state.error=error.message;state.model=null;await panel.webview.postMessage({type:'error',message:error.message,hasSource:await io.exists(model.sidecar(key))});}
      };
      const queue=()=>{clearTimeout(state.timer);state.timer=setTimeout(()=>{if(state.ready)void refreshAndWatch();},120);};
      const changed=uri=>state.dependencies.some(dep=>model.same(uri.toString(),dep));
      const subscriptions=[];
      // Watch lexical paths: dataset file/directory symlinks keep their sidecar pairing.
      let watcher;
      try{watcher=vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.parse(model.parent(key)),'*'));subscriptions.push(watcher,watcher.onDidChange(uri=>{if(changed(uri))queue();}),watcher.onDidCreate(uri=>{if(changed(uri) || !state.model?.mediaUri)queue();}),watcher.onDidDelete(uri=>{if(changed(uri))queue();}));}catch{/* Providers without watch support still have Actualiser. */}
      subscriptions.push(vscode.workspace.onDidChangeTextDocument(event=>{if(changed(event.document.uri))queue();}),vscode.workspace.onDidSaveTextDocument(doc=>{if(changed(doc.uri))queue();}));
      // A referenced mask/media may live outside the item's own directory.
      const remoteWatchers=new Map();
      const syncReferences=()=>{if(!state.model)return;for(const [dep,ds] of remoteWatchers)if(!state.dependencies.includes(dep)){for(const d of ds)d.dispose();remoteWatchers.delete(dep);}for(const dep of state.dependencies){if(model.same(model.parent(dep),model.parent(key)) || remoteWatchers.has(dep))continue;
        try{const w=vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.parse(model.parent(dep)),model.name(dep)));const ds=[w,w.onDidChange(queue),w.onDidCreate(queue),w.onDidDelete(queue)];remoteWatchers.set(dep,ds);subscriptions.push(...ds);}catch{}}
      };
      const refreshAndWatch=async()=>{await refresh();syncReferences();};
      subscriptions.push(panel.webview.onDidReceiveMessage(async message=>{
        if(!message || typeof message!=='object')return;
        if(message.type==='ready'){state.ready=true;await refreshAndWatch();}
        else if(message.type==='rendered' && message.media===state.model?.mediaUri && [message.width,message.height,message.bones,message.points].every(v=>Number.isFinite(v)&&v>=0))state.rendered={width:message.width,height:message.height,bones:message.bones,points:message.points};
        else if(message.type==='refresh')await refreshAndWatch();
        else if(message.type==='openDataset')await vscode.commands.executeCommand('annotor.openDataset');
        else if(message.type==='openJson'){
          const target=state.model?.annotationUri || model.sidecar(key);
          if(target && await io.exists(target))await vscode.commands.executeCommand('vscode.openWith',vscode.Uri.parse(target),'default');
        }
      }));
      panel.webview.html=html({nonce:crypto.randomBytes(24).toString('base64'),csp:panel.webview.cspSource,asset:file=>panel.webview.asWebviewUri(vscode.Uri.joinPath(mediaRoot,file)).toString()});
      panel.onDidDispose(()=>{state.disposed=true;clearTimeout(state.timer);for(const disposable of subscriptions)disposable.dispose();if(previews.get(key)===state)previews.delete(key);});
    }
  };
  context.subscriptions.push(vscode.window.registerCustomEditorProvider(VIEW,provider,{supportsMultipleEditorsPerDocument:false,webviewOptions:{retainContextWhenHidden:true}}));
  const open=async resource=>{
    let uri=resource instanceof vscode.Uri?resource:vscode.window.activeTextEditor?.document.uri;
    if(!uri){const input=vscode.window.tabGroups.activeTabGroup.activeTab?.input;uri=input?.uri;}
    if(!uri){const picked=await vscode.window.showOpenDialog({canSelectMany:false,openLabel:'Visualiser l’item Annotor'});uri=picked?.[0];}
    if(uri)await vscode.commands.executeCommand('vscode.openWith',uri,model.name(uri.toString())==='dataset.index.json'?'mimir.annotorDataset':VIEW,{viewColumn:vscode.ViewColumn.Active,preview:true});
  };
  const openDataset=async()=>{
    const picked=await vscode.window.showOpenDialog({canSelectMany:false,openLabel:'Ouvrir la page Fichiers',filters:{'Index de dataset Annotor':['json']}});
    const uri=picked?.[0];if(!uri)return;
    if(model.name(uri.toString())!=='dataset.index.json'){await vscode.window.showErrorMessage('Annotor : choisissez un fichier dataset.index.json.');return;}
    await vscode.commands.executeCommand('vscode.openWith',uri,'mimir.annotorDataset',{viewColumn:vscode.ViewColumn.Active,preview:true});
  };
  const openItem=async()=>{
    const picked=await vscode.window.showOpenDialog({canSelectMany:false,openLabel:'Ouvrir dans la page Annotation',filters:{'Items Annotor':['json','jpg','jpeg','png','webp','gif','bmp','tif','tiff','avif','heic','heif','ppm','pgm','pnm','tga','ico','svg','txt','md','csv','mp4','webm','mov','mkv','wav','mp3','ogg','flac','m4a']}});
    const uri=picked?.[0];if(uri)await vscode.commands.executeCommand('vscode.openWith',uri,VIEW,{viewColumn:vscode.ViewColumn.Active,preview:true});
  };
  context.subscriptions.push(vscode.commands.registerCommand('annotor.openPreview',open));
  context.subscriptions.push(vscode.commands.registerCommand('annotor.openDataset',openDataset));
  context.subscriptions.push(vscode.commands.registerCommand('annotor.openItem',openItem));
  // Read-only API for extension-host integration checks and local automation.
  return {open,viewType:VIEW,datasetSnapshot,snapshot(uri){const state=previews.get(uri.toString());return state?{ready:state.ready,error:state.error,model:state.model,rendered:state.rendered}:null;}};
}
module.exports={activate};
