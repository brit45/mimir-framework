'use strict';
const crypto=require('node:crypto');
const {escape}=require('./html');
const {parseDataset}=require('./dataset');
const model=require('./model');
const VIEW='mimir.annotorDataset';
function register(vscode,context,io){
  const states=new Map();
  const provider={openCustomDocument(uri){return {uri,dispose(){}};},async resolveCustomEditor(document,panel){
    const key=document.uri.toString(),media=vscode.Uri.joinPath(context.extensionUri,'media');let dataset=null,disposed=false,revision=0,timer;
    const state={dataset:null,error:null,rendered:null};states.set(key,state);
    panel.webview.options={enableScripts:true,localResourceRoots:[media]};
    const refresh=async()=>{const version=++revision;try{
      const stat=await io.stat(key);if(stat.size>model.MAX_JSON)throw new Error('L’index dépasse 16 Mio.');
      const next=parseDataset(await io.readText(key),key);if(disposed||version!==revision)return;dataset=next;state.dataset=next;state.error=null;
      await panel.webview.postMessage({type:'dataset',dataset:next});
    }catch(error){if(!disposed&&version===revision){dataset=null;state.dataset=null;state.error=error.message;await panel.webview.postMessage({type:'error',message:error.message});}}};
    const queue=()=>{clearTimeout(timer);timer=setTimeout(refresh,120);};
    const subscriptions=[panel.webview.onDidReceiveMessage(async message=>{
      if(!message||typeof message!=='object')return;
      try{
        if(message.type==='ready'||message.type==='refresh')await refresh();
        else if(message.type==='datasetRendered')state.rendered={rows:message.rows,folder:message.folder};
        else if(message.type==='source')await vscode.commands.executeCommand('vscode.openWith',document.uri,'default');
        else if(message.type==='openItem')await vscode.commands.executeCommand('annotor.openItem');
        else if(message.type==='open'&&dataset){
          const entry=dataset.entries.find(e=>e.id===message.id);if(!entry)return;
          const target=message.annotation?entry.annotationUri:entry.uri;if(!target)return;
          if(!await io.exists(target))throw new Error('Fichier introuvable : '+model.name(target));
          await vscode.commands.executeCommand('vscode.openWith',vscode.Uri.parse(target),message.annotation||!model.kind(target)?'default':'mimir.annotorItem',{viewColumn:vscode.ViewColumn.Beside,preview:true});
        }
      }catch(error){void vscode.window.showErrorMessage('Annotor : '+error.message);}
    }),vscode.workspace.onDidChangeTextDocument(e=>{if(model.same(e.document.uri.toString(),key))queue();})];
    try{const w=vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.parse(model.parent(key)),model.name(key)));subscriptions.push(w,w.onDidChange(queue),w.onDidCreate(queue),w.onDidDelete(queue));}catch{}
    const nonce=crypto.randomBytes(24).toString('base64'),asset=file=>escape(panel.webview.asWebviewUri(vscode.Uri.joinPath(media,file)).toString());
    panel.webview.html=`<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${escape(panel.webview.cspSource)}; script-src 'nonce-${nonce}';"><link rel="stylesheet" href="${asset('dataset.css')}"><title>Annotor — Fichiers</title></head><body>
<header><div class="brand"><strong>ANNOTOR</strong><span class="page-tag">FICHIERS</span></div><div class="header-actions"><button id="open-item">Annoter un fichier</button><button id="source">Index JSON</button><button id="refresh">Actualiser</button></div></header>
<main><section class="workspace" aria-label="Explorateur de fichiers">
<section class="filters" aria-label="Filtres du dataset"><label>Profil <select id="profile"></select></label><label>Partition <select id="split"></select></label><label class="search">Rechercher <input id="query" type="search" placeholder="Nom ou chemin…"></label></section>
<nav id="breadcrumbs" aria-label="Dossiers"></nav><p id="status" role="status">Chargement…</p><p id="error" role="alert" hidden></p>
<section class="listing" aria-label="Fichiers"><div class="table-scroll"><table><thead><tr><th>Nom</th><th>Type</th><th>Partition</th><th>Taille</th><th>Annotations</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<footer><button id="previous">Précédent</button><span id="page"></span><button id="next">Suivant</button></footer>
</section></main>
<script nonce="${nonce}" src="${asset('dataset-browser.js')}"></script><script nonce="${nonce}" src="${asset('dataset.js')}"></script></body></html>`;
    panel.onDidDispose(()=>{disposed=true;states.delete(key);clearTimeout(timer);subscriptions.forEach(d=>d.dispose());});
  }};
  context.subscriptions.push(vscode.window.registerCustomEditorProvider(VIEW,provider,{webviewOptions:{retainContextWhenHidden:true}}));
  return uri=>states.get(uri.toString())||null;
}
module.exports={register,VIEW};
