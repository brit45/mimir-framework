'use strict';
function escape(value){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function html({nonce,csp,asset}){
  const scripts=['vendor/overlays.js','vendor/skeleton-model.js','viewer.js'].map(file=>`<script nonce="${escape(nonce)}" src="${escape(asset(file))}"></script>`).join('');
  return `<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${escape(csp)} data: blob:; media-src ${escape(csp)} blob:; style-src ${escape(csp)}; script-src 'nonce-${escape(nonce)}'; connect-src 'none'; frame-src 'none'; form-action 'none';"><title>Annotor — Item</title><link rel="stylesheet" href="${escape(asset('viewer.css'))}"></head><body>
  <header><div class="brand"><strong>ANNOTOR</strong><span class="page-tag">ANNOTATION</span><span id="filename">Chargement…</span></div><div class="actions"><button id="open-dataset" title="Ouvrir la page de navigation des fichiers">Fichiers</button><button id="open-json" title="Ouvrir les annotations dans l’éditeur de texte">JSON</button><button id="refresh" title="Relire les fichiers">Actualiser</button></div></header>
  <div id="message" role="status" hidden></div>
  <main class="annotator-layout">
  <aside class="tools-panel" aria-label="Outils d’affichage"><h2>Affichage</h2><div class="zoom-controls"><button id="fit">Ajuster</button><button id="zoom-out" aria-label="Réduire">−</button><button id="zoom-reset">100 %</button><button id="zoom-in" aria-label="Agrandir">+</button></div><h2>Calques</h2><div id="layers"></div></aside>
  <section class="preview" aria-label="Média et annotations"><div id="viewport"><div id="stage"></div><pre id="text" hidden></pre><div id="empty" hidden></div></div><div id="segments" hidden></div><footer id="media-status"></footer></section>
  <aside class="annotation-panel" aria-label="Panneau d’annotation">
    <div class="tab-list" role="tablist" aria-label="Sections d’annotation">
      <button id="tab-overview" type="button" role="tab" aria-controls="panel-overview" aria-selected="true">Résumé</button>
      <button id="tab-entities" type="button" role="tab" aria-controls="panel-entities" aria-selected="false" tabindex="-1">Entités</button>
      <button id="tab-relations" type="button" role="tab" aria-controls="panel-relations" aria-selected="false" tabindex="-1">Relations</button>
    </div>
    <section id="panel-overview" role="tabpanel" aria-labelledby="tab-overview"><div id="identity-card" class="identity-card" role="group" aria-label="Identité reconnue" hidden><span>Identité reconnue</span><strong id="identity-name"></strong><p id="identity-work" hidden></p></div><h2>Description</h2><p id="caption"></p><details id="alternatives"><summary>Descriptions alternatives</summary><div id="alternative-list"></div></details><div id="summary" class="muted"></div></section>
    <section id="panel-entities" role="tabpanel" aria-labelledby="tab-entities" hidden><div class="section-title"><h2>Entités</h2><button id="all-entities">Tout afficher</button></div><div id="entities"></div><section id="details-section" hidden><h2 id="entity-title"></h2><div id="entity-details"></div></section></section>
    <section id="panel-relations" role="tabpanel" aria-labelledby="tab-relations" hidden><h2>Relations et attributs</h2><pre id="metadata"></pre></section>
  </aside></main>${scripts}</body></html>`;
}
module.exports={html,escape};
