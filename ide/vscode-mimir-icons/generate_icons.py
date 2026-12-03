#!/usr/bin/env python3
"""Original Mimir SVG glyphs, designed on the 24px Material explorer grid."""
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ICONS = ROOT / "icons"
M = '<path d="M3 20V4h4l5 7 5-7h4v16h-4v-9l-5 7-5-7v9z"/>'
GLYPHS = {
    "mimir": ("Mímir", "#62d6a8", M),
    "architecture": ("Architecture · MPK", "#b39ddb", '<path d="M5 5h14v2H5zm0 12h14v2H5zM5 6h2v12H5zm12 0h2v12h-2z"/><path d="M12 8l4 4-4 4-4-4z"/><rect x="2" y="3" width="6" height="6" rx="1"/><rect x="16" y="3" width="6" height="6" rx="1"/><rect x="2" y="15" width="6" height="6" rx="1"/><rect x="16" y="15" width="6" height="6" rx="1"/>'),
    "compiled": ("MPK compilé", "#9575cd", '<path d="M3 3h12v3H6v12h12v-4h3v7H3z"/><path fill="#ffd54f" d="M16 2l-6 11h5l-2 9L23 9h-6l4-7z"/>'),
    "model": ("Modèle", "#81c784", '<path d="M5 5l14 7L5 19m0-14v14m14-7H5" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="5" cy="5" r="3"/><circle cx="5" cy="19" r="3"/><circle cx="19" cy="12" r="3"/><circle cx="5" cy="12" r="2.5"/>'),
    "weights": ("Poids · SafeTensors", "#4dd0e1", '<rect x="3" y="3" width="5" height="5" rx=".7"/><rect x="10" y="3" width="5" height="5" rx=".7"/><rect x="17" y="3" width="4" height="5" rx=".7"/><rect x="3" y="10" width="5" height="5" rx=".7"/><rect x="10" y="10" width="5" height="5" rx=".7"/><rect x="17" y="10" width="4" height="5" rx=".7"/><rect x="3" y="17" width="5" height="4" rx=".7"/><rect x="10" y="17" width="5" height="4" rx=".7"/><rect x="17" y="17" width="4" height="4" rx=".7"/>'),
    "dataset": ("Dataset", "#4db6ac", '<path d="M3 6v12c0 2 4 4 9 4s9-2 9-4V6c-3 3-15 3-18 0zm2 4c4 2 10 2 14 0v2c-4 2-10 2-14 0zm0 5c4 2 10 2 14 0v2c-4 2-10 2-14 0z"/><ellipse cx="12" cy="4.5" rx="9" ry="3.5"/>'),
    "index": ("Index du dataset", "#80cbc4", '<path d="M3 3h3v18H3zm6 1h12v4H9zm0 7h12v4H9zm0 7h12v3H9z"/>'),
    "tokenizer": ("Tokenizer", "#ffca28", '<path d="M2 4h13v5H2zm7 6h13v5H9zm-7 6h13v5H2z"/><path d="M17 4h5v5h-5zM2 10h5v5H2zm15 6h5v5h-5z" opacity=".5"/>'),
    "bpe": ("Fusions BPE", "#ffb74d", '<rect x="2" y="3" width="8" height="7" rx="1"/><rect x="14" y="3" width="8" height="7" rx="1"/><path d="M5 12h3l4 4 4-4h3l-5 6v3h-4v-3z"/>'),
    "checkpoint": ("Checkpoint", "#a5d6a7", '<path d="M3 2h15l3 3v17H3zm3 2v6h11V4zm0 10v6h12v-6z"/><path d="M8 15h8v4H8z"/>'),
    "buffer": ("Tampon / reprise", "#ffab91", '<path d="M3 3h13v3H3zm0 6h9v3H3zm0 6h6v3H3z"/><path d="M21 15a6 6 0 1 1-3-5.2V7l5 4-5 4v-3a3 3 0 1 0 1.8 3z"/>'),
    "training": ("Entraînement", "#ef9a9a", '<path d="M2 3h3v16h17v3H2z"/><path d="M7 14l4-5 4 3 5-8v6h3V1h-9v3h4l-4 5-4-3-5 6z"/>'),
    "inference": ("Inférence", "#64b5f6", '<path d="M4 2l18 10L4 22z"/><path fill="#bbdefb" d="M7 7l9 5-9 5z"/>'),
    "validation": ("Validation", "#81c784", '<path d="M12 2L3 5v6c0 6 9 11 9 11s9-5 9-11V5zm-2 14l-5-5 2-2 3 3 7-6 2 2z"/>'),
    "runtime": ("Runtime / FPGA", "#90caf9", '<path d="M5 5h14v14H5zm3 3v8h8V8zM8 1h2v3H8zm6 0h2v3h-2zM8 20h2v3H8zm6 0h2v3h-2zM1 8h3v2H1zm0 6h3v2H1zm19-6h3v2h-3zm0 6h3v2h-3z"/><rect x="10" y="10" width="4" height="4"/>'),
    "viz": ("Viz", "#ce93d8", '<path d="M2 3h20v15h-8v3h4v2H6v-2h4v-3H2zm3 3v9h14V6z"/><path d="M7 10h2v3H7zm4-3h2v6h-2zm4 2h2v4h-2z"/>'),
    "rawfolder": ("RawFolder", "#ffcc80", '<path d="M2 6l10-4 10 4-10 4zm0 2l9 4v10l-9-4zm11 4l9-4v10l-9 4z"/><path fill="#8d6e63" d="M5 11l4 2v2l-4-2zm10 4l4-2v2l-4 2z"/>'),
    "debugjson": ("DebugJSON", "#90caf9", '<path d="M8 2H5v7l-3 3 3 3v7h3v-8l-2-2 2-2zm8 0h3v7l3 3-3 3v7h-3v-8l2-2-2-2z"/><g fill="#ffb74d"><path d="M10 7h4v2h-4zm-1 3h6v8H9zM8 11h1v2H8zm7 0h1v2h-1zm-7 4h1v2H8zm7 0h1v2h-1z"/><circle cx="12" cy="5" r="1.5"/></g>'),
}
FOLDERS = {
    "mimir": ("Mímir", "mimir", "#4caf89"),
    "architectures": ("_archi", "architecture", "#9575cd"),
    "models": ("Models / model-hub", "model", "#66bb6a"),
    "datasets": ("dataset", "dataset", "#26a69a"),
    "tokenizer": ("tokenizer", "tokenizer", "#ffb300"),
    "checkpoint": ("checkpoint", "checkpoint", "#66bb6a"),
    "spill": (".mimir-spill", "buffer", "#ff8a65"),
    "training": ("training", "training", "#ef5350"),
    "inference": ("inferences", "inference", "#42a5f5"),
    "validation": ("validation", "validation", "#9ccc65"),
    "exports": ("exports", "weights", "#26c6da"),
    "runtimes": ("runtimes / fpga", "runtime", "#5c6bc0"),
    "viz": ("viz", "viz", "#ab47bc"),
    "snapshots": ("snapshots", "checkpoint", "#78909c"),
    "rawfolder": ("RawFolder / final", "rawfolder", "#ffb74d"),
}


def svg(body):
    return '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'+body+'</svg>\n'


def main():
    ICONS.mkdir(parents=True, exist_ok=True)
    assets = {}
    for name, (label, color, glyph) in GLYPHS.items():
        body = f'<g fill="{color}" color="{color}">{glyph}</g>'
        assets['file-'+name] = body
    for name, (label, glyph, color) in FOLDERS.items():
        for opened in (False, True):
            back = f'<path fill="{color}" d="M10 4H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-8z"/>'
            if opened:
                back += '<path fill="#000" opacity=".18" d="M2 8h20v10H2z"/>'
                back += f'<path fill="{color}" d="M5 10h18l-2.5 8.6A2 2 0 0 1 18.6 20H2.2z"/>'
            badge = f'<g transform="translate(10.5 9.5) scale(.52)" fill="#f1f8f6" color="#f1f8f6">{GLYPHS[glyph][2]}</g>'
            assets['folder-'+name+('-open' if opened else '')] = back+badge
    for name, body in assets.items():
        (ICONS/(name+'.svg')).write_text(svg(body))
    # A vector contact sheet showing actual SVGs, including a 16px explorer.
    divider=180+math.ceil(len(GLYPHS)/4)*90+10
    folders_y=divider+59
    height=max(930,folders_y+math.ceil(len(FOLDERS)/4)*68+35)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" viewBox="0 0 1280 {height}">',
           f'<rect width="1280" height="{height}" fill="#11151a"/>',
           '<text x="44" y="58" fill="#62d6a8" font-family="sans-serif" font-size="28" font-weight="bold">MÍMIR / EXPLORER ICONS</text>',
           '<text x="44" y="88" fill="#93a3b5" font-family="sans-serif" font-size="14">24 × 24 SVG · dossiers ouverts / fermés · palette Material</text>',
           f'<rect x="32" y="120" width="245" height="{height-156}" rx="8" fill="#1b2026"/>',
           '<text x="52" y="151" fill="#96a0ae" font-family="sans-serif" font-size="12">EXPLORATEUR · TAILLE RÉELLE</text>']
    def icon(name, x, y, size):
        out.append(f'<g transform="translate({x} {y}) scale({size/24})">{assets[name]}</g>')
    rows = [('folder-mimir-open','tensor-2'),('folder-architectures','_archi'),
            ('folder-checkpoint-open','checkpoint'),('file-checkpoint','model.safetensors'),
            ('file-buffer','tokenizer-preparation.buffer'),('folder-datasets-open','dataset'),
            ('file-index','dataset.index.json'),('folder-exports-open','exports'),
            ('file-architecture','architecture.mpk'),('file-compiled','architecture.mpk.bin'),
            ('file-weights','weights.safetensors'),('folder-tokenizer-open','tokenizer'),
            ('file-tokenizer','tokenizer.json'),('folder-training','training'),
            ('folder-inference','inferences'),('folder-runtimes','runtimes'),
            ('folder-viz','viz'),('folder-spill','.mimir-spill'),('folder-models','mimir-model-hub'),
            ('folder-rawfolder-open','final'),('file-rawfolder','manifest.json'),('file-debugjson','model.Debug.json')]
    for i, (name, label) in enumerate(rows):
        y=174+i*34
        indent=16 if name.startswith('file-') else 0
        icon(name,50+indent,y,16)
        out.append(f'<text x="{74+indent}" y="{y+12}" fill="#c3ccd7" font-family="sans-serif" font-size="11">{html.escape(label)}</text>')
    out.append('<text x="316" y="151" fill="#96a0ae" font-family="sans-serif" font-size="12">FICHIERS</text>')
    for i,(name,(label,_,_)) in enumerate(GLYPHS.items()):
        x=316+(i%4)*230;y=180+(i//4)*90
        icon('file-'+name,x,y,38)
        out.append(f'<text x="{x+52}" y="{y+23}" fill="#d2dae5" font-family="sans-serif" font-size="13">{html.escape(label)}</text>')
    out.append(f'<path d="M316 {divider}H1232" stroke="#303842"/><text x="316" y="{divider+35}" fill="#96a0ae" font-family="sans-serif" font-size="12">DOSSIERS · FERMÉ / OUVERT</text>')
    for i,(name,(label,_,_)) in enumerate(FOLDERS.items()):
        x=316+(i%4)*230;y=folders_y+(i//4)*68
        icon('folder-'+name,x,y,30);icon('folder-'+name+'-open',x+34,y,30)
        out.append(f'<text x="{x+76}" y="{y+20}" fill="#c3ccd7" font-family="sans-serif" font-size="12">{html.escape(label)}</text>')
    out.append('</svg>')
    (ROOT/'preview.svg').write_text(''.join(out))
    (ROOT/'catalog.json').write_text(json.dumps({'files':{k:v[0] for k,v in GLYPHS.items()},'folders':{k:v[0] for k,v in FOLDERS.items()}},ensure_ascii=False,indent=2)+'\n')
    print(f'{len(assets)} original SVGs + preview.svg')


if __name__ == '__main__':
    main()
