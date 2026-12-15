"""Freeze aggregate evidence and generate publication figures; no new experiments."""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import collections
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/packing-preprint-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/packing-preprint-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'; FIG = HERE / 'figures'
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
FILES = {
    'aud_excluded': 'tests_confirm/out/AUD1_rstboth.json',
    'aud_raw': 'tests_confirm/out/AUD1.json',
    'u1_base': 'tests_confirm/out/U1_base.json',
    'u1_explain': 'U1/U1_a.json',
    'ch3_init': 'tests_confirm/out/CH3_INIT.json',
    'ledger': 'tests_confirm/pred_rows.json',
    'transfer': 'NEXT3_20261104/transfer.json',
    'taxonomy': 'NEXT3_20261104/taxonomy.json',
    'followup_validation': 'NEXT3_20261104/validation.json',
    'rated': 'tests_confirm/out/A_results.json',
    'matched_control': 'PILOT_MATCHED_20261106/summary.json',
    'matched_validation': 'PILOT_MATCHED_20261106/validation.json',
    'equal_norm_pilot': 'PILOT_INTERFERENCE_20261106/summary.json',
}


def label(c):
    p, L = c.rsplit('_L', 1)
    n = {'g2b': 'Gemma 2 2B', 'g9': 'Gemma 2 9B', 'l8': 'Llama 3.1 8B', 'q3_8b': 'Qwen3 8B'}
    return f"{n.get(p, 'Gemma 3 ' + p.replace('g3_', '').upper())} / L{L}"


def ordered():
    return ([f'g2b_L{L}' for L in [5, 12, 20]] + [f'g9_L{L}' for L in [9, 20, 31]] +
            [f'g3_{m}_L{L}' for m, ls in [('270m', [5,9,15]), ('1b',[7,13,22]), ('4b',[9,17,29]),
                                          ('12b',[12,24,41]), ('27b',[16,31,53])] for L in ls] +
            [f'l8_L{L}' for L in [8,16,24]] + [f'q3_8b_L{L}' for L in [9,18,27]])


def main():
    manifest = {}; data = {}
    original_sources_available = all((ROOT/path).exists() for path in FILES.values())
    for name, path in FILES.items():
        p = ROOT/path if original_sources_available else DATA/f'{name}.json'
        raw = p.read_bytes(); data[name] = json.loads(raw)
        if original_sources_available:
            (DATA / f'{name}.json').write_bytes(raw)
            manifest[name] = {'source': path, 'sha256': hashlib.sha256(raw).hexdigest()}
    if not original_sources_available:
        manifest=json.loads((DATA/'sources.json').read_text())
        for name in FILES:
            assert hashlib.sha256((DATA/f'{name}.json').read_bytes()).hexdigest()==manifest[name]['sha256']
    else:
        manifest['null_table'] = {'source': 'CONFIRM_results.md, NULL-GEO TopK and matched-L0 section',
                             'sha256': hashlib.sha256((ROOT/'CONFIRM_results.md').read_bytes()).hexdigest(),
                             'note': 'Table transcribed from the checked completed-results section; not estimated anew'}
    (DATA/'sources.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows = []
    for c in ordered():
        a = data['aud_excluded']['cells'][c]
        rows.append({'cell': c, 'label': label(c), 'recipe': 'TopK-trained' if c.startswith(('l8','q3')) else 'JumpReLU',
                     'n_entropy': a['size~tokH']['n'], **{k:a[v]['rho'] for k,v in
                       [('size_density','size~density'), ('size_tightness','size~tight'), ('size_entropy','size~tokH')]}})
    with (DATA/'cells.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    nulls = [
        ['JumpReLU', 'Real', .581, .497, .867],
        ['JumpReLU', 'Gaussian', .219, .103, .530],
        ['JumpReLU', 'Shuffled', .022, .020, .671],
        ['TopK', 'Real', .660, .519, .863],
        ['TopK', 'Gaussian', .499, .335, .677],
        ['TopK', 'Shuffled', .601, .440, .728],
    ]
    (DATA/'nulls.json').write_text(json.dumps(nulls, indent=2)+'\n')
    jr = [x['size_entropy'] for x in rows if x['recipe']=='JumpReLU']
    assert len(rows)==27 and len(jr)==21 and max(jr)<0
    assert all(x['size_density']>0 and x['size_tightness']>0 for x in rows)
    assert sum(x['size_entropy']<0 for x in rows)==25
    assert len(data['ledger'])==48
    assert len(data['transfer']['results'])==280
    pairs=[v['raw']['size']['auroc']-v['raw']['log_enc']['auroc'] for v in data['u1_base'].values() if isinstance(v,dict) and 'raw' in v]
    audit={'main_cells':len(rows),'jumprelu_cells':len(jr),'jumprelu_entropy_median':float(np.median(jr)),
           'size_norm_median_paired_auroc_difference':float(np.median(pairs)),
           'ledger_counts':dict(collections.Counter('PASS' if x[3].startswith('PASS') else x[3] for x in data['ledger'])),
           'status':'Core aggregate claims checked; concentration inferences withheld after measurement audit; no original extraction rerun'}
    (DATA/'claim_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    a=np.array([[r[k] for k in ['size_density','size_tightness','size_entropy']] for r in rows])
    fig, ax=plt.subplots(figsize=(6.5,6.5),layout='constrained')
    im=ax.imshow(a,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
    ax.set_yticks(range(27),[r['label'] for r in rows],fontsize=7.5)
    ax.set_xticks(range(3),['Density','Tightness','Token entropy'],fontsize=9)
    ax.xaxis.tick_top()
    for i in range(27):
        for j in range(3):ax.text(j,i,f'{a[i,j]:+.2f}',ha='center',va='center',fontsize=7.5,color='white' if abs(a[i,j])>.62 else 'black')
    for y in [5.5,20.5,23.5]:ax.axhline(y,color='white',lw=2)
    fig.colorbar(im,ax=ax,shrink=.65,label='Partial Spearman with size')
    fig.savefig(FIG/'core_panel.png',dpi=230);plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(6.7,2.7),layout='constrained')
    ba=data['u1_explain']['balanced_acc_by_size_decile_small_to_large']
    axes[0].plot(range(1,11),ba,'o-',color='#205777',ms=4)
    axes[0].axhline(.5,ls=':',color='#888888');axes[0].set_ylim(.48,.75)
    axes[0].set(xlabel='Size decile (small to large)',ylabel='Explanation balanced accuracy',title='Gemma 2B, layer 12')
    axes[0].set_xticks([1,3,5,7,10])
    for prefix,col,name in [('g','#205777','Gemma'),('l','#b9651a','Llama'),('q','#6b4c91','Qwen')]:
        d=[v['excl'] for k,v in data['u1_base'].items() if k.startswith(prefix) and isinstance(v,dict) and 'excl' in v]
        axes[1].scatter([v['log_enc']['auroc'] for v in d],[v['size']['auroc'] for v in d],s=22,color=col,label=name,alpha=.8)
    axes[1].plot([.5,.95],[.5,.95],ls='--',color='#aaaaaa',lw=1)
    axes[1].set(xlim=(.5,.95),ylim=(.5,.95),xlabel='Encoder norm AUROC',ylabel='Size AUROC',title='Token locking, 27 cells')
    axes[1].legend(fontsize=6.5,loc='lower right',frameon=False)
    fig.savefig(FIG/'diagnostics.png',dpi=230);plt.close(fig)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
