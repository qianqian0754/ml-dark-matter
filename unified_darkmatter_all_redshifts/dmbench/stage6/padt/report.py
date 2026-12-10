"""Matched maps, shared peak crops and halo-averaged radial comparison."""
from html import escape

from matplotlib.patches import Rectangle
import numpy as np

from ...io import SIGMAS
from ...stage5_cv.figures import image, number, plt, save, table
from ...stage5_cv.metrics import LABELS as PRIMARY_LABELS, METRICS
from ..figures import crop
from .evaluate import DIAGNOSTICS, LABELS

COLORS = ('#235c91','#48886c','#aa5c1f','#8b6467','#a73555','#286c76','#5a50a1')
COMPARE = dict(cdm='CDM input',truth='True SIDM',**LABELS)
SHORT = dict(unet='B0 · U-Net',identity='B1 · Identity',p1='P1 · Detail',p2='P2 · Radial',
             p3='P3 · Detail + radial',p4='P4 · CDM + radial',h1='Stage 5 H1',**{'h2-full':'Stage 5 H2-full',
             'radial-expert':'Radial expert','fixed':'PADT fixed','tv':'PADT + TV','radial':'PADT + radial',
             'reconstruction':'PADT recon'})
DIAGNOSTIC_LABELS = ('TV response (pp)','True TV response (pp)','Radial bias (pp)','Projected density bias (pp)',
                     'Annulus seam (dex)','Outer rim (dex)','Peak recall','False peaks/map')


def radial(out, profiles, names, title):
    fig, axes = plt.subplots(2,3,figsize=(11.5,6.2),sharex=True,layout='constrained')
    fig.suptitle(title,fontsize=14,weight='bold')
    colors = ('#8b9499','#172d3b',*COLORS)
    for j,sigma in enumerate(SIGMAS):
        for index,(name,color) in enumerate(zip(('cdm','truth',*names),colors)):
            rows = [r for r in profiles if r['model']==name and r['sigma']==sigma]
            radii = [r['radius_px'] for r in rows]
            for axis,key in zip(axes[:,j],('density','change_pp')):
                axis.plot(radii,[r[key] for r in rows],color=color,
                          ls=('-', '--', '-.', ':')[index%4],label=SHORT.get(name,COMPARE[name]))
                if name=='truth':
                    axis.fill_between(radii,[r[f'{key}_q25'] for r in rows],[r[f'{key}_q75'] for r in rows],
                                      color=color,alpha=.12,linewidth=0)
        axes[0,j].set(title=f'SIDM {sigma:g}',yscale='log')
        axes[1,j].set(xlabel='Radius (pixels)')
        for axis in axes[:,j]:
            axis.grid(alpha=.2)
    axes[0,0].set(ylabel='Annular linear density')
    axes[1,0].set(ylabel='Change vs CDM (pp)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=4,fontsize=8,frameon=False)
    save(fig,out,'radial_profiles')


def atlas(out, fields, names, title, example, geo):
    cdm = fields['cdm'].astype(float)
    y,x,size = crop(cdm,geo)
    zoom = np.s_[y:y+size,x:x+size]
    names = ('cdm','truth',*names)
    for k,sigma in enumerate(SIGMAS):
        maps = np.stack((cdm,*[fields[name][k] for name in names[1:]]))
        log = np.log10(maps)
        change, error = 100*(maps-cdm)/cdm, log-log[1]
        low,high = np.quantile(log,[.01,.99])
        delta,err = (max(1e-8,float(np.quantile(np.abs(v),.99))) for v in (change,error))
        fig, axes = plt.subplots(4,len(names),figsize=(max(8,len(names)*1.53+.8),7.2),layout='constrained')
        fig.suptitle(f"{title}  |  SIDM {sigma:g}  |  row {example['row']}",fontsize=14,weight='bold')
        scales = ((log,low,high,'magma','Log density (dex)'),
                  (change,-delta,delta,'RdBu_r','Change vs CDM (pp)'),
                  (error,-err,err,'RdBu_r','Signed log error (dex)'))
        for i,(data,lo,hi,cmap,label) in enumerate(scales):
            for j,name in enumerate(names):
                axis = axes[i,j]
                im = axis.imshow(data[j],vmin=lo,vmax=hi,cmap=cmap,interpolation='nearest',origin='upper')
                axis.set(xticks=[],yticks=[])
                if not i:
                    axis.set_title(SHORT.get(name,COMPARE[name]),fontsize=8)
                    axis.add_patch(Rectangle((x-.5,y-.5),size,size,fill=False,ec='#42ded1',lw=1))
                    axes[3,j].imshow(log[j][zoom],vmin=lo,vmax=hi,cmap=cmap,interpolation='nearest',origin='upper')
                    axes[3,j].set(xticks=[],yticks=[])
            bar = fig.colorbar(im,ax=axes[i],shrink=.78,pad=.012)
            bar.ax.tick_params(labelsize=7)
            bar.set_label(label,fontsize=8)
        axes[3,0].set_ylabel('CDM peak crop',fontsize=8)
        save(fig,out,f'spatial_{sigma:g}')


def render(out, result, state, geo, title, models):
    figures = out/'figures'
    figures.mkdir()
    status = 'Smoke test' if state['smoke'] else 'Fold-0 development'
    headline = f'{status} · {title}'
    names = tuple(dict.fromkeys(n for n in models if n in result['images']))
    radial(figures,result['radial_profiles'],names,headline)
    atlas(figures,result['images'],names,headline,result['example'],geo)
    primary, supplements = [], []
    for scope in ('all',*SIGMAS):
        rows = [r for r in result['summary'] if r['sigma']==scope]
        primary.extend((f'<h3>Scope {scope}</h3>',table(('Model','Halos',*PRIMARY_LABELS),
                       [[LABELS[r['model']],r['n_halos'],*(number(r[k]) for k in METRICS)] for r in rows])))
        supplements.extend((f'<h3>Scope {scope}</h3>',table(('Model',*DIAGNOSTIC_LABELS),
                           [[LABELS[r['model']],*(number(r[k]) for k in DIAGNOSTICS)] for r in rows])))
    plots = [image(out,'radial_profiles','Absolute and relative halo-averaged radial profiles')]
    plots.extend(image(out,f'spatial_{s:g}',f'Matched density, relative change, signed error and peak crop for SIDM {s:g}')
                 for s in SIGMAS)
    (out/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>{escape(headline)}</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{margin:2rem auto;max-width:1370px;padding:0 1rem;font:15px/1.5 system-ui;color:#183344}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}} .table{{overflow:auto}}
th,td{{text-align:right;padding:.35rem .55rem;border-bottom:1px solid #e0e8ea}}
td:first-child,th:first-child{{text-align:left}} th{{background:#e0eeeb}} img{{display:block;max-width:100%;margin:1rem auto}}
header{{color:#076762;font-weight:700;letter-spacing:.07em}} footer{{overflow-wrap:anywhere}}</style>
<header>STAGE 6 · PHYSICS-GUIDED ADAPTIVE DENSITY TRANSFORMATIONS</header><h1>{escape(headline)}</h1>
<p>Independent training and monitor roles. Each halo contributes once per scope. Figures use the median CDM mass-proxy
halo in this partition, and a fixed CDM-selected crop shared across models and cross sections.</p>
<h2>Primary Stage 5 benchmark</h2>{''.join(primary)}
<h2>Physical interpretation</h2><p>Negative density bias means underprediction. Seam and rim values measure changes in the log
annular correction factor across neighbouring pixels. The inherited H1/H2 forecast archives lack correction factors, so their
seam values are unavailable. Peak matches use the Stage 4 detector and tolerance.</p>{''.join(supplements)}
<h2>Matched figures</h2>{''.join(plots)}<footer>Protocol {state['protocol_id']}</footer></html>''',encoding='utf-8')
