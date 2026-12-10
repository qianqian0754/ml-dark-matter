"""Fixed-case spatial comparisons, radial profiles and a self-contained report."""
import csv
from html import escape

from matplotlib.patches import Rectangle
import numpy as np

from ..io import SIGMAS, write_csv
from ..stage5_cv.figures import image, number, plt, save, table
from ..stage5_cv.metrics import LABELS, METRICS
from ..structure_metrics import detect_peaks, valid_region
from .detail import high_pass

INK = '#183344'
PALETTE = ('#3d72ab', '#9371ac', '#c0761c', '#bd4248')
SIGNED_LABELS = ('Predicted TV response (pp)', 'True TV response (pp)', 'Signed radial bias (pp)')


def label(setting):
    return 'Original U-Net' if not setting.alpha else f'α {setting.alpha:g} · σ {setting.filter_sigma_px:g} px'


def crop(cdm, geo, size=19):
    contrast = high_pass(np.log10(cdm), 2.)
    region = valid_region(geo)
    peaks = detect_peaks(contrast, region)
    peak = peaks[0] if len(peaks) else np.unravel_index(np.where(region,contrast,-np.inf).argmax(), cdm.shape)
    y, x = [int(np.clip(i-size//2, 0, n-size)) for i, n in zip(peak, cdm.shape)]
    return y, x, size


def spatial(out, case, maps, settings, forecasts, geo):
    cdm = maps[0]
    y, x, size = crop(cdm, geo)
    zoom = np.s_[y:y+size, x:x+size]
    write_csv(out/'crop.csv', [dict(**case, top_px=y, left_px=x, side_px=size)])
    names = ('CDM input', 'True SIDM', *(label(s) for s in settings))
    for k, cross in enumerate(SIGMAS):
        density = np.stack((cdm, maps[k+1], *(forecasts[s.name][k] for s in settings)))
        logs = np.log10(density)
        fields = (logs, 100*(density-cdm)/cdm, logs-logs[1])
        low, high = np.quantile(logs, [.01,.99])
        delta, error = (max(1e-8,float(np.quantile(np.abs(v),.99))) for v in fields[1:])
        scales = ((low,high,'magma','Log density (dex)'), (-delta,delta,'RdBu_r','Change vs CDM (pp)'),
                  (-error,error,'RdBu_r','Signed log error (dex)'))
        fig, axes = plt.subplots(4, len(names), figsize=(12.8,8.4), layout='constrained')
        fig.suptitle(f"Exploratory calibration example  |  SIDM {cross:g}  |  row {case['row']}",
                     color=INK, fontsize=15, weight='bold')
        for r,(vmin,vmax,cmap,text) in enumerate(scales):
            for j, title in enumerate(names):
                ax = axes[r,j]
                im = ax.imshow(fields[r][j], vmin=vmin, vmax=vmax, cmap=cmap,
                               origin='upper', interpolation='nearest')
                ax.set(xticks=[], yticks=[])
                if r == 0:
                    ax.set_title(title, fontsize=9)
                    ax.add_patch(Rectangle((x-.5,y-.5),size,size, fill=False, ec='#37d6cd',lw=1.2))
                    axes[3,j].imshow(logs[j][zoom], vmin=vmin, vmax=vmax, cmap=cmap,
                                     origin='upper', interpolation='nearest')
                    axes[3,j].set(xticks=[], yticks=[])
            bar = fig.colorbar(im, ax=axes[r], shrink=.79, pad=.012)
            bar.ax.tick_params(labelsize=8)
            bar.set_label(text, fontsize=9)
        for ax, text in zip(axes[:,0], ('Log density','Relative change','Signed error','CDM-selected peak crop')):
            ax.set_ylabel(text, fontsize=9)
        save(fig, out, f'spatial_{cross:g}')


def radial(out, profiles, settings, headline):
    fig, axes = plt.subplots(2,3, figsize=(11.6,6.1), sharex=True, layout='constrained')
    fig.suptitle(headline, fontsize=15, weight='bold', color=INK)
    series = [('cdm','CDM input','#87939b',':'), ('truth','True SIDM','#152631','-'),
              *((s.name,label(s), col,ls) for s,col,ls in zip(settings,PALETTE,('--','-.','--','-')))]
    for j,sigma in enumerate(SIGMAS):
        for name,title,color,style in series:
            rows = [r for r in profiles if r['model']==name and r['sigma']==sigma]
            radii = [r['radius_px'] for r in rows]
            for ax,key in zip(axes[:,j], ('density','change_pp')):
                ax.plot(radii,[r[key] for r in rows],color=color,ls=style,lw=1.5,label=title)
                if name == 'truth':
                    ax.fill_between(radii,[r[f'{key}_q25'] for r in rows],[r[f'{key}_q75'] for r in rows],
                                    color=color,alpha=.12,linewidth=0)
        axes[0,j].set(title=f'SIDM {sigma:g}', yscale='log')
        axes[1,j].set(xlabel='Radius (pixels)')
        for ax in axes[:,j]:
            ax.grid(alpha=.19)
    axes[0,0].set(ylabel='Annular linear density')
    axes[1,0].set(ylabel='Density change vs CDM (pp)')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncols=3, fontsize=8, frameon=False)
    save(fig, out, 'radial_profiles')


def build_html(out, calibration, plan, selection, assessment):
    from .experiment import INTERPRETATION
    from .detail import Setting

    with (calibration/'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        sweep = list(csv.DictReader(stream))
    keys = (*METRICS, *INTERPRETATION)
    headers = ('Setting', *LABELS, *SIGNED_LABELS)

    def row_label(row):
        sigma = row['filter_sigma_px']
        return label(Setting(float(sigma) if sigma not in (None,'') else None, float(row['alpha'])))

    def scores(rows):
        return table(headers, [[row_label(r), *(number(float(r[k])) if r[k] not in (None,'') else 'N/A' for k in keys)]
                               for r in rows])

    choice = Setting(**selection['selected'])
    status = 'DEVELOPMENT SMOKE ONLY' if plan['source']['smoke'] else 'FOLD-0 DEVELOPMENT EXPERIMENT'
    scope = ('This run uses a reduced Stage 5 smoke forecast for implementation verification.'
             if plan['source']['smoke'] else
             'Assessment halos are disjoint from calibration and from U-Net fitting. This remains a one-fold development result.')
    parts = [
        f"<p>{scope} Seed {plan['seed']}. {len(plan['roles']['calibration'])//3} calibration halos and "
        f"{len(plan['roles']['assessment'])//3} assessment halos. All three projections stay together.</p>",
        f"<p>Selected on calibration only <strong>{escape(label(choice))}</strong>. "
        f"{escape(selection['rule'])}</p>",
        '<h2>Exploratory calibration sweep</h2>',
        '<p>Each smoothing width has the same exact α=0 forecast, shown once. All settings use the same U-Net archive.</p>',
        scores(r for r in sweep if r['sigma']=='all'),
        '<h2>Assessment after freezing the choice</h2>',
        scores(r for r in assessment if r['sigma']=='all'),
    ]
    for sig in SIGMAS:
        parts.extend((f'<h3>SIDM {sig:g}</h3>', scores(r for r in assessment if r['sigma']==sig)))
    parts.extend([
        '<p>Signed radial bias is the mean of 100 × (predicted annular density − true annular density) / CDM annular '
        'density. Negative values indicate underprediction. Signed TV response is relative to CDM. Radial curves use '
        'equal-halo means and the shaded truth band is the halo interquartile range.</p>',
        '<h2>Matched calibration maps</h2><p>The same CDM-ranked projection and CDM-selected peak crop appear in every '
        'column. Color scales are shared within each comparison row. Signed error is prediction minus truth in log density.</p>',
        *(image(calibration, f'spatial_{sig:g}',f'Calibration spatial comparison for SIDM {sig:g}') for sig in SIGMAS),
        '<h2>Radial profiles</h2>',
        image(calibration,'radial_profiles','Absolute and relative radial profiles on calibration halos'),
        image(out,'radial_profiles','Absolute and relative radial profiles on assessment halos'),
        f"<footer>Source Stage 5 protocol {plan['source']['stage5_protocol']}<br>Stage 6 protocol {plan['protocol_id']}</footer>",
    ])
    (out/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 6 detail preservation</title><style>
body{{margin:0;background:#f0f5f6;color:{INK};font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1260px;margin:auto;background:white;padding:2rem clamp(1rem,4vw,3.5rem)}}
header{{color:#08736c;font-size:.85rem;font-weight:700;letter-spacing:.1em}} h1{{margin:.4rem 0}}
h2{{border-bottom:1px solid #b7ced2;margin-top:2rem}} h3{{margin-bottom:.35rem}}
.table{{overflow:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:.36rem .5rem;border-bottom:1px solid #dbe5e8}}
th{{background:#dbece9}} td:first-child,th:first-child{{text-align:left}} tr:nth-child(even){{background:#f4f8f9}}
img{{display:block;max-width:100%;margin:.85rem 0}} footer{{font-size:.87rem;overflow-wrap:anywhere}}
</style><main><header>{status}</header><h1>Stage 6 detail preservation</h1>{''.join(parts)}</main></html>''',
                                  encoding='utf-8')
