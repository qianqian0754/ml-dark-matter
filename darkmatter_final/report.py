"""Publish the unified scientific report, LaTeX tables and writing references."""
from html import escape

from dmbench.final_benchmark.metrics import LABELS, METRICS, SPATIAL
from dmbench.io import SIGMAS, digest, read_json, write_csv

from . import PROJECT
from .ablation import DESIGN
from .artifacts import csv_records, implementation, publication, verify_output
from .models import MODELS

METRIC_NAMES = dict(zip(METRICS, LABELS))
METHODS = PROJECT/'docs/METHODS.md'
LIMITS = (
    'All scores are development out-of-fold estimates. Historical CDM/SIDM0.1 exploratory metrics covered all 624 '
    'projections in the current internal held-out partition. At z=0, 31 current held-out halos were in the earlier '
    'formal development/refit set and another 15 had been scored. The frozen all-redshift fits use development rows only.',
    'Simple Function and Random Forest fit four development folds. The neural models fit three plus a separate '
    'monitor and use fixed epoch-30 forecasts. PADT adds radial pretraining and transfer. Intervals condition on '
    'the existing fitted models and snapshot halo grouping. Cross-redshift lineage and seed sensitivity remain unquantified.',
    'A Gaussian high-pass residual measures reconstruction at a fixed projected pixel scale. Central contrast can '
    'cancel a common reduction bias. Population mean response agreement does not establish per-halo accuracy.',
)


def _number(value, metric):
    return f'{float(value):.{4 if metric.endswith("_dex") else 3}f}'


def _name(name):
    return MODELS.get(name, name)


def _plain_table(headers, rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join('---' for _ in headers)+'|\n'+''.join(
        '| '+' | '.join(map(str, row))+' |\n' for row in rows)


def _table(headers, rows, winners=()):
    head = ''.join(f'<th scope="col">{escape(str(key))}</th>' for key in headers)
    body = []
    for i,row in enumerate(rows):
        fields = [f'<th scope="row">{escape(str(row[0]))}</th>']
        for j,v in enumerate(row[1:]):
            value = escape(str(v))
            fields.append(f'<td><strong>{value}</strong></td>' if (i,j) in winners else f'<td>{value}</td>')
        body.append('<tr>'+''.join(fields)+'</tr>')
    return '<div class="table"><table><thead><tr>'+head+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'


def _metric_rows(rows, metrics):
    return [[_name(r['model']), *(_number(r[key],key) for key in metrics)] for r in rows]


def _metrics(rows, metrics=METRICS, emphasize=False):
    best = set()
    if emphasize:
        for j,key in enumerate(metrics):
            best.add((min(range(len(rows)), key=lambda i:float(rows[i][key])),j))
    return _table(['Method', *(METRIC_NAMES[k] for k in metrics)], _metric_rows(rows,metrics), best)


def _details(title, html, opened=False):
    return f'<details{" open" if opened else ""}><summary>{escape(title)}</summary>{html}</details>'


def _downloads(directory, names):
    return '<p class="downloads">'+''.join(f'<a href="../{directory}/{name}">{escape(name)}</a>' for name in names)+'</p>'


def _image(figure, linked=True):
    return ('<figure><a href="../figures/'+figure['pdf']+'"><img loading="lazy" src="../figures/'+
            figure['png']+'" alt="'+escape(figure['caption'],quote=True)+'"></a>' +
            ('<figcaption>'+escape(figure['caption'])+
             ' <a href="../figures/'+figure['pdf']+'">PDF</a></figcaption>' if linked else '')+'</figure>')


def _latex(rows):
    head = r'''\begin{table*}[t]
\centering
\small
\caption{Five-fold development CV on 834 snapshot halos (2,502 projections).
Lower is better. Log, LF and HF errors are in dex. Radial and CC errors are in percentage points.}
\label{tab:development-benchmark}
\begin{tabular}{lrrrrr}
\toprule
Method & Log MAE & LF-MAE & HF-MAE & Radial MAE & CC-MAE \\
\midrule
'''
    best = {key:min(float(r[key]) for r in rows) for key in METRICS}
    stream = []
    for row in rows:
        values = [_number(row[k],k) for k in METRICS]
        cells = [r'\textbf{'+v+'}' if float(row[k])==best[k] else v for k,v in zip(METRICS,values)]
        stream.append(' & '.join([_name(row['model']),*cells])+r' \\')
    return head+'\n'.join(stream)+'\n'+r'''\bottomrule
\end{tabular}
\end{table*}
'''


def _facts(benchmark, ablation, ranks, comparisons):
    by = {r['model']:r for r in ranks}
    pairs = {(r['model'],r['reference'],r['metric']):r for r in comparisons if r['sigma']=='overall'}
    core = {(r['model'],r['sigma']):float(r['mean_central_reduction_pp'])
            for r in csv_records(benchmark/'central_responses.csv')}
    ab = {(r['model'],r['reference'],r['metric']):r for r in
          csv_records(ablation/'paired_comparisons.csv') if r['sigma']=='overall'}
    log, lf, hf, radial, cc = METRICS

    def value(model, metric):
        return _number(by[model][metric], metric)

    def diff(row):
        k = row['metric']
        return f'{_number(row["difference"],k)} [{_number(row["ci_low"],k)}, {_number(row["ci_high"],k)}]'

    def gain(k, ref):
        return -float(pairs['padt-radial',ref,k]['relative_difference_pct'])

    return (
        ('Learned and analytical predictions',
         f'All three learned methods have lower errors than Simple Function on all five scores. '
         f'Simple Function has Log MAE {value("simple_function",log)} dex and Radial Change MAE '
         f'{value("simple_function",radial)} pp. It improves on Identity in HF-MAE and CC-MAE, with higher Log, LF '
         f'and radial errors. PADT reduces Log MAE by {gain(log,"simple_function"):.1f}% and radial error by '
         f'{gain(radial,"simple_function"):.1f}% relative to Simple Function.'),
        ('Spatial reconstruction and radial fidelity',
         f'U-Net has the lowest Log, LF and HF errors ({value("matched-unet",log)}, {value("matched-unet",lf)} '
         f'and {value("matched-unet",hf)} dex). PADT has the lowest radial error at {value("padt-radial",radial)} pp. '
         f'Its change versus U-Net is {diff(pairs["padt-radial","matched-unet",radial])} pp '
         f'({gain(radial,"matched-unet"):.1f}% lower), and versus RF it is {diff(pairs["padt-radial","rf",radial])} pp. '
         f'Its HF-MAE is {-gain(hf,"matched-unet"):.2f}% higher than U-Net. That exceeds the earlier 5% '
         f'reconstruction ceiling. No PADT variant met all earlier balanced guardrails at 1%, 3% or 5%.'),
        ('Central physical response',
         'Mean central reductions for PADT versus truth at 0.1, 0.3 and 1.0 cm²/g are ' +
         ', '.join(f'{core["padt-radial",str(s)]:.2f} vs {core["truth",str(s)]:.2f}' for s in SIGMAS) +
         f' pp. RF has the lowest individual-halo CC-MAE ({value("rf",cc)} pp), followed by PADT '
         f'({value("padt-radial",cc)} pp). PADT minus RF CC-MAE is {diff(pairs["padt-radial","rf",cc])} pp. '
         'The paired PADT minus U-Net CC-MAE interval includes zero.'),
        ('PADT components and training objectives',
         f'The radial expert changes radial MAE by {diff(ab["radial-expert","p4",radial])} pp versus the prior. '
         f'Adaptive detail changes HF-MAE by {diff(ab["padt-adaptive","padt-fixed",hf])} dex versus fixed detail. '
         f'At the same architecture, adding radial supervision changes radial MAE by '
         f'{diff(ab["padt-radial","padt-adaptive",radial])} pp. At the strongest TV weight, radial error is higher '
         f'than without TV. Reducing reconstruction weight can preserve or improve radial error while making '
         f'pixel reconstruction worse. These patterns are consistent with objective trade-offs. The comparisons '
         f'do not isolate a causal relationship to three-dimensional substructure.'),
    )


def report(results):
    benchmark, ablation, figures = (results/name for name in ('benchmark','padt_ablation','figures'))
    for path in (benchmark, ablation, figures):
        verify_output(path)
    figure_receipt = read_json(figures/'completion.json')['identity']
    if (figure_receipt['benchmark_sha256'] != digest(benchmark/'completion.json') or
            figure_receipt['ablation_sha256'] != digest(ablation/'completion.json')):
        raise ValueError('The report and figures must use the same published results')
    identity = dict(operation='report', figure_sha256=digest(figures/'completion.json'),
                    research_methods_sha256=digest(METHODS), implementation=implementation(__file__))
    with publication(results/'report', identity) as out:
        if out is not None:
            render(out, benchmark, ablation, figures)


def render(out, benchmark, ablation, figures):
    ranks = csv_records(benchmark/'overall_benchmark.csv')
    if [r['model'] for r in ranks] != list(MODELS):
        raise ValueError('Main report requires the five approved methods in registry order')
    comparisons = csv_records(benchmark/'paired_comparisons.csv')
    items = {figure['id']:figure for figure in read_json(figures/'figures.json')}
    facts = _facts(benchmark,ablation,ranks,comparisons)
    table = _plain_table(['Method',*LABELS], _metric_rows(ranks,METRICS))
    results_text = '\n'.join(f'## {title}\n\n{p}\n' for title,p in facts)
    boundaries = '\n'.join('- '+text for text in LIMITS)
    (out/'RESULTS_ANALYSIS.md').write_text(
        '# Development results\n\n'+table+'\n'+results_text+'\n## Limitations\n\n'+boundaries+
        '\n\n[Benchmark and source tables](index.html#benchmark) · [PADT investigation](index.html#investigation)\n',
        encoding='utf-8')
    (out/'PAPER_TECHNICAL_REFERENCE.md').write_text(METHODS.read_text()+
        '\n## Verified development benchmark\n\n'+table+'\n'+results_text+'\n## Limitations\n\n'+boundaries+
        '\n\n[Results and source table links](index.html) · [Figure inventory](FIGURE_INVENTORY.md)\n',encoding='utf-8')
    inventory = _plain_table(['Figure', 'PDF', 'PNG', 'Result source'], (
        (item['caption'], f'[PDF](../figures/{item["pdf"]})', f'[PNG](../figures/{item["png"]})',
         item['source']) for item in items.values()))
    (out/'FIGURE_INVENTORY.md').write_text('# Development figure inventory\n\n'+inventory,encoding='utf-8')
    (out/'benchmark_table.tex').write_text(_latex(ranks),encoding='utf-8')
    write_csv(out/'benchmark_table.csv', [dict(method=_name(row['model']), model=row['model'],
                                              **{k:row[k] for k in METRICS}) for row in ranks])
    html = _render_html(benchmark, ablation, ranks, comparisons, items, facts)
    (out/'index.html').write_text(html,encoding='utf-8')


def _render_html(benchmark, ablation, ranks, comparisons, items, facts):
    benchmark_body = _metrics(ranks, emphasize=True)
    benchmark_body += '<p>Lower values are better. The lowest value in each column is bold.</p>'
    benchmark_body += '<p class="downloads"><a href="benchmark_table.csv">Paper table CSV</a><a href="benchmark_table.tex">LaTeX table</a></p>'
    for file,key,label in (('per_cross_section','sigma','Cross-section'),('per_redshift','redshift','Redshift')):
        records = csv_records(benchmark/f'{file}.csv')
        partition = []
        for item in sorted({r[key] for r in records}, key=float):
            metrics = SPATIAL if key == 'sigma' else METRICS
            partition.append(f'<h3>{label} {item}'+(' cm²/g' if key=='sigma' else '')+'</h3>'+
                             _metrics([r for r in records if r[key]==item],metrics))
        benchmark_body += _details(f'{label} results',''.join(partition))
    padt = {(r['reference'],r['metric']):r for r in comparisons if r['sigma']=='overall' and r['model']=='padt-radial'}
    baseline = tuple(n for n in MODELS if n != 'padt-radial')
    def percent(reference,metric):
        return f'{float(padt[reference,metric]["relative_difference_pct"]):+.2f}%'
    benchmark_body += '<h3>PADT-Net relative to each baseline</h3><p>Percent change in error. Negative values indicate lower error.</p>'
    benchmark_body += _table(['Baseline',*LABELS], [[_name(ref), *(percent(ref,k) for k in METRICS)] for ref in baseline])
    pairs = [r for r in comparisons if r['sigma']=='overall' and r['metric'] in METRICS]
    benchmark_body += _details('Paired overall differences and 95% intervals',
        _table(['Comparison','Metric','Difference','95% interval'], [
            (f'{_name(r["model"])} vs {_name(r["reference"])}', METRIC_NAMES[r['metric']],
             _number(r['difference'],r['metric']),
             f'[{_number(r["ci_low"],r["metric"])}, {_number(r["ci_high"],r["metric"])}]') for r in pairs]))
    benchmark_body += _downloads('benchmark',['overall_benchmark.csv','per_cross_section.csv','per_redshift.csv',
        'per_fold.csv','per_projection.csv','per_halo.csv','paired_comparisons.csv','provenance.json'])

    maps = _image(items['main/spatial_reconstruction'])
    maps += '<p>One halo at each CDM-only mass quantile in each fold, with projection zero. All three SIDM cross-sections are shown in the gallery. Each map row uses a common scale across methods.</p>'
    for fold in range(5):
        thumbnails = ''.join(_image(v) for k,v in items.items() if k.startswith(f'supplementary/gallery/fold{fold}_'))
        maps += _details(f'Fold {fold} gallery · nine comparisons', thumbnails)

    profiles = ''.join(_image(items[key]) for key in ('main/radial_profiles',
        'supplementary/central_radial_zoom','supplementary/radial_error'))
    profiles += '<p>Profile curves show the equal-halo population mean. The radial error curve takes the absolute error within each projection before pooling.</p>'
    for fold in range(5):
        profiles += _details(f'Fold {fold} individual profiles',
                             ''.join(_image(v) for k,v in items.items() if k.startswith(f'supplementary/profiles/fold{fold}_')))
    profiles += _downloads('benchmark',['absolute_profiles.csv','radial_profiles.csv','radial_errors.csv','individual_profiles.csv','representatives.csv'])

    physical = _image(items['main/central_responses'])+_image(items['supplementary/central_halo_errors'])
    physical += '<p>Central response uses r &lt; 2 px. Population means and adjacent contrasts describe aggregate responses. CC-MAE measures matched individual-halo contrast errors. Single-channel central response errors are supplied separately.</p>'
    physical += _downloads('benchmark',['central_responses.csv','central_contrasts.csv',
                                        'central_halo_errors.csv','central_single_channel_errors.csv'])

    records = csv_records(ablation/'comparison_tables.csv')
    panels = {'architecture':('radial_expert','detail'), 'radial':('radial_supervision',), 'tv':('tv',),
              'balance':('balance',), 'additional':('additional_losses',), 'multi':('multi_objective','tradeoff')}
    investigation = '<p>Fixed architecture and loss comparisons on the same development folds. These experiments support the component analysis and retain their original objectives.</p>'
    for group, settings in DESIGN.items():
        group_rows = [r for r in records if r['group']==group]
        investigation += _details(settings['title'], _metrics(group_rows)+''.join(
            _image(items[f'supplementary/ablation/{key}']) for key in panels[group]), group=='architecture')
    investigation += _downloads('padt_ablation',['comparison_tables.csv','paired_comparisons.csv','loss_coefficients.csv',
                                                'physical_metrics.csv','provenance.json'])

    interpretation = ''.join(f'<h3>{escape(title)}</h3><p>{escape(text)}</p>' for title,text in facts)
    interpretation += '<h3>Limitations</h3><ul>'+''.join(f'<li>{escape(text)}</li>' for text in LIMITS)+'</ul>'
    interpretation += '<p class="downloads"><a href="RESULTS_ANALYSIS.md">Results analysis</a><a href="PAPER_TECHNICAL_REFERENCE.md">Paper technical reference</a><a href="FIGURE_INVENTORY.md">Figure inventory</a></p>'
    sections = (('benchmark','Benchmark',benchmark_body),('spatial','Spatial predictions',maps),
                ('profiles','Radial profiles',profiles),('central','Central responses',physical),
                ('investigation','PADT investigation',investigation),('findings','Findings and limitations',interpretation))
    nav = ''.join(f'<a href="#{key}">{title}</a>' for key,title,_ in sections)
    body = ''.join(f'<section id="{key}"><h2>{title}</h2>{text}</section>' for key,title,text in sections)
    return HEADER+f'<nav aria-label="Results">{nav}</nav><main>{body}</main></body></html>\n'


HEADER = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CDM to SIDM · Development benchmark</title>
<style>
:root{color:#162532;background:#f4f7f7;font:16px/1.55 system-ui,sans-serif;scroll-behavior:smooth}
body{margin:0}header,nav,main{width:min(1100px,calc(100% - 3rem));margin:auto}
header{padding:3.6rem 0 1.7rem;border-bottom:1px solid #bacaca}
header p{margin:.3rem 0;color:#34585a}h1{font:600 clamp(2.2rem,5.5vw,4rem)/1.07 Georgia,serif;margin:.4rem 0 1rem;letter-spacing:-.035em}
nav{display:flex;flex-wrap:wrap;gap:.35rem 1.35rem;padding:1rem 0;border-bottom:1px solid #cfdada}
a{color:#006864;text-underline-offset:.18em}a:hover{color:#27488a}
main{padding:1.2rem 0 4rem}section{margin:1.2rem 0 2.5rem;padding:clamp(.9rem,2.8vw,2rem);background:#fff;border:1px solid #e0e8e8;border-radius:.35rem}
h2{font:600 1.9rem/1.15 Georgia,serif;letter-spacing:-.015em;margin:.1rem 0 1rem}
h3{font-size:1.08rem;margin:1.4rem 0 .35rem}.table{overflow:auto;margin:.8rem 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.90rem}
th,td{text-align:right;padding:.53rem .65rem;border-bottom:1px solid #e0e8e8;vertical-align:top}
th:first-child{text-align:left}thead th{background:#eaf2f1}tbody th{font-weight:550;min-width:8rem}
strong{color:#005f55}details{margin:.75rem 0;border-top:1px solid #dce6e6;padding:.65rem .4rem}
summary{cursor:pointer;font-weight:650;color:#155a57}figure{margin:1.1rem 0 1.35rem}figure img{display:block;width:100%;height:auto;max-height:770px;object-fit:contain;background:white}
figcaption{font-size:.88rem;color:#4b6168;margin:.45rem 0}.downloads{display:flex;flex-wrap:wrap;gap:.35rem 1rem;font-size:.87rem}
li{margin:.5rem 0}@media(max-width:680px){header,nav,main{width:calc(100% - 1.4rem)}th,td{padding:.42rem}.table{max-width:100%}}
</style></head><body>
<header><p>Development cross-validation</p><h1>From CDM to SIDM</h1>
<p>834 snapshot halos · 2,502 projections · five outer folds · three SIDM cross-sections</p></header>
'''
