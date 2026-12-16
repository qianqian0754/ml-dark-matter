"""Export the lightweight, verified tables and selected figure pairs."""
import shutil

from ..artifacts.provenance import csv_records, implementation, publication, verify_output
from ..evaluation.metrics import METRICS
from ..io import digest, read_json, write_csv, write_json

FIGURES=('main/spatial_reconstruction','main/radial_profiles','main/central_responses',
         'supplementary/ablation/radial_expert','supplementary/ablation/detail',
         'supplementary/ablation/radial_supervision','supplementary/ablation/tradeoff',
         'supplementary/ablation/tv','supplementary/ablation/balance',
         'supplementary/ablation/additional_losses','supplementary/ablation/multi_objective')


def _architecture_tex(rows):
    text=r'''\begin{table*}[t]
\centering
\small
\caption{PADT architecture and component comparisons on the same 834 development snapshot halos.
Log, LF and HF errors are in dex. Radial and CC errors are in percentage points.}
\label{tab:padt-architecture}
\begin{tabular}{lrrrrr}
\toprule
Model & Log MAE & LF-MAE & HF-MAE & Radial MAE & CC-MAE \\
\midrule
'''
    for row in rows:
        cells=[row['model'],*(f'{float(row[key]):.{4 if key.endswith("_dex") else 3}f}' for key in METRICS)]
        text+=' & '.join(cells)+r' \\'+'\n'
    return text+r'''\bottomrule
\end{tabular}
\end{table*}
'''


def export(results,out):
    scopes=('benchmark','padt_ablation','figures','report')
    done={name:verify_output(results/name) for name in scopes}
    benchmark=done['benchmark']['identity']
    if (benchmark['operation']!='archived-benchmark' or benchmark['smoke']
            or not benchmark['complete_benchmark']):
        raise ValueError('The paper package uses the verified complete development archive')
    identity=dict(operation='paper-export',implementation=implementation(__file__),
                  source_revision=benchmark['source_revision'],
                  source_receipts={name:digest(results/name/'completion.json') for name in scopes})
    with publication(out,identity) as stage:
        if stage is None:
            return
        report=results/'report'
        shutil.copyfile(report/'benchmark_table.csv',stage/'benchmark.csv')
        shutil.copyfile(report/'benchmark_table.tex',stage/'benchmark.tex')
        analysis=(report/'RESULTS_ANALYSIS.md').read_text()
        analysis=analysis.replace('[Benchmark and source tables](index.html#benchmark) · [PADT investigation](index.html#investigation)',
                                  '[Benchmark values](benchmark.csv) · [Architecture results](architecture_ablation.csv) · [Loss results](loss_ablation.csv)')
        (stage/'RESULTS_ANALYSIS.md').write_text(analysis)
        comparisons=csv_records(results/'padt_ablation/comparison_tables.csv')
        architecture=[row for row in comparisons if row['group']=='architecture']
        write_csv(stage/'architecture_ablation.csv',architecture)
        (stage/'architecture_ablation.tex').write_text(_architecture_tex(architecture))
        write_csv(stage/'loss_ablation.csv',[row for row in comparisons if row['group']!='architecture'])
        shutil.copyfile(results/'padt_ablation/paired_comparisons.csv',stage/'ablation_paired.csv')
        shutil.copyfile(results/'benchmark/paired_comparisons.csv',stage/'benchmark_paired.csv')
        shutil.copyfile(results/'padt_ablation/loss_coefficients.csv',stage/'loss_coefficients.csv')
        by={item['id']:item for item in read_json(results/'figures/figures.json')}
        (stage/'figures').mkdir()
        lines=['# Paper figure inventory','','| Figure | PDF | PNG | Verified publication source |',
               '|---|---|---|---|']
        for name in FIGURES:
            item=by[name]
            targets={}
            for ext in ('pdf','png'):
                original=results/'figures'/item[ext]
                relative=f'figures/{name.replace("/","_")}.{ext}'
                shutil.copyfile(original,stage/relative)
                targets[ext]=relative
            lines.append(f'| {item["caption"]} | [PDF]({targets["pdf"]}) | [PNG]({targets["png"]}) | {item["source"]} |')
        (stage/'FIGURE_INVENTORY.md').write_text('\n'.join(lines)+'\n')
        write_json(stage/'provenance.json',dict(**identity,scope='development_oof',heldout_scored=False,
                   n_halos=834,n_projections=2502,
                   files={str(p.relative_to(stage)):digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}))
