"""Use existing metrics, receipts and figures to report each Stage 5 scope."""
import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread
import numpy as np

from ..io import SIGMAS, read_json
from ..stage5.model import VARIANTS
from ..stage5.protocol import context, geometry
from ..stage5.report import METRICS, by_scope
from ..structure_metrics import StructureEvaluator, means

SCOPES = ('all', *SIGMAS)
ESTIMATES = (('identity', 'frozen'), ('e1', 'frozen'), ('h1', 'frozen'),
             *product(VARIANTS, ('best', 'final')))
NAMES = dict(zip(('identity', 'e1', 'h1', *VARIANTS),
                 ('CDM identity', 'E1', 'H1', 'H2-control', 'H2-transport', 'H2-full')))
ERRORS = ('log10_mae', 'pixel_mape_pct', 'radial_change_mae_pp', 'core_relative_mae_pp',
          'absolute_central_bias_pp', 'hf_mae')
IMAGE_ORDER = ('low', 'median', 'high')
INK = '#14293a'
TEAL = '#076867'
MUTED = '#465967'
RULE = '#c3d3d8'


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_inputs(cache, run, results):
    state, maps, meta, groups = context(cache, run)
    outer = groups['outer']
    fold = state['spec']['outer_fold']
    provenance = read_json(results / 'provenance.json')
    review = read_json(results / 'review.json')
    if (provenance['protocol_id'] != state['protocol_id'] or provenance['fold'] != fold
            or provenance['smoke'] != state['smoke'] or provenance['heldout_scored'] is not False
            or (review['status'] == 'smoke_only') != state['smoke']):
        raise ValueError('Stage 5 evaluation results do not match the frozen run and scope')

    rows = set(state['roles']['outer'])
    expected = set(product(rows, SIGMAS))
    audited = [(int(r['row']), float(r['sigma'])) for r in csv_rows(results / 'per_map.csv')
               if r['model'] == 'e1' and r['policy'] == 'frozen' and int(r['fold']) == fold]
    if len(audited) != len(expected) or set(audited) != expected:
        raise ValueError('Saved metrics do not cover the exact outer row and cross-section pairs')

    summary = {}
    count = len(np.unique(meta['halo'][outer]))
    for row in csv_rows(results / 'summary.csv'):
        scope = 'all' if row['sigma'] == 'all' else float(row['sigma'])
        key = (row['model'], row['policy'], scope)
        if key in summary or int(row['fold']) != fold or int(row['halos']) != count:
            raise ValueError('Duplicate or inconsistent Stage 5 summary rows')
        summary[key] = {k: float(row[k]) if row.get(k) else None for k in METRICS}
    expected_summary = {(name, policy, scope) for name, policy in ESTIMATES[1:] for scope in SCOPES}
    if summary.keys() != expected_summary:
        raise ValueError('The saved summary does not cover every frozen and H2 checkpoint policy')

    # Identity is the only extra scoring pass. It loads no checkpoint and indexes only the audited outer rows.
    x, y = maps[outer, 0], maps[outer, 1:]
    md = {k: v[outer] for k, v in meta.items()}
    records = list(StructureEvaluator(x, y, geometry(state)).score(np.broadcast_to(x[:, None], y.shape), md))
    for scope, halos in by_scope(records):
        summary['identity', 'frozen', scope] = means(halos)

    figures = {}
    for case in csv_rows(results / 'examples.csv'):
        row, sigma, quantile = int(case['row']), float(case['sigma']), case['quantile']
        key = (sigma, quantile)
        if (row not in rows or int(case['fold']) != fold or sigma not in SIGMAS
                or quantile not in IMAGE_ORDER or key in figures):
            raise ValueError('Unexpected matched case in the saved Stage 5 evaluation')
        stem = results / 'examples' / f'{row}_{sigma:g}_{quantile}'
        # A cross section can put a dot in the stem. Append the full filename suffix.
        atlas, operators = Path(f'{stem}.png'), Path(f'{stem}_operators.png')
        if not atlas.is_file() or not operators.is_file():
            raise FileNotFoundError(f'Missing saved Stage 5 images for row {row}, cross section {sigma:g}')
        figures[key] = (row, float(case['log10_mae']), atlas, operators)
    if figures.keys() != set(product(SIGMAS, IMAGE_ORDER)):
        raise ValueError('Expected all nine baseline-matched examples')
    return state, provenance, review, summary, figures, count


def format_value(value, digits=3, signed=False):
    if value is None or not np.isfinite(value):
        return 'n/a'
    return f'{value:+.{digits}f}' if signed else f'{value:.{digits}f}'


def reduction(value, reference):
    return 100 * (1 - value / reference) if value is not None and reference and reference > 0 else None


def difference(value, reference, scale=1):
    return (value - reference) * scale if value is not None and reference is not None else None


class Pages:
    def __init__(self, pdf, smoke):
        self.pdf, self.smoke, self.index = pdf, smoke, 0

    def start(self, title, detail, figure=False):
        self.index += 1
        self.fig = plt.figure(figsize=(14, 11.7) if figure else (11.7, 8.3), facecolor='white')
        self.fig.text(.052, .966, 'CDM TO SIDM   /   STAGE 5', fontsize=10, weight='bold', color=TEAL)
        status = 'LOCAL SMOKE TEST' if self.smoke else 'FORMAL DEVELOPMENT SCREEN'
        self.fig.text(.948, .966, status, fontsize=9, weight='bold', color=TEAL, ha='right')
        self.fig.add_artist(plt.Line2D([.052, .948], [.95, .95], linewidth=.7, color=RULE))
        self.fig.text(.052, .926, title, fontsize=21, color=INK, weight='bold', va='top')
        self.fig.text(.052, .864 if not figure else .881, detail, fontsize=10, color=MUTED, va='top')
        footer = 'Smoke-test results only. No formal performance claim.' if self.smoke else 'Single outer development fold. Held-out targets excluded.'
        self.fig.text(.052, .025, footer, fontsize=8, color=MUTED)
        self.fig.text(.948, .025, f'{self.index:02d}', fontsize=8, color=MUTED, ha='right')

    def label(self, y, text):
        self.fig.text(.052, y, text, fontsize=11, weight='bold', va='bottom', color=TEAL)

    def note(self, y, text, width=130, size=9):
        lines = fill(text, width=width)
        self.fig.text(.052, y, lines, fontsize=size, color=MUTED, va='top', linespacing=1.45)
        height = (lines.count('\n') + 1) * size * 1.45 / (self.fig.get_figheight() * 72)
        return y - height - .015

    def table(self, top, headers, rows, height=.205):
        axes = self.fig.add_axes([.052, top-height, .896, height])
        axes.set_axis_off()
        first = .196
        widths = [first] + [(1-first)/(len(headers)-1)]*(len(headers)-1)
        table = axes.table(cellText=rows, colLabels=headers, colWidths=widths, bbox=[0, 0, 1, 1],
                           cellLoc='right', colLoc='right')
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor(RULE)
            cell.set_linewidth(.45 if r == 0 else .22)
            if r == 0:
                cell.set_height(1.65 * cell.get_height())
            cell.set_facecolor('#dceceb' if r == 0 else ('#f2f6f7' if r % 2 else 'white'))
            cell.get_text().set_color(INK)
            cell.get_text().set_weight('bold' if r in (0, 2) else 'normal')
            if c == 0:
                cell.get_text().set_ha('left')

    def picture(self, path, area):
        axis = self.fig.add_axes(area)
        axis.imshow(imread(path), interpolation='none')
        axis.set_axis_off()

    def finish(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def model_label(name, policy):
    return NAMES[name] if policy == 'frozen' else f'{NAMES[name]} / {policy}'


def overview(page, state, provenance, review, summary, count):
    rows = len(state['roles']['outer'])
    role_counts = [len(state['roles'][name]) for name in ('base', 'fit', 'calibration', 'monitor')]
    detail = (f"Outer fold {provenance['fold']}   |   {count} snapshot halos   |   {rows} CDM projections"
              f"   |   {3*rows} SIDM comparisons")
    page.start('Hierarchical hybrid evaluation', detail)
    base, h1 = [summary[name, 'frozen', 'all'] for name in ('e1', 'h1')]
    table = []
    for name, policy in ESTIMATES:
        values = summary[name, policy, 'all']
        table.append([model_label(name, policy),
                      format_value(values.get('log10_mae'), 6),
                      format_value(reduction(values.get('log10_mae'), base['log10_mae']), 2, True),
                      format_value(values.get('radial_change_mae_pp')),
                      format_value(reduction(values.get('radial_change_mae_pp'), base['radial_change_mae_pp']), 2, True),
                      format_value(values.get('hf_mae'), 6),
                      format_value(reduction(values.get('hf_mae'), base['hf_mae']), 2, True),
                      format_value(values.get('peak_f1'), 4)])
    page.label(.818, 'Overall scores and relative error reductions')
    page.table(.805, ('Model / checkpoint', 'Log MAE\n(dex)', 'vs E1\n(%)', 'Radial MAE\n(pp)', 'vs E1\n(%)',
                      'HF MAE\n(dex)', 'vs E1\n(%)', 'Peak F1'), table, height=.295)
    page.label(.481, 'Interpretation')
    champion = min(VARIANTS, key=lambda n: summary[n, 'best', 'all']['log10_mae'])
    best = summary[champion, 'best', 'all']
    control = summary['h2-control', 'best', 'all']
    transport = summary['h2-transport', 'best', 'all']
    y = page.note(.463,
                  f"H1 radial MAE is {h1['radial_change_mae_pp']:.3f} pp versus {base['radial_change_mae_pp']:.3f} pp for E1. "
                  f"The fitted RF annular weights for 0.1, 0.3 and 1 are {', '.join(f'{a:g}' for a in provenance['alpha'])}.")
    transport_change = transport['log10_mae'] - h1['log10_mae']
    transport_note = ('differs from H1 by less than 0.000001 dex' if abs(transport_change) < 1e-6
                      else f'changes Log MAE versus H1 by {transport_change:+.6f} dex')
    y = page.note(y,
                  f"{NAMES[champion]} has the lowest Log MAE among the three inner-selected H2 checkpoints "
                  f"at {best['log10_mae']:.6f} dex, a {reduction(best['log10_mae'], base['log10_mae']):+.2f}% relative reduction "
                  f"versus E1. H2-control scores {control['log10_mae']:.6f} dex. H2-transport {transport_note}.")
    hf_reduction = reduction(best['hf_mae'], base['hf_mae'])
    hf_note = (f"shows a {hf_reduction:+.2f}% relative reduction in HF MAE" if hf_reduction is not None
               else f"has HF MAE of {format_value(best['hf_mae'], 6)} dex")
    y = page.note(y,
                  f"{NAMES[champion]} {hf_note}. Its peak F1 is {format_value(best.get('peak_f1'), 4)} versus "
                  f"{format_value(base.get('peak_f1'), 4)} for E1. "
                  "The map panels show where contrast changes and errors disagree.")
    page.label(y-.013, 'Scope and limitations')
    if page.smoke:
        scope = (f"The smoke uses {state['spec']['base_epochs']} E1 epochs, {state['spec']['epochs']} refinement epochs, "
                 f"a {state['config']['rf_trees']}-tree RF, and only {count} outer halos. Apparent gains are functional observations. "
                 "This sample cannot establish a ranking or isolate a reliable transport benefit.")
    else:
        candidate = review.get('candidate')
        selection = f' Review candidate is {NAMES[candidate]}.' if candidate else ' The selection record has no review candidate.'
        scope = ("These results describe one original outer development fold. Candidate comparison on this fold is exploratory. "
                 "Fold-to-fold variability and independent confirmation need further evaluation." + selection)
    y = page.note(y-.028, scope)
    y = page.note(y, f"The four fitting roles use {role_counts[0]} projections for expert fit, {role_counts[1]} for refinement fit, "
                  f"{role_counts[2]} for calibration and {role_counts[3]} for the inner monitor. Best means selected on the inner monitor. "
                  "Identity was scored on the same saved outer rows using the existing evaluator.")
    page.note(y, f"Source protocol  {state['protocol_id']}", size=8)
    page.finish()


def metrics_page(page, summary, scope, count):
    title = 'Overall metrics' if scope == 'all' else f'Cross section {scope:g}'
    page.start(title, f'{count} outer snapshot halos   |   Equal-halo aggregation   |   Higher relative error reduction is better')
    base = summary['e1', 'frozen', scope]
    density, structure, relative = [], [], []
    for name, policy in ESTIMATES:
        row = summary[name, policy, scope]
        label = model_label(name, policy)
        density.append([label, *[format_value(row.get(k), digits, signed) for k, digits, signed in (
            ('log10_mae', 6, False), ('pixel_mape_pct', 3, False), ('radial_change_mae_pp', 3, False),
            ('core_relative_mae_pp', 3, False), ('central_bias_pp', 3, True), ('absolute_central_bias_pp', 3, False))]])
        fields = ('delta_correlation', 'delta_l1_skill', 'hf_mae', 'hf_corr', 'peak_precision',
                  'peak_recall', 'peak_f1', 'structure_skill')
        structure.append([label, *[format_value(row.get(k), 6 if k == 'hf_mae' else 4) for k in fields]])
        relative.append([label, *[format_value(reduction(row.get(k), base[k]), 2, True) for k in ERRORS],
                         format_value(difference(row.get('peak_f1'), base.get('peak_f1'), 100), 2, True),
                         format_value(difference(row.get('structure_skill'), base.get('structure_skill')), 4, True)])
    page.label(.825, 'Density and radial accuracy')
    page.table(.815, ('Model / checkpoint', 'Log MAE\n(dex)', 'Pixel MAPE\n(%)', 'Radial MAE\n(pp)',
                      'Core MAE\n(pp)', 'Central bias\n(pp)', '|Bias|\n(pp)'), density)
    page.label(.58, 'Paired structure')
    page.table(.57, ('Model / checkpoint', 'Delta\ncorr.', 'Delta L1\nskill', 'HF MAE\n(dex)', 'HF\ncorr.',
                     'Peak\nprecision', 'Peak\nrecall', 'Peak\nF1', 'Structure\nskill'), structure)
    page.label(.334, 'Change relative to E1')
    page.table(.324, ('Model / checkpoint', 'Log MAE\n(%)', 'MAPE\n(%)', 'Radial\n(%)', 'Core\n(%)',
                     '|Bias|\n(%)', 'HF MAE\n(%)', 'F1 diff.\n(pp)', 'Skill\ndiff.'), relative)
    page.note(.098, 'Error reduction = 100 × (1 − model error / E1 error). F1 and structure skill use signed differences. '
              'n/a denotes an undefined metric or improvement. Peak matching uses a 0.10 dex threshold and a 2-pixel radius.', size=8)
    page.finish()


def atlas_page(page, sigma, quantile, case):
    row, error, atlas, operators = case
    page.start(f'Cross section {sigma:g}  /  {quantile.capitalize()} E1 error',
               f'Row {row}   |   E1 Log MAE {error:.6f} dex   |   H2 panels show inner-selected checkpoints', figure=True)
    page.picture(atlas, [.051, .284, .898, .572])
    page.picture(operators, [.051, .060, .555, .202])
    page.fig.text(.635, .222, 'Adaptive components', color=TEAL, fontsize=11, weight='bold')
    text = ("The four operator weights share a 0–1 scale with the fusion gate. A dark gate indicates low mixture contribution. "
            "Signed errors are prediction minus truth in log density. Black profile lines show the target.")
    page.fig.text(.635, .204, fill(text, width=49), color=MUTED, fontsize=9, va='top', linespacing=1.5)
    page.finish()


def build_pdf(cache, run, results, output):
    output = Path(output)
    if output.suffix.lower() != '.pdf':
        raise ValueError('The Stage 5 PDF output must use a .pdf file extension')
    state, provenance, review, summary, figures, count = read_inputs(cache, run, results)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.stage5-pdf-') as work:
        temporary = Path(work) / output.name
        subject = 'Local development smoke test' if state['smoke'] else 'Formal single-fold development screening'
        with PdfPages(temporary, metadata={'Title': 'Stage 5 | Hierarchical hybrid evaluation', 'Subject': subject}) as pdf:
            page = Pages(pdf, state['smoke'])
            overview(page, state, provenance, review, summary, count)
            for scope in SCOPES:
                metrics_page(page, summary, scope, count)
            for sigma, quantile in product(SIGMAS, IMAGE_ORDER):
                atlas_page(page, sigma, quantile, figures[sigma, quantile])
        temporary.replace(output)
