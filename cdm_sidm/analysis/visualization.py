"""Shared figure settings and development objective trade-off plotting."""
from collections import defaultdict

import matplotlib.pyplot as plt

from ..artifacts.provenance import csv_records
from ..config import DESIGN
from ..evaluation.metrics import LABELS, METRICS
from ..models import MODELS

DISPLAY = dict(cdm='CDM', truth='True SIDM', p4='Empirical prior (P4)', **MODELS)
DISPLAY['radial-expert'] = 'Radial expert'
COLORS = dict(zip(('truth', *MODELS), ('#172532','#717984','#8658a1','#b76323','#215e9d','#008172')))
PALETTE = ('#216292','#088377','#a95628','#8b509b','#bf4159','#69812d')
STYLE = {'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10, 'axes.labelsize':9,
         'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#718098',
         'grid.color':'#e3e9ef', 'grid.linewidth':.65, 'pdf.fonttype':42, 'savefig.facecolor':'white',
         'axes.titleweight':'normal', 'figure.titlesize':13}
class FigureSet:
    def __init__(self, root):
        self.root = root
        self.records = []

    def save(self, fig, key, caption, source):
        target = self.root/key
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.06)
        fig.savefig(target.with_suffix('.png'), dpi=300, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
        self.records.append(dict(id=key, caption=caption, source=source,
                                 pdf=f'{key}.pdf', png=f'{key}.png'))


def display(name):
    return DISPLAY.get(name, name)


def _axis(ax, xlabel=None, ylabel=None):
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _by_series(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['model'], float(r['sigma'])].append(r)
    return groups


def tradeoff(ablation):
    rows = csv_records(ablation/'comparison_tables.csv')
    fig, ax = plt.subplots(figsize=(6.4,4.3),layout='constrained')
    for group, marker,color in zip(('tv','balance','multi'),('o','s','^'),PALETTE):
        series = [r for r in rows if r['group'] == group]
        xs = [float(r[METRICS[0]]) for r in series]
        ys = [float(r[METRICS[3]]) for r in series]
        ax.plot(xs,ys,marker=marker,color=color,linewidth=1,label=DESIGN[group]['title'])
    for name in ('matched-unet','padt-radial'):
        r = next(r for r in rows if r['model']==name)
        ax.scatter(float(r[METRICS[0]]), float(r[METRICS[3]]),color=COLORS[name],s=36,label=display(name),zorder=5)
    _axis(ax,LABELS[0],LABELS[3])
    ax.legend(frameon=False,fontsize=8)
    ax.set_title('Reconstruction and radial fidelity across objective families')
    return fig


