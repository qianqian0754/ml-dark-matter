"""Compact native-resolution Stage 4 report figures."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .geometry import Geometry
from .structure_metrics import categories, detect_peaks, high_pass, match_peaks, rates, valid_region

INK, ACCENT, GRID = '#182a37', '#0e746a', '#dce7eb'
COLORS = ('#23445b','#0e746a','#a05623','#466eac','#8b4877','#557861','#656a71','#a88e49','#717eaa')
SIGMAS = (.1, .3, 1.)
PLOT_METRICS = ('peak_precision','peak_recall','peak_f1','hf_mae','hf_corr','structure_skill')
PLOT_LABELS = ('Peak precision','Peak recall','Peak F1','HF density MAE (dex)','HF density correlation',
               'Structure-specific skill')


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True,exist_ok=True)
    for extension in ('png','pdf'):
        fig.savefig(stem.parent/f'{stem.name}.{extension}',dpi=240,facecolor='white')
    plt.close(fig)


def _symmetric(images):
    return max(float(np.quantile(np.abs(images),.995)),1e-9)


def _image(ax, image, extent, cmap):
    view = ax.imshow(image,vmin=extent[0],vmax=extent[1],cmap=cmap,interpolation='nearest')
    ax.set(xticks=[],yticks=[])
    return view


def _fields(fig, axes, titles, groups, labels, symmetric):
    for col, title in enumerate(titles):
        axes[0,col].set_title(title,fontsize=8)
    for i,(images,label,sym) in enumerate(zip(groups,labels,symmetric)):
        if sym:
            limit = _symmetric(images)
            extent = (-limit,limit)
        else:
            extent = np.quantile(images,[.005,.995])
        for ax,image in zip(axes[i],images):
            im = _image(ax,image,extent,'RdBu_r' if sym else 'magma')
        bar = fig.colorbar(im,ax=axes[i].tolist(),location='right',fraction=.025,pad=.02,shrink=.85)
        bar.ax.tick_params(labelsize=7)
        bar.set_label(label,fontsize=8)


def case_caption(case):
    return (f"Source row {case['row']} | fold {case['fold']} | "
            f"{case['sigma']:g} cm²/g | reference {case['quantile']} error")


def map_atlas(path,x,y,predictions,case):
    labels = ['CDM','True SIDM',*predictions]
    images = np.log10(np.stack([x,y,*predictions.values()]))
    fig,ax = plt.subplots(3,len(labels),figsize=(max(9,1.45*len(labels)),5.0),
                          squeeze=False,layout='constrained')
    _fields(fig,ax,labels,(images,images-images[:1],images-images[1:2]),
            ('Log mass (dex, native)','Correction (dex)','Signed error (dex)'),(False,True,True))
    fig.suptitle(case_caption(case),fontsize=11)
    save(fig,path)


def density_detail(path,x,y,predictions,case):
    labels = ['True SIDM','CDM',*predictions]
    fields = high_pass(np.log10(np.stack([y,x,*predictions.values()])),2)
    fig,ax = plt.subplots(1,len(labels),figsize=(max(8,1.55*len(labels)),2.15),
                          squeeze=False,layout='constrained')
    _fields(fig,ax,labels,(fields,),('H₂(log mass) (dex)',),(True,))
    fig.suptitle(case_caption(case),fontsize=10)
    save(fig,path)


def _patch(row,col,shape):
    i,j = np.clip((row-12,col-12),(0,0),np.asarray(shape)-24)
    return np.s_[i:i+24,j:j+24]


def find_crops(cases):
    """Select the highest-contrast target peak in each available category, in case order."""
    found = {}
    for case,x,y,p in cases:
        geometry = Geometry(x.shape)
        region = valid_region(geometry)
        cdm = detect_peaks(high_pass(np.log10(x)),region)
        truth = detect_peaks(high_pass(np.log10(y)),region)
        matched, _, unmatched = categories(cdm,truth)
        for kind,indices in [('Corresponding',matched.right),('Unmatched SIDM',unmatched)]:
            if len(indices) and kind not in found:
                k = int(indices.min())  # detector already orders by contrast and pixel coordinate
                found[kind] = (case,x,y,p,_patch(*truth[k],x.shape))
        if len(found)==2:
            break
    return found


def magnified(path, entries, model):
    if not entries:
        return
    fig, axes = plt.subplots(len(entries),5,figsize=(9,2.35*len(entries)+.2),
                             squeeze=False,layout='constrained')
    for ax,(kind,(case,x,y,p,region)) in zip(axes,entries.items()):
        fields = np.log10(np.stack([x[region],y[region],p['Reference U-Net'][region],p[model][region]]))
        low,high = np.quantile(fields,[.005,.995])
        for a,field,label in zip(ax[:4],fields,('CDM','True SIDM','Reference U-Net',model)):
            view = _image(a,field,(low,high),'magma')
            a.set_title(label,fontsize=8)
        err = fields[-1]-fields[1]
        lim = _symmetric(err)
        e = _image(ax[4],err,(-lim,lim),'RdBu_r')
        ax[4].set_title('Signed error',fontsize=8)
        for img, targets, unit in [(view,ax[:4],'Log mass (dex)'),(e,[ax[4]],'Error (dex)')]:
            bar = fig.colorbar(img,ax=list(targets),shrink=.65,fraction=.035)
            bar.ax.tick_params(labelsize=6)
            bar.set_label(unit,fontsize=7)
        ax[0].set_ylabel(f"{kind}\nRow {case['row']}",fontsize=8)
    save(fig,path)


def peak_overlay(path,x,y,pred,model,case):
    geometry = Geometry(x.shape)
    region = valid_region(geometry)
    c = high_pass(np.log10(y))
    truth = detect_peaks(c,region)
    forecast = detect_peaks(high_pass(np.log10(pred)),region)
    matches = match_peaks(forecast,truth)
    result = rates(len(forecast),len(truth),len(matches.left))
    fig,ax = plt.subplots(figsize=(7.5,3.7),layout='constrained')
    lim = _symmetric(c)
    _image(ax,c,(-lim,lim),'RdBu_r')
    def marks(points,**style):
        if len(points):
            ax.scatter(points[:,1],points[:,0],**style)
        else:
            ax.scatter([],[],**style)
    marks(truth,s=15,facecolors='none',edgecolors='#202020',linewidths=.6,marker='o',label='True SIDM')
    marks(forecast,s=10,color='#244ab0',linewidths=.75,marker='+',label=model)
    marks(truth[matches.right],s=18,facecolors='none',edgecolors='#108567',linewidths=1.2,
          marker='s',label='Matched SIDM peak')
    marks(np.delete(forecast,matches.left,axis=0),s=12,color='#8a3794',linewidths=.65,
          marker='x',label='Unmatched prediction')
    marks(np.delete(truth,matches.right,axis=0),s=16,facecolors='none',edgecolors='#b93b36',
          linewidths=.8,marker='v',label='Unmatched SIDM')
    ax.legend(loc='center left',bbox_to_anchor=(1.02,.5),fontsize=8,frameon=False)
    ax.set_title(case_caption(case),fontsize=9)
    save(fig,path)
    return dict(n_true=len(truth),n_pred=len(forecast),n_matched=len(matches.left),**result)


def _clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',color=GRID,lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.5,color=INK)


def quantitative(path,rows,intervals):
    fig,axes = plt.subplots(2,3,figsize=(11,5.0),layout='constrained')
    baseline = next((r for r in rows if r['model']=='B0' and r['policy']=='log'),
                    next((r for r in rows if r['model']=='Reference U-Net'),{}))
    by_key = {(r['model'],r['policy'],r['metric']):r for r in intervals
              if r['reference']==baseline.get('model') and r['reference_policy']==baseline.get('policy')
              and r['scope']=='all'}
    labels = [r['model']+(' (log)' if r['model']=='B0' else '') for r in rows]
    for index,(ax,k,title) in enumerate(zip(axes.flat,PLOT_METRICS,PLOT_LABELS)):
        for i,r in enumerate(rows):
            v = r.get(k)
            if v is None:
                continue
            color = COLORS[i%len(COLORS)]
            ax.scatter(v,i,s=20,color=color,zorder=2)
            ci = by_key.get((r['model'],r['policy'],k))
            if ci and baseline.get(k) is not None:
                lo,hi = (baseline[k]+ci[name] for name in ('lower_95','upper_95'))
                ax.hlines(i,lo,hi,color=color,lw=1)
                ax.vlines([lo,hi],i-.16,i+.16,color=color,lw=.8)
        ax.set(yticks=range(len(labels)),yticklabels=labels if index%3==0 else [],ylim=(len(labels)-.5,-.5))
        ax.set_title(title,loc='left',fontsize=9,fontweight='normal')
        _clean(ax)
    save(fig,path)


def scale_recovery(path,rows,spectra):
    fig, ax = plt.subplots(2,2,figsize=(10,5),layout='constrained')
    for i,r in enumerate(rows):
        model,policy = r['model'],r['policy']
        color = COLORS[i%len(COLORS)]
        for col, field in enumerate(('density','correction')):
            spectrum = spectra.get((model,policy,field))
            if spectrum:
                bins, ratio = zip(*spectrum)
                ax[0,col].plot(bins, ratio,label=model,color=color,lw=1.25)
            values = [r.get(f'hf_{field}_full_s{s}_corr') for s in (1,2,4)]
            ax[1,col].plot((1,2,4),values,marker='o',markersize=3,label=model,color=color,lw=1.25)
    for col,field in enumerate(('Density','Correction')):
        ax[0,col].set(title=field+' power ratio',xlabel='Spatial frequency (cycles / pixel)',
                      ylabel='Predicted / true power',yscale='symlog',ylim=(0,None))
        ax[0,col].axhline(1,color='#6d7780',ls=':',lw=.8)
        ax[1,col].set(title=field+' high-pass correlation',xlabel='Gaussian width (px)',
                      ylabel='Pearson correlation',xticks=[1,2,4])
        for a in ax[:,col]:
            _clean(a)
    if ax[1,0].lines:
        ax[1,0].legend(loc='best',ncol=2,fontsize=7,frameon=False)
    save(fig,path)


def components_figure(path, rows):
    """Each row uses one fixed case and either F3 or F5 physical-unit components."""
    if not rows:
        return
    fig = plt.figure(figsize=(11,2.2*len(rows)),layout='constrained')
    grids = fig.add_gridspec(len(rows),1)
    for index,row in enumerate(rows):
        parts = row['fields']
        grid = grids[index].subgridspec(1,len(parts))
        traditional = [a for label,a in parts if label!='Gate']
        limit = _symmetric(traditional)
        for i,(label, field) in enumerate(parts):
            ax = fig.add_subplot(grid[i])
            span = (0,2) if label=='Gate' else (-limit,limit)
            image = _image(ax,field,span,'viridis' if label=='Gate' else 'RdBu_r')
            ax.set_title(label,fontsize=7.5)
            if i==0:
                ax.set_ylabel(row['label'],fontsize=7.5)
            if label=='Gate' or i==len(parts)-1:
                bar = fig.colorbar(image,ax=ax,shrink=.6,fraction=.05)
                bar.ax.tick_params(labelsize=6)
                bar.set_label('Unitless' if label=='Gate' else 'dex',fontsize=6.5)
    save(fig,path)


class Report:
    """Simple page layout with figures embedded into a single PDF."""
    def __init__(self, path, status):
        self.writer = PdfPages(path,metadata={'Title':'Stage 4 | Small-scale structure recovery'})
        self.status = status
        self.index = 0

    def page(self,title):
        self.index += 1
        self.fig = plt.figure(figsize=(8.27,11.69),facecolor='white')
        self.fig.text(.072,.967,'CDM TO SIDM  /  STAGE 4',fontsize=9,weight='bold',color=ACCENT)
        self.fig.text(.928,.967,self.status,ha='right',fontsize=8,color='#465963')
        self.fig.add_artist(plt.Line2D([.072,.928],[.954,.954],linewidth=.7,color=GRID))
        self.fig.text(.072,.926,title,fontsize=17,weight='bold',color=INK,va='top')
        self.fig.text(.072,.034,'EPFL  /  CS-433',fontsize=8,color='#465963')
        self.fig.text(.928,.034,str(self.index),fontsize=8,color='#465963',ha='right')

    def text(self,y,value,size=10,bold=False):
        width = int(100*10/size)
        lines = '\n'.join(textwrap.fill(paragraph,width) for paragraph in value.split('\n'))
        self.fig.text(.072,y,lines,fontsize=size,color=INK,weight='bold' if bold else 'normal',
                      va='top',linespacing=1.45)
        return y-(lines.count('\n')+1)*size/72/11.69*1.45-.019

    def figure(self, stem, bottom, height):
        image = Path(stem).with_suffix('.png')
        if image.is_file():
            ax = self.fig.add_axes([.065,bottom,.87,height])
            ax.imshow(plt.imread(image),interpolation='nearest')
            ax.axis('off')

    def table(self, bottom, height, columns, rows):
        ax = self.fig.add_axes([.072,bottom,.856,height])
        ax.axis('off')
        if not rows:
            return
        table = ax.table(cellText=rows,colLabels=columns,cellLoc='left',bbox=[0,0,1,1])
        table.auto_set_font_size(False)
        table.set_fontsize(7.4)
        for (row,col),cell in table.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.set_linewidth(.35)
            cell.set_facecolor('#e6f0f1' if row==0 else ('#f5f8fa' if row%2 else 'white'))
            cell.get_text().set_color(INK)
            if row==0:
                cell.set_text_props(weight='bold')

    def finish(self):
        self.writer.savefig(self.fig)
        plt.close(self.fig)

    def close(self):
        self.writer.close()
