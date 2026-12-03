"""Synthetic full protocol rehearsal. Never produces scientific benchmark claims."""
import argparse
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dmbench.data import prepare
from dmbench.io import CHANNELS,read_json,write_json
from dmbench import pipeline
from dmbench.plots import plot_run
from dmbench.report import build_report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--work',type=Path,required=True)
    p.add_argument('--all-redshifts',action='store_true'); args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    source=args.work/'synthetic.pkl'; rng=np.random.default_rng(55)
    q=np.arange(100)-49.5; rr=np.hypot(q[:,None],q[None,:]); theta=np.arctan2(q[:,None],q[None,:])
    maps=[]; halos=[]; projections=[]; masses=[]
    for h in range(15):
        for projection in range(3):
            x=(1e13+(h+3)*1e13*np.exp(-rr/(8+h/4)))*(1+.04*np.cos(theta*(projection+1)))
            x*=np.exp(rng.normal(0,.008,x.shape))
            y=np.stack([x*(1-a*np.exp(-rr/7)+.03*a*np.sin(theta*2)) for a in (.1,.2,.4)])
            maps.append(np.concatenate((x[None],y))); halos.append(f'synthetic_{h:03d}'); projections.append(projection); masses.append(13+h/20)
    maps=np.stack(maps); n=len(maps)
    meta=dict(channels=CHANNELS,mask=np.ones((n,4),dtype=bool),match_id=np.array(halos),projection=np.array(projections),
              redshift=np.zeros(n),log10_M200_cdm=np.array(masses),image_quantity='SYNTHETIC TEST ONLY')
    if args.all_redshifts:
        maps=np.concatenate((maps,maps*1.05))
        for key in ('mask','match_id','projection','log10_M200_cdm'):
            meta[key]=np.concatenate((meta[key],meta[key]))
        meta['log10_M200_cdm'][n:]+=.1
        meta['redshift']=np.repeat([0.,.125],n)
    with source.open('wb') as f: pickle.dump((meta,maps),f)
    cache=args.work/'cache'; out=args.work/'run'; prepare(source,cache,'all' if args.all_redshifts else 0.)
    config=read_json(ROOT/'configs'/'formal.json')
    config.update(name='synthetic_full_stage_check',purpose='synthetic_smoke',seeds=[433],max_epochs=1,patience=1,
                  rf_trees=4,rf_max_depth=4,rf_min_samples_leaf=2,rf_pixels_per_map=16,rf_jobs=2,threads=2,device='cpu')
    if args.all_redshifts:
        config.update(redshift='all',augmentation='rot4',augment_d4=False,
                      target_representations=['log_ratio'],radial_weights=[0.],unet_widths=[4,8,16],cnn_width=4)
    protocol=pipeline.plan(cache,config,out)
    for job in protocol['jobs']: pipeline.run_cv_job(cache,out,job['job_id'])
    pipeline.select(out); pipeline.refit(cache,out); pipeline.test(cache,out); plot_run(out); build_report(out)
    write_json(args.work/'verification.json',dict(status='passed',scope='synthetic full-stage pipeline',
        cv_jobs=len(protocol['jobs']),neural_jobs=sum(j['family'] in ('unet','cnn') for j in protocol['jobs']),
        scientific_result=False,test_data='synthetic only',stages=['prepare','five_fold_cv','select','refit','evaluate','plot','report']))
    print('SYNTHETIC PIPELINE CHECK PASSED',flush=True)

if __name__=='__main__': main()
