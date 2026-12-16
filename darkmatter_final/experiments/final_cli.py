"""CLI contracts for final selection, RF recovery, and separated held-out execution."""
from pathlib import Path

from .. import PROJECT
from ..data.dataset import Dataset
from . import heldout, model_artifacts, rf_numerical
from .selection import ANALYTICAL, select

OPTIONS={
    'select-analytical':('cache benchmark investigation bundle workspace','model author','synthetic'),
    'verify-heldout-members':('cache bundle','',''),
    'inventory-heldout':('cache bundle investigation out','',''),
    'rf-recover':('cache bundle out','fold','authorization'),
    'rf-parity':('cache bundle fit_dir out','fold',''),
    'authorize-rf-numerical-parity':('cache bundle rf out','author justification confirmation',''),
    'prepare-heldout-manifest':('cache bundle rf workspace out','',''),
    'verify-heldout-manifest':('manifest split','','allow_pending'),
    'extract-heldout-cdm':('manifest split raw out','','authorization'),
    'infer-heldout':('manifest split cdm out','','device'),
    'freeze-heldout':('manifest split cdm predictions out','',''),
    'authorize-heldout-scoring':('frozen out','author confirmation',''),
    'score-heldout':('manifest split cdm predictions frozen authorization raw out','',''),
    'publish-heldout':('scores out','','synthetic'),
    'publish-development':('scores ablation eda investigation bundle out','',''),
}


def add_commands(commands):
    for name,(paths,required,optional) in OPTIONS.items():
        command=commands.add_parser(name,help=name.replace('-',' '))
        for key in paths.split():
            default=PROJECT/'data/frozen_split.npz' if key=='split' else None
            command.add_argument('--'+key.replace('_','-'),type=Path,required=default is None,default=default)
        for key in required.split():
            kwargs={'type':int,'choices':range(5)} if key=='fold' else {}
            if key=='model':
                kwargs['choices']=ANALYTICAL
            command.add_argument('--'+key,required=True,**kwargs)
        if name=='publish-development':
            command.add_argument('--verification',type=Path)
        if name in ('verify-heldout-members','rf-parity'):
            command.add_argument('--reference-root',type=Path,help='Historical benchmark_v1 RF forecast root')
        if name=='rf-parity':
            command.add_argument('--policy',choices=('exact','numerical-equivalence'),default='exact')
            command.add_argument('--numerical-authorization',type=Path)
        if name=='prepare-heldout-manifest':
            command.add_argument('--rf-numerical-authorization',type=Path)
        for key in optional.split():
            kwargs={}
            if key in ('synthetic','allow_pending'):
                kwargs['action']='store_true'
            if key=='device':
                kwargs=dict(choices=('cpu','cuda'),default='cpu')
            command.add_argument('--'+key.replace('_','-'),**kwargs)


def run(args):
    name=args.command
    kw=vars(args).copy()
    del kw['command']
    if 'out' in kw:
        out=kw['out'].resolve()
        for key,path in kw.items():
            if key not in ('out','workspace') and isinstance(path,Path):
                path=path.resolve()
                if out.is_relative_to(path) or path.is_relative_to(out):
                    raise ValueError(f'Output and --{key.replace("_","-")} must be disjoint')
    if 'cache' in kw:
        kw['source']=Dataset(kw.pop('cache'))
    if 'manifest' in kw:
        kw['manifest_path']=kw.pop('manifest')
    if name=='inventory-heldout':
        return model_artifacts.inventory(**kw)
    if name=='verify-heldout-members':
        record=model_artifacts.check_bundle(kw['bundle'],kw['source'])
        if kw['reference_root'] is not None:
            for archive in record['members']['rf'].values():
                model_artifacts.rf_reference(archive,kw['reference_root'])
        return dict(verified=list(record['members']),folds=5,smoke=record['smoke'],
                    rf_references_verified=kw['reference_root'] is not None)
    if name=='verify-heldout-manifest':
        return heldout.verify_manifest(kw['manifest_path'],kw['split'],require_ready=not kw['allow_pending'])
    if name=='prepare-heldout-manifest':
        result=heldout.prepare_manifest(**kw)
        return {key:result[key] for key in ('models','readiness','missing','smoke')}
    if name=='authorize-rf-numerical-parity':
        kw['output']=kw.pop('out')
        return rf_numerical.authorize(**kw)
    if name=='rf-parity':
        policy=kw.pop('policy')
        approval=kw.pop('numerical_authorization')
        if policy=='numerical-equivalence':
            if approval is None or kw['reference_root'] is None:
                raise ValueError('Numerical equivalence requires --numerical-authorization and --reference-root')
            fit_dir=kw.pop('fit_dir').resolve()
            if fit_dir.name!=f'fold{kw["fold"]}' or fit_dir.parent.name!='fits':
                raise ValueError('Numerical parity requires the existing RF fits/foldN directory')
            kw['output']=kw.pop('out')
            return rf_numerical.parity(**kw,rf=fit_dir.parent.parent,authorization=approval)
        if approval is not None:
            raise ValueError('Use --policy numerical-equivalence to apply a numerical authorization')
    if name in ('publish-heldout','publish-development'):
        from ..analysis import final_publication
        return (final_publication.publish_heldout if name=='publish-heldout' else
                final_publication.publish_development)(**kw)
    runners={'select-analytical':select,'rf-recover':model_artifacts.rf_fit,
             'rf-parity':model_artifacts.rf_parity,'extract-heldout-cdm':heldout.extract,
             'infer-heldout':heldout.infer,'freeze-heldout':heldout.freeze,
             'authorize-heldout-scoring':heldout.authorize,'score-heldout':heldout.score}
    if name in ('rf-recover','rf-parity'):
        kw['output']=kw.pop('out')
    if name=='infer-heldout':
        kw['cdm_path']=kw.pop('cdm')
    return runners[name](**kw)
