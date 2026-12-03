"""Identity, Gaussian, log-affine, the agreed simple function, and local RF."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestRegressor
from .transforms import Transform
from .data import augmentation_mode,d4_numpy

GAUSSIAN_CANDIDATES=[(s,domain) for domain in ('linear','log10') for s in (.25,.5,1.,2.,4.)]

def fit_affine(maps,indices):
    count=0; sx=sxx=0.; sy=np.zeros(3); sxy=np.zeros(3)
    for i in indices:
        x=np.log10(np.asarray(maps[i,0],dtype=float)); y=np.log10(np.asarray(maps[i,1:],dtype=float))
        count+=x.size; sx+=x.sum(); sxx+=np.square(x).sum(); sy+=y.sum((-2,-1)); sxy+=(y*x).sum((-2,-1))
    a=(sxy-sx*sy/count)/(sxx-sx*sx/count); b=(sy-a*sx)/count
    return dict(family='log_affine',a=a.tolist(),b=b.tolist())

def fit_simple(maps,meta,indices,geometry):
    """Fit mean signed additive profiles, equal halo and annulus weights.

    f(r)=c*ln[a*(r+b)]/(r+b). Constrain a>0,b>0 to avoid poles or a
    non-real logarithm on the full image. Variable projection fits c and
    h=c*ln(a) linearly for each b, avoiding overflow in a during fitting.
    """
    profiles=geometry.profile(np.asarray(maps[indices,1:])-np.asarray(maps[indices,0,None]))
    halos=meta['halo'][indices]
    target=np.mean([profiles[halos==h].mean(0) for h in np.unique(halos)],axis=0)
    scale=float(np.asarray(maps[indices,0]).mean())
    radius=geometry.radius
    bounds=(math.log(.05),math.log(500.))
    parameters=[]
    for cidx in range(3):
        y=target[cidx]/scale
        def solve(logb,full=False):
            b=math.exp(logb); u=radius+b
            basis=geometry.profile(np.stack((np.log(u)/u,1/u))).T
            coefs=np.linalg.lstsq(basis,y,rcond=None)[0]
            residual=basis@coefs-y
            return (b,coefs,float(np.square(residual).mean())) if full else float(np.square(residual).mean())
        grid=np.linspace(*bounds,65); costs=np.array([solve(z) for z in grid]); j=int(costs.argmin())
        left,right=grid[max(j-1,0)],grid[min(j+1,len(grid)-1)]
        opt=minimize_scalar(solve,bounds=(left,right),method='bounded',options={'xatol':1e-9})
        b,(c,h),mse=solve(float(opt.x),True)
        c*=scale; h*=scale
        loga=float(h/c) if abs(c)>1e-30 else None
        if loga is None:
            raise ValueError('Degenerate simple-function fit: c=0; cannot identify a')
        a=math.exp(loga) if -700<loga<700 else None
        parameters.append(dict(a=a,log_a=loga,b=float(b),c=float(c),h=float(h),
                               radial_fit_rmse=float(math.sqrt(mse)*scale),
                               near_b_boundary=bool(b<.051 or b>499.)))
    return dict(family='simple_function',formula='c * ln(a * (r + b)) / (r + b)',
                fit_target='halo-mean native SIDM minus CDM; equal annular weights; train only',
                domain='r >= 0 pixels; a>0, b in [0.05,500] pixels; c can have either sign',
                corners='Evaluate the same real function at all pixels; r>=50 is extrapolation and is included in pixel metrics',
                parameters=parameters)

def classical_predict(spec,x,geometry):
    x=np.asarray(x,dtype=float); family=spec['family']
    if family=='identity':
        return np.repeat(x[:,None],3,axis=1)
    if family=='gaussian':
        source=np.log10(x) if spec['domain']=='log10' else x
        result=gaussian_filter(source,sigma=(0,spec['sigma_pixels'],spec['sigma_pixels']),mode='reflect')
        if spec['domain']=='log10': result=np.power(10.,result)
        return np.repeat(result[:,None],3,axis=1)
    if family=='log_affine':
        return np.power(10.,np.log10(x[:,None])*np.array(spec['a'])[None,:,None,None]+np.array(spec['b'])[None,:,None,None])
    if family=='simple_function':
        delta=np.stack([(p['c']*np.log(geometry.radius+p['b'])+p['h'])/(geometry.radius+p['b']) for p in spec['parameters']])
        return x[:,None]+delta
    raise ValueError(family)

def pixel_features(x,transform,geometry):
    """All features use input CDM only. No SIDM, match ID, projection ID, or mass label."""
    x=np.asarray(x,dtype=float)
    z=(np.log10(x)-transform.mean)/transform.std
    features=[z,geometry.radius/50]
    for sigma in (1.,3.,7.):
        smooth=gaussian_filter(z,sigma=sigma,mode='reflect')
        features.append(smooth)
    smooth=gaussian_filter(z,3.,mode='reflect')
    variance=np.maximum(gaussian_filter(z*z,3.,mode='reflect')-smooth*smooth,0)
    gy,gx=np.gradient(z)
    features.extend((np.sqrt(variance),np.hypot(gx,gy),np.full_like(z,z.mean())))
    return np.stack(features,axis=-1).reshape(-1,len(features)).astype(np.float32)

FEATURE_NAMES=['log_cdm_standardized','radius_over_50','local_log_mean_sigma1','local_log_mean_sigma3',
               'local_log_mean_sigma7','local_log_std_sigma3','log_gradient_magnitude','global_log_mean']

def fit_forest(maps,indices,geometry,config,kind,seed):
    transform=Transform.fit(maps,indices); rng=np.random.default_rng(seed+991)
    xx=[]; yy=[]
    mode=augmentation_mode(config)
    codes=range(4) if mode=='rot4' else (0,)
    for i in indices:
        x=np.asarray(maps[i,0]); y=np.asarray(maps[i,1:])
        for code in codes:
            rx=d4_numpy(x,code); ry=d4_numpy(y,code)
            features=pixel_features(rx,transform,geometry)
            chosen=rng.choice(len(features),min(config['rf_pixels_per_map'],len(features)),replace=False)
            target=transform.target(rx[None],ry[None],kind)[0].reshape(3,-1).T
            xx.append(features[chosen]); yy.append(target[chosen])
    forest=RandomForestRegressor(n_estimators=config['rf_trees'],max_depth=config['rf_max_depth'],
        min_samples_leaf=config['rf_min_samples_leaf'],max_features=1.,criterion='squared_error',
        bootstrap=True,n_jobs=config['rf_jobs'],random_state=seed)
    forest.fit(np.concatenate(xx),np.concatenate(yy))
    return forest,transform,dict(sampled_pixels=sum(len(a) for a in xx),feature_names=FEATURE_NAMES,
                                 criterion='squared_error',kind=kind,seed=seed,
                                 augmentation='rot4' if mode=='rot4' else 'none',training_views=len(indices)*len(codes),
                                 feature_importance=forest.feature_importances_.tolist())

def forest_predict(forest,x,transform,kind,geometry):
    outputs=[]
    for image in x:
        q=forest.predict(pixel_features(image,transform,geometry)).T.reshape(1,3,*image.shape)
        outputs.append(transform.decode(image[None],q,kind)[0])
    return np.stack(outputs)
