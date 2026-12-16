"""The frozen signed additive radial fit."""
import math
import numpy as np
from scipy.optimize import minimize_scalar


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

def simple_predict(spec, x, geometry):
    if spec['family'] != 'simple_function':
        raise ValueError('Expected Simple Function coefficients')
    x = np.asarray(x,dtype=float)
    delta = np.stack([(p['c']*np.log(geometry.radius+p['b'])+p['h'])/(geometry.radius+p['b'])
                      for p in spec['parameters']])
    return x[:, None]+delta
