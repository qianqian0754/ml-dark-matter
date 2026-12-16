"""Mass-independent variable projection adapted from fit_simple_function_mass.py."""
import numpy as np
from scipy.optimize import minimize

from ..evaluation.metrics import validate_density
from ..io import SIGMAS

MODEL = 'simple-function-logratio'
SOURCE_SHA256 = '5d8e4e239b8e1e800fb723f6586f5414e8ae9ed14c74a864d502a0951d260ece'
FORMULA = 's^p * (C + (B*r - A)*exp(-r/R))'
CONFIG = dict(formula=FORMULA, target='log10(mean(SIDM)/mean(CDM))', q=0,
              R_bounds=[2.,100.], p_bounds=[.1,3.], R_starts=[2.1,8.,25.], p_starts=[.5,1.,2.],
              method='L-BFGS-B', jac='3-point', ftol=1e-14, gtol=1e-9,
              outside_disk='CDM identity', channels=list(SIGMAS), source_sha256=SOURCE_SHA256)


def fit_parameters(radii, target):
    """Fit the profile objective with the supplied optimizer and tie policy."""
    radii, target = np.asarray(radii,float), np.asarray(target,float)
    if (target.ndim!=3 or target.shape[1:]!=(3,25) or radii.shape!=(25,) or not len(target)
            or not np.isfinite(target).all() or not np.isfinite(radii).all()):
        raise ValueError('Expected nonempty finite targets of shape (N,3,25) and 25 radii')
    energy = max(float(np.sum(target**2)),np.finfo(float).tiny)
    sigmas = np.asarray(SIGMAS)
    weight = np.ones((len(target),1))

    def solve(theta):
        R,p = np.exp(theta[0]),theta[1]
        weights = weight * sigmas[None,:]**p
        decay = np.exp(-radii/R)
        design = np.column_stack((-decay,radii*decay,np.ones_like(radii)))
        norm2 = np.sum(weights**2)
        weighted_target = np.einsum('ij,ijk->k',weights,target)/norm2
        coefficients = np.linalg.lstsq(design,weighted_target,rcond=None)[0]
        radial = design @ coefficients
        return 1.0-norm2*np.dot(radial,radial)/energy,coefficients

    fits, history = [], []
    for R0 in CONFIG['R_starts']:
        for p0 in CONFIG['p_starts']:
            result = minimize(lambda theta:solve(theta)[0],[np.log(R0),p0],method=CONFIG['method'],
                              jac=CONFIG['jac'],bounds=[tuple(np.log(CONFIG['R_bounds'])),tuple(CONFIG['p_bounds'])],
                              options=dict(ftol=CONFIG['ftol'],gtol=CONFIG['gtol']))
            finite = bool(np.isfinite(result.fun))
            history.append(dict(R0=R0,p0=p0,success=bool(result.success),status=int(result.status),
                                message=str(result.message),iterations=int(result.nit),
                                evaluations=int(result.nfev),objective=float(result.fun) if finite else None))
            if result.success and finite:
                fits.append((len(history)-1,result))
    if not fits:
        raise RuntimeError('None of the nine specified starts converged')
    selected,result = min(fits,key=lambda entry:entry[1].fun)
    A,B,C = solve(result.x)[1]
    parameters = dict(A=float(A),B=float(B),C=float(C),R=float(np.exp(result.x[0])),p=float(result.x[1]),q=0.)
    return parameters,dict(selected_start=selected,starts=history)


def log_ratio(radii, parameters):
    if set(parameters)!={'A','B','C','R','p','q'} or not np.isfinite(list(parameters.values())).all():
        raise ValueError('Invalid candidate parameter keys or values')
    A,B,C,R,p,q = (parameters[k] for k in ('A','B','C','R','p','q'))
    if q!=0 or not 2-1e-14<=R<=100+1e-13 or not .1<=p<=3:
        raise ValueError('Candidate parameters outside the frozen fit domain')
    radii = np.asarray(radii,float)
    return np.asarray(SIGMAS)[:,None]**p * (C+(B*radii-A)*np.exp(-radii/R))


def predict(cdm, parameters, geometry):
    cdm = np.asarray(cdm,dtype=np.float64)
    validate_density(cdm,(len(cdm),100,100))
    prediction = np.broadcast_to(cdm[:,None],(len(cdm),3,100,100)).copy()
    multipliers = 10.**log_ratio(geometry.centers,parameters)
    prediction[...,geometry.disk] *= multipliers[:,geometry.bins]
    validate_density(prediction,(len(cdm),3,100,100))
    return prediction


def fit_coefficients(source, fit_rows):
    """Fit five shared parameters to the (projection, channel, annulus) targets."""
    geometry = source.geometry
    profiles = np.concatenate([
        geometry.profile(source.maps[part])
        for part in np.array_split(fit_rows, 24) if len(part)
    ])
    target = np.log10(profiles[:, 1:] / profiles[:, :1])
    parameters, convergence = fit_parameters(geometry.centers, target)
    return dict(parameters=parameters, config=CONFIG, convergence=convergence,
                geometry=geometry.describe())
