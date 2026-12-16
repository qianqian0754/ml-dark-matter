"""Frozen image-only pixel features and one multi-output forest."""
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestRegressor

from ..data.preprocessing import Transform, augmentation_mode, d4_numpy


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
