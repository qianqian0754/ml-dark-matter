"""Fit, serialize and load the final classical model artifacts."""
import joblib

from ..data.preprocessing import Transform
from ..io import read_json, write_json
from ..models.random_forest import fit_forest
from ..models.identity import predict_identity
from ..models.simple_logratio import fit_coefficients, predict
from .inference import random_forest_predict


def fit_classical(source, name, fit_rows, config, folder):
    if name == 'rf':
        estimator,transform,history=fit_forest(source.maps,fit_rows,source.geometry,config,'log_ratio',config['seed'])
        joblib.dump(estimator,folder/'forest.joblib',compress=3)
        write_json(folder/'statistics.json',transform.to_dict())
        write_json(folder/'training.json',history)
        return 'forest.joblib'
    if name == 'identity':
        write_json(folder/'model.json', dict(family=name))
        return 'model.json'
    write_json(folder/'coefficients.json', fit_coefficients(source, fit_rows))
    return 'coefficients.json'


def forecast_classical(geometry, name, cdm, config, folder):
    if name=='rf':
        # Called only after checking this project's bound fit receipt and payload hashes.
        forest=joblib.load(folder/'forest.joblib')
        scale=Transform(**read_json(folder/'statistics.json'))
        return random_forest_predict(forest,scale,cdm,geometry,config['positive_ratio_floor'])
    if name == 'identity':
        return predict_identity(cdm)
    coefficients = read_json(folder/'coefficients.json')
    return predict(cdm, coefficients['parameters'], geometry)
