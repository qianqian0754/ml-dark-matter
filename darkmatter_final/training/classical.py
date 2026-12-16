"""Fit, serialize and load the final classical model artifacts."""
import joblib

from ..data.preprocessing import Transform
from ..io import read_json, write_json
from ..models.random_forest import fit_forest
from ..models.simple_function import fit_simple
from .inference import analytical_predict, random_forest_predict


def fit_classical(source, name, fit_rows, config, folder):
    if name == 'rf':
        estimator,transform,history=fit_forest(source.maps,fit_rows,source.geometry,config,'log_ratio',config['seed'])
        joblib.dump(estimator,folder/'forest.joblib',compress=3)
        write_json(folder/'statistics.json',transform.to_dict())
        write_json(folder/'training.json',history)
        return 'forest.joblib'
    spec=(dict(family=name) if name=='identity'
          else fit_simple(source.maps,source.meta,fit_rows,source.geometry))
    write_json(folder/'model.json',spec)
    return 'model.json'


def forecast_classical(source, name, cdm, config, folder):
    if name=='rf':
        # Called only after checking this project's bound fit receipt and payload hashes.
        forest=joblib.load(folder/'forest.joblib')
        scale=Transform(**read_json(folder/'statistics.json'))
        return random_forest_predict(forest,scale,cdm,source.geometry,config['positive_ratio_floor'])
    return analytical_predict(read_json(folder/'model.json'),cdm,source.geometry,config['positive_ratio_floor'])
