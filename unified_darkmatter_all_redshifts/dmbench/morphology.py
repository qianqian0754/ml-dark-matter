"""Low-dimensional image registration with spatially separated fit and evaluation pixels."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares


def shape_moments(mass, geometry):
    offsets = np.indices(mass.shape, dtype=float)[:, geometry.disk] - geometry.center[:, None]
    weights = mass[geometry.disk] / mass[geometry.disk].sum()
    centroid = offsets @ weights
    centered = offsets - centroid[:, None]
    values, vectors = np.linalg.eigh((centered * weights) @ centered.T)
    ellipticity = 1 - np.sqrt(values[0] / values[1]) if values[1] > 0 else 0.
    angle = np.degrees(np.arctan2(*vectors[:, 1])) if ellipticity > .02 else None
    return centroid, float(ellipticity), angle


def morphology(a, b, geometry):
    ca, ea, pa = shape_moments(a, geometry)
    cb, eb, pb = shape_moments(b, geometry)
    angle = None if pa is None or pb is None else abs((pb-pa+90) % 180-90)
    return dict(centroid_offset_px=float(np.linalg.norm(cb-ca)), ellipticity_difference=eb-ea,
                axis_rotation_deg=angle)


class Registration:
    """Linear image-plane displacements in log-mass space on a common interior crop."""

    def __init__(self, shape):
        grid = np.indices(shape, dtype=float)
        center = (np.asarray(shape)-1)/2
        border = min(9, min(shape)//4)
        disk = np.all((grid >= border) & (grid <= (np.asarray(shape)-1-border)[:, None, None]), axis=0)
        block = max(2, min(shape)//10)
        checkerboard = ((grid//block).sum(0) % 2) == 0
        self.coords = grid[:, disk]
        self.fit = checkerboard[disk]
        self.evaluate = ~self.fit
        self.disk = disk
        relative = (self.coords-center[:, None]) / center[:, None]
        self.affine = relative.T
        y, x = relative
        self.local = np.stack([(1+a*y)*(1+b*x)/4 for a, b in ((-1,-1),(-1,1),(1,-1),(1,1))], axis=1)
        self.bounds = dict(translation=min(4., border*.45), affine=min(2., border*.2), local=min(2., border*.24))

    def measure(self, moving, target):
        truth = np.log10(np.asarray(target, dtype=float))[self.disk]
        log_moving = np.log10(np.asarray(moving, dtype=float))
        unchanged = log_moving[self.disk]
        scale = max(float(np.std(truth[self.fit])), .05)
        fixed_l1 = float(np.abs(unchanged[self.evaluate]-truth[self.evaluate]).mean())
        result = {}
        translation = None
        for name, extra in (('translation', None), ('affine', self.affine), ('local', self.local)):
            n = 0 if extra is None else extra.shape[1]
            origin = np.zeros((2, n+1))
            if translation is not None:
                origin[:, 0] = translation
            bound = np.full_like(origin, self.bounds[name])
            bound[:, 0] = self.bounds['translation']
            basis = np.ones((len(truth), n+1))
            if extra is not None:
                basis[:, 1:] = extra

            def apply(parameters, mask):
                moved = self.coords[:, mask] + parameters.reshape(2, -1) @ basis[mask].T
                return map_coordinates(log_moving, moved, order=1, mode='nearest', prefilter=False)

            def residual(parameters):
                errors = (apply(parameters, self.fit)-truth[self.fit])/scale
                if n:
                    # Regularize departures from a global shift in units of the fit residual.
                    penalty = .04*np.sqrt(self.fit.sum()/n)*parameters.reshape(2, -1)[:, 1:].ravel()
                    return np.r_[errors, penalty]
                return errors

            solution = least_squares(residual, origin.ravel(), bounds=(-bound.ravel(), bound.ravel()),
                                     max_nfev=22, diff_step=1e-3, ftol=1e-5)
            parameters = solution.x.reshape(2, -1)
            if extra is None:
                translation = parameters[:, 0]
            aligned = float(np.abs(apply(solution.x, self.evaluate)-truth[self.evaluate]).mean())
            residual_field = parameters[:, 1:] @ basis[self.evaluate, 1:].T
            result[name] = dict(before_log_mae=fixed_l1, aligned_log_mae=aligned,
                                improvement_dex=fixed_l1-aligned, fit_converged=bool(solution.success),
                                shift_px=float(np.linalg.norm(parameters[:, 0])),
                                local_rms_px=float(np.sqrt(np.mean(np.sum(residual_field**2, axis=0)))))
        return result
