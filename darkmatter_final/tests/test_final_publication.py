"""Regression tests for independently drawn central-response intervals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import matplotlib.pyplot as plt
import numpy as np

from darkmatter_final.analysis.final_publication import MODEL, PALETTE, physics
from darkmatter_final.io import SIGMAS, write_csv


class CentralResponsePlotTests(TestCase):
    def setUp(self):
        self.scores=Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(plt.close,'all')
        write_csv(self.scores/'radial_profiles.csv',[
            dict(model=name,sigma=sigma,radius_px=radius,
                 mean_response_pp=-1.,ci_low_pp=-2.,ci_high_pp=0.)
            for name in ('truth',MODEL) for sigma in SIGMAS for radius in (1.,3.)])

    def write_central(self, estimates, lower, upper):
        write_csv(self.scores/'central_responses.csv',[
            dict(model=name,sigma=sigma,mean_central_reduction_pp=y,ci_low_pp=lo,ci_high_pp=hi)
            for name,values in (('truth',zip((2.,8.,4.),(1.,5.,3.),(3.,6.,5.))),
                                (MODEL,zip(estimates,lower,upper)))
            for sigma,(y,lo,hi) in zip(SIGMAS,values)])

    def test_renders_exact_points_and_intervals_even_when_disjoint(self):
        estimates,lower,upper=(2.,5.,6.),(1.,5.,7.),(3.,5.,8.)
        self.write_central(estimates,lower,upper)
        fig=physics(self.scores,(MODEL,))
        fig.canvas.draw()
        ax=fig.axes[3]
        line,*caps=[line for line in ax.lines if line.get_color()==PALETTE[MODEL]]
        np.testing.assert_array_equal(line.get_xdata(),SIGMAS)
        np.testing.assert_array_equal(line.get_ydata(),estimates)
        self.assertEqual([cap.get_marker() for cap in caps],['_','_'])
        for cap,endpoints in zip(caps,(lower,upper)):
            np.testing.assert_array_equal(cap.get_xdata(),SIGMAS)
            np.testing.assert_array_equal(cap.get_ydata(),endpoints)
        expected=[[(sigma,lo),(sigma,hi)] for sigma,lo,hi in zip(SIGMAS,lower,upper)]
        np.testing.assert_array_equal(ax.collections[1].get_segments(),expected)

    def test_rejects_nonfinite_values_and_inverted_intervals(self):
        for point,lo,hi in ((np.nan,1.,3.),(2.,-np.inf,3.),(2.,1.,np.inf),(2.,3.,1.)):
            with self.subTest(point=point,lower=lo,upper=hi):
                self.write_central((point,2.,2.),(lo,1.,1.),(hi,3.,3.))
                with self.assertRaisesRegex(ValueError,'finite values and ordered interval bounds'):
                    physics(self.scores,(MODEL,))
