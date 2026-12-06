import unittest

import numpy as np
from scipy.integrate import quad

from hawking_jumps import Model, simulate, simulate_path
from hawking_jumps.forward import (check_convergence, path_tail_bound, scalar_mean_count,
                                   scalar_mean_energy, solve_forward)
from hawking_jumps.observables import (energy_spectrum_tail_bound, paper_four_bin_negativity,
                                       posterior_after_one_emission, scalar_continuous_drift,
                                       semiclassical_scalar_energy, scalar_window_silence,
                                       scalar_aged_click_covariance)


class ProjectTests(unittest.TestCase):
    def test_mark_normalisation(self):
        model, e = Model(), .79
        for z in (0, 1):
            for n in (0, 1, 9):
                value = quad(lambda ef: model.channel_kernel(e, ef, z, n), 0, e)[0]
                expected = e**2.5 * model.m[z] * (1-model.q[z]) * model.q[z]**n
                self.assertAlmostEqual(value, expected, places=10)

    def test_paths_and_windowed_spectra(self):
        model = Model()
        t = simulate_path(model, 9, seed=321)
        self.assertTrue(np.all(np.diff(t.energy) <= 0))
        self.assertAlmostEqual(t.energy[-1] + sum(t.emitted_energy), 1)
        s = simulate(model, [0, 2, 9], 400, seed=598, spectrum_edges=[0, .25, .5, 1], spectrum_start=2)
        np.testing.assert_equal(s.spectrum.sum(1), s.count[:, 2] - s.count[:, 1])
        np.testing.assert_allclose(s.energy_spectrum.sum(1), s.energy[:, 1] - s.energy[:, 2], atol=1e-14)

    def test_forward_scalar(self):
        t = [0, 1e-8, 1, 4, 16]
        f = solve_forward(Model.scalar(), t, channels=1, cells=96, spectrum_edges=[0, .25, .5, 1])
        np.testing.assert_allclose(f.energy, scalar_mean_energy(t), atol=4e-5)
        np.testing.assert_allclose(f.count, scalar_mean_count(t), atol=1e-4)
        np.testing.assert_allclose(1-f.energy, f.energy_spectrum.sum(1), atol=1e-10)
        np.testing.assert_allclose(f.count, f.spectrum.sum(1), atol=1e-10)
        np.testing.assert_allclose(f.probability.sum(axis=(1, 2)), 1, atol=1e-12)
        self.assertTrue(np.all(scalar_continuous_drift(t) >= scalar_mean_energy(t)-1e-15))
        self.assertAlmostEqual(semiclassical_scalar_energy(0., .1), 1.)

    def test_memory_even_at_same_observation_time_energy_and_count(self):
        args = (Model(),)
        early = posterior_after_one_emission(*args, .2, 2., .5)
        late = posterior_after_one_emission(*args, 1.8, 2., .5)
        self.assertAlmostEqual(early[1], .3136678794, places=8)
        self.assertAlmostEqual(late[1], .3272971357, places=8)
        self.assertGreater((late-early) @ np.array(args[0].m), .01)
        fixed = Model(q=(0, 0), m=(2, 1), alpha=0, beta=0)
        np.testing.assert_equal(posterior_after_one_emission(fixed, 1000, 2000, .5), [1, 0])

    def test_finite_and_uniform_bounds(self):
        model, t, k = Model(), 12, 8
        self.assertAlmostEqual(path_tail_bound(model, t, k), -np.expm1(-t*1.8*.65**k))
        self.assertAlmostEqual(energy_spectrum_tail_bound(model, k), 3.5*.65**k)
        self.assertEqual(energy_spectrum_tail_bound(Model.scalar(), 1), 0)
        out = check_convergence(model, [0., 1.], spectrum_edges=[0., .5, 1.], channels=1,
                                cells=4, max_channels=2, max_cells=8, tolerance=1e-12,
                                tail_tolerance=1e-12)
        self.assertFalse(out.converged)
        self.assertEqual(out.history[-1].channels, 2)

    def test_analytic_entanglement_reference(self):
        self.assertAlmostEqual(paper_four_bin_negativity(), .221994, places=6)

    def test_counting_paper_reference(self):
        self.assertAlmostEqual(scalar_window_silence(np.inf, 1.), .761254696648, places=11)
        self.assertAlmostEqual(scalar_aged_click_covariance(), -.005677971635, places=11)
        self.assertEqual(scalar_window_silence(0, 4), 1.)

    def test_frozen_model(self):
        s = simulate(Model(m=(0, 0)), [0, 1, 1e5], 4)
        np.testing.assert_equal(s.energy, np.ones_like(s.energy))
        np.testing.assert_equal(s.count, np.zeros_like(s.count))
        absorbed = simulate(Model(m=(0, 1), alpha=0), [1e9], 2)
        np.testing.assert_equal(absorbed.count, [[0], [0]])


if __name__ == "__main__":
    unittest.main()
