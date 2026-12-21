import itertools

import gsd.hoomd
import numpy as np
import pytest

from flowermd.library import PrimitivePathAnalysis
from flowermd.library.simulations.ppa import _linear_chains
from flowermd.tests import BaseTest


def chains_frame(chains, box=40.0):
    xyz = np.concatenate(chains)
    starts = np.cumsum([0] + [len(c) for c in chains])
    bonds = np.concatenate(
        [
            np.c_[np.arange(a, b - 1), np.arange(a + 1, b)]
            for a, b in itertools.pairwise(starts)
        ]
    )
    frame = gsd.hoomd.Frame()
    frame.configuration.box = [box, box, box, 0, 0, 0]
    frame.particles.N = len(xyz)
    frame.particles.types = ["A"]
    frame.particles.typeid = np.zeros(len(xyz), dtype=np.uint32)
    frame.particles.position = xyz
    frame.bonds.N = len(bonds)
    frame.bonds.types = ["b"]
    frame.bonds.typeid = np.zeros(len(bonds), dtype=np.uint32)
    frame.bonds.group = bonds
    return frame


def line(points, spacing=0.5):
    out = [points[0]]
    for a, b in itertools.pairwise(points):
        n = int(np.ceil(np.linalg.norm(np.subtract(b, a)) / spacing))
        out += [np.add(a, (np.subtract(b, a)) * k / n) for k in range(1, n + 1)]
    return np.array(out)


def random_walk(n, seed=0):
    steps = np.random.default_rng(seed).normal(size=(n - 1, 3))
    steps *= 0.97 / np.linalg.norm(steps, axis=1, keepdims=True)
    return np.r_[np.zeros((1, 3)), np.cumsum(steps, axis=0)]


class TestPrimitivePathAnalysis(BaseTest):
    def test_linear_chains(self):
        chains = _linear_chains(6, [[4, 5], [1, 2], [0, 1], [3, 4]])
        assert [c.tolist() for c in chains] == [[0, 1, 2], [3, 4, 5]]
        with pytest.raises(ValueError):
            _linear_chains(3, [[0, 1], [1, 2], [2, 0]])

    def test_free_chain_straightens(self):
        frame = chains_frame([random_walk(40)])
        ppa = PrimitivePathAnalysis(
            frame, gsd_write_freq=1e6, log_write_freq=1e6
        )
        ends = frame.particles.position[[0, -1]]
        stages = ppa.run_ppa()
        assert all(s["converged"] for s in stages)
        lpp = ppa.primitive_path_lengths[0]
        assert np.isclose(lpp, np.sqrt(ppa.end_to_end_sq[0]), rtol=1e-3)
        snap = ppa.state.get_snapshot()
        assert np.allclose(snap.particles.position[[0, -1]], ends)
        assert np.isclose(ppa.entanglement_length("classical"), 39, rtol=1e-2)

    def hooked(self, spacing):
        rod = line([(-15, 0, 0), (15, 0, 0)], spacing)
        hook = line([(0, -5, 5), (0, 2, 5), (0, 2, -5), (0, -5, -5)], spacing)
        return PrimitivePathAnalysis(
            chains_frame([rod, hook]), gsd_write_freq=1e6, log_write_freq=1e6
        )

    def test_hooked_chain_stays_hooked(self):
        ppa = self.hooked(0.2)
        ppa.run_ppa()
        lpp = ppa.primitive_path_lengths
        # unhooked, both would be straight: 30 and 10
        assert lpp[0] > 30.3
        assert lpp[1] > 10.5

    def test_long_bonds_warn(self):
        ppa = self.hooked(0.5)
        with pytest.warns(UserWarning, match="may have crossed"):
            ppa.run_ppa()

    def test_unknown_estimator(self):
        ppa = PrimitivePathAnalysis(
            chains_frame([random_walk(10)]),
            gsd_write_freq=1e6,
            log_write_freq=1e6,
        )
        with pytest.raises(ValueError):
            ppa.entanglement_length("other")
