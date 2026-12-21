"""Primitive path analysis (PPA) simulation class."""

import copy
import warnings

import hoomd
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from flowermd.base.simulation import Simulation
from flowermd.library.forcefields import KremerGrestBeadSpring
from flowermd.utils import BondCrossingMonitor, ChainMonitor, calculations


class PrimitivePathAnalysis(Simulation):
    """HOOMD-Blue primitive path analysis (PPA) of linear bead-spring chains.

    Following Everaers et al., Science 303, 823 (2004) and the protocol of
    Sukumaran et al., J. Polym. Sci. B 43, 917 (2005): chain ends are held
    fixed, intrachain pair interactions are removed, bonds become pure FENE
    springs (zero rest length) and interchain pairs are purely repulsive
    (WCA). Minimizing the energy contracts every chain to its primitive path.
    `run_ppa` repeats the minimization at a series of interchain diameters,
    e.g. a reduction by 4 as in Hoy & Robbins, PRE 72, 061802 (2005).

    The forces are `KremerGrestBeadSpring` with the bond WCA switched off and
    each chain made a floppy body, so the neighbor list excludes every
    same-chain pair, including a chain's periodic images.

    Parameters
    ----------
    initial_state : gsd.hoomd.Frame
        Linear chains; it is copied, not modified. The copy has one bead type
        A and one bond type A-A; angles and dihedrals get no forces.
    sigma : float, default 1.0
        Interchain WCA diameter before any reduction.
    epsilon : float, default 1.0
    bond_k : float, default 100.0
        FENE spring constant.
    bond_r0 : float, default 1.5
        FENE maximum extension.
    external_forces : list of hoomd.md.force.Force, optional
        Forces kept during PPA, such as confining walls.
    dt : float, default 0.006
        MD time step, and the largest FIRE time step.
    device, seed, gsd_write_freq, gsd_file_name, log_write_freq, log_file_name
        As for flowermd.base.Simulation.

    Attributes
    ----------
    chains : list of numpy.ndarray
        Particle indices of each chain in contour order.
    chain_labels : numpy.ndarray
        Chain index of each particle; crossings are only counted between
        different chains.
    chain_monitor : flowermd.utils.ChainMonitor
        Contour length, end-to-end distance, bond-length std and max, and
        end displacement per chain. It and ("ppa", "ne_classical"),
        ("ppa", "ne_modified"), ("ppa", "uniform_chains") and
        ("ppa", "diameter") are logged by the GSD and table writers at
        `gsd_write_freq` and `log_write_freq`.
    """

    def __init__(
        self,
        initial_state,
        sigma=1.0,
        epsilon=1.0,
        bond_k=100.0,
        bond_r0=1.5,
        external_forces=(),
        dt=0.006,
        device=hoomd.device.auto_select(),
        seed=42,
        gsd_write_freq=1e4,
        gsd_file_name="ppa.gsd",
        log_write_freq=1e3,
        log_file_name="ppa_log.txt",
    ):
        frame = copy.deepcopy(initial_state)
        n = frame.particles.N
        self.chains = _linear_chains(n, frame.bonds.group)
        body = np.empty(n, dtype=np.int32)
        for i, chain in enumerate(self.chains):
            body[chain] = -2 - i
        frame.particles.body = body
        self.chain_labels = -2 - body
        frame.particles.velocity = np.zeros((n, 3))
        frame.particles.types = ["A"]
        frame.particles.typeid = np.zeros(n, dtype=np.uint32)
        frame.bonds.types = ["A-A"]
        frame.bonds.typeid = np.zeros(frame.bonds.N, dtype=np.uint32)
        self.sigma = sigma
        self.epsilon = epsilon
        kg = KremerGrestBeadSpring(
            bond_k=bond_k,
            bond_max=bond_r0,
            sigma=sigma,
            epsilon=epsilon,
            bead_name="A",
        )
        self._pair, bond = kg.hoomd_forces
        self._pair.nlist.exclusions = ("bond", "body")
        self._pair.mode = "shift"
        bond.params["A-A"] = {**bond.params["A-A"], "epsilon": 0.0}
        super().__init__(
            initial_state=frame,
            forcefield=[self._pair, bond, *external_forces],
            dt=dt,
            device=device,
            seed=seed,
            gsd_write_freq=gsd_write_freq,
            gsd_file_name=gsd_file_name,
            log_write_freq=log_write_freq,
            log_file_name=log_file_name,
        )
        ends = np.concatenate([c[[0, -1]] for c in self.chains])
        self.integrate_group = hoomd.filter.SetDifference(
            hoomd.filter.All(), hoomd.filter.Tags(ends.astype(np.uint32))
        )
        self.uniform_tol = 0.006
        self.chain_monitor = ChainMonitor(
            self.chains,
            quantities=(
                "contour_length",
                "end_to_end_sq",
                "bond_length_std",
                "bond_length_max",
                "end_displacement",
            ),
        )
        self.operations.writers.append(
            hoomd.write.CustomWriter(
                action=self.chain_monitor,
                trigger=hoomd.trigger.Periodic(10**9),
            )
        )
        for writer in self.operations.writers:
            if isinstance(writer, hoomd.write.GSD):
                self._add_ppa_loggables(writer.logger.logger)
            elif isinstance(writer, hoomd.write.Table):
                self._add_ppa_loggables(writer.logger)

    def _add_ppa_loggables(self, logger):
        """Log chain statistics, Ne, uniform chains and the diameter."""
        monitor = self.chain_monitor
        self.chain_monitor.add_to(logger)
        bonds = monitor.n_bonds.mean()

        def ne(estimator):
            return calculations.entanglement_length(
                monitor.values("contour_length"),
                monitor.values("end_to_end_sq"),
                bonds,
                estimator,
            )

        for estimator in ("classical", "modified"):
            logger[("ppa", f"ne_{estimator}")] = (
                lambda e=estimator: ne(e),
                "scalar",
            )
        logger[("ppa", "uniform_chains")] = (
            lambda: int(
                (monitor.values("bond_length_std") < self.uniform_tol).sum()
            ),
            "scalar",
        )
        logger[("ppa", "diameter")] = (lambda: float(self.diameter), "scalar")

    @property
    def diameter(self):
        """Current interchain diameter (the WCA sigma)."""
        return self._pair.params[("A", "A")]["sigma"]

    def _set_diameter(self, sigma):
        self._pair.params[("A", "A")] = {
            "epsilon": self.epsilon,
            "sigma": sigma,
        }
        self._pair.r_cut[("A", "A")] = 2 ** (1 / 6) * sigma

    def _chain_args(self):
        snap = self.state.get_snapshot()
        box = self.state.box
        return snap.particles.position, self.chains, (box.Lx, box.Ly, box.Lz)

    @property
    def primitive_path_lengths(self):
        """Contour length of each chain in its current conformation."""
        return calculations.contour_lengths(*self._chain_args())

    @property
    def end_to_end_sq(self):
        """Squared end-to-end distance of each chain."""
        return calculations.end_to_end_sq(*self._chain_args())

    @property
    def bond_length_std(self):
        """Standard deviation of the bond lengths of each chain."""
        return calculations.bond_length_stats(*self._chain_args())[1]

    @property
    def max_bond_length(self):
        """Longest bond in the current conformation."""
        return float(
            calculations.bond_length_stats(*self._chain_args())[2].max()
        )

    def entanglement_length(self, estimator="modified"):
        """Entanglement length in bonds from the current primitive paths.

        Parameters
        ----------
        estimator : str, default "modified"
            "classical" or "modified"; see
            `flowermd.utils.calculations.entanglement_length`.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            For an unknown estimator.
        """
        return calculations.entanglement_length(
            self.primitive_path_lengths,
            self.end_to_end_sq,
            np.mean([len(c) - 1 for c in self.chains]),
            estimator,
        )

    def run_ppa(
        self,
        method="langevin",
        diameter_scales=(1.0, 0.25),
        n_steps=1e5,
        kT=0.001,
        damp_gamma=20.0,
        damp_steps=1000,
        gamma=0.5,
        chunk_steps=1000,
        force_tol=1e-3,
        energy_tol=1e-8,
        monitor_period=10,
        check_crossings=False,
        max_bond_ratio=1.2,
        uniform_tol=0.006,
    ):
        """Contract the chains at each interchain diameter sigma * scale.

        With "langevin" (Sukumaran et al. 2005), each stage runs Langevin
        dynamics at `kT` from zero velocities: `damp_steps` with drag
        `damp_gamma`, then `n_steps` with drag `gamma`. With "fire", each
        stage runs FIRE in chunks of `chunk_steps` until it converges or
        `n_steps` have run. A `flowermd.utils.BondCrossingMonitor`, kept as
        `self.monitor`, checks every `monitor_period` steps for crossings
        between different chains. A warning is issued if a bond exceeds
        `max_bond_ratio` times the stage diameter or if crossings are found.

        Parameters
        ----------
        method : str, default "langevin"
            Set the integration method used. Options are "langevin" or "fire".
        diameter_scales : sequence of float, default (1.0, 0.25)
        n_steps : int, default 1e5
            Steps per stage at drag `gamma`, or most FIRE steps per stage.
        kT : float, default 0.001
        damp_gamma : float, default 20.0
        damp_steps : int, default 1000
        gamma : float, default 0.5
        chunk_steps : int, default 1000
            FIRE steps between convergence checks.
        force_tol, energy_tol : float
            FIRE convergence tolerances.
        monitor_period : int, default 10
        check_crossings : bool, default False
            Also test bond pairs for crossings (costly).
        max_bond_ratio : float, default 1.2
        uniform_tol : float, default 0.006
            A chain's tension counts as uniform when the standard deviation
            of its bond lengths is below this.

        Returns
        -------
        list of dict
            Per stage: diameter, steps, converged (FIRE only), mean_lpp,
            max_bond (longest seen during the stage), max_move (largest bead
            move between checks), uniform_chains and, with
            `check_crossings`, crossings.

        Raises
        ------
        ValueError
            For an unknown method.
        """
        if method not in ("langevin", "fire"):
            raise ValueError(f"Unknown method {method!r}.")
        self.uniform_tol = uniform_tol
        self.monitor = BondCrossingMonitor(
            check_crossings=check_crossings, labels=self.chain_labels
        )
        writer = hoomd.write.CustomWriter(
            action=self.monitor,
            trigger=hoomd.trigger.Periodic(int(monitor_period)),
        )
        self.operations.writers.append(writer)
        stages = []
        for scale in diameter_scales:
            diameter = self.sigma * scale
            self._set_diameter(diameter)
            seen = len(self.monitor.crossings)
            self.monitor.max_move = 0.0
            self.monitor.max_bond = 0.0
            stage = {"diameter": diameter}
            if method == "langevin":
                snap = self.state.get_snapshot()
                snap.particles.velocity[:] = 0.0
                self.state.set_snapshot(snap)
                for steps, drag in ((damp_steps, damp_gamma), (n_steps, gamma)):
                    self.run_langevin(
                        int(steps),
                        kT=kT,
                        default_gamma=drag,
                        thermalize_particles=False,
                        write_at_start=False,
                    )
                stage["steps"] = int(damp_steps + n_steps)
            else:
                self.set_fire_minimizer(
                    fire_kwargs={
                        "force_tol": force_tol,
                        "energy_tol": energy_tol,
                        "angmom_tol": 1.0,
                    },
                    integrator_method=hoomd.md.methods.ConstantVolume,
                    method_kwargs={"filter": self.integrate_group},
                )
                steps = 0
                while steps < n_steps and not self.integrator.converged:
                    self.run(chunk_steps)
                    steps += chunk_steps
                stage["steps"] = steps
                stage["converged"] = bool(self.integrator.converged)
            stage["mean_lpp"] = float(self.primitive_path_lengths.mean())
            stage["max_bond"] = max(self.monitor.max_bond, self.max_bond_length)
            stage["max_move"] = self.monitor.max_move
            stage["uniform_chains"] = int(
                (self.bond_length_std < uniform_tol).sum()
            )
            if check_crossings:
                stage["crossings"] = len(self.monitor.crossings) - seen
                if stage["crossings"]:
                    warnings.warn(
                        f"{stage['crossings']} bond crossings at diameter "
                        f"{diameter:.3f}."
                    )
            if stage["max_bond"] > max_bond_ratio * diameter:
                warnings.warn(
                    f"Longest bond {stage['max_bond']:.3f} exceeds "
                    f"{max_bond_ratio} x the diameter {diameter:.3f}; chains "
                    "may have crossed."
                )
            stages.append(stage)
        self.operations.writers.remove(writer)
        return stages


def _linear_chains(n_particles, bonds):
    """Index arrays of each linear chain, in contour order from one end.

    Parameters
    ----------
    n_particles : int
    bonds : numpy.ndarray (n_bonds, 2)

    Returns
    -------
    list of numpy.ndarray

    Raises
    ------
    ValueError
        If a bead has more than two bonds or a chain is a ring.
    """
    bonds = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    degree = np.bincount(bonds.ravel(), minlength=n_particles)
    if (degree > 2).any():
        raise ValueError("Every bead must have at most two bonds.")
    neighbors = [[] for _ in range(n_particles)]
    for a, b in bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    graph = coo_matrix(
        (np.ones(len(bonds)), (bonds[:, 0], bonds[:, 1])),
        shape=(n_particles, n_particles),
    )
    n_chains, label = connected_components(graph, directed=False)
    chains = []
    for c in range(n_chains):
        members = np.flatnonzero(label == c)
        ends = members[degree[members] <= 1]
        if len(ends) == 0:
            raise ValueError("Rings have no primitive path.")
        order, previous = [ends.min()], -1
        while len(order) < len(members):
            current = order[-1]
            step = next(n for n in neighbors[current] if n != previous)
            previous = current
            order.append(step)
        chains.append(np.array(order))
    return chains
