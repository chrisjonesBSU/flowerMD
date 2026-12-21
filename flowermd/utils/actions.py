import hoomd
import numpy as np

from flowermd.utils import calculations


class StdOutLogger(hoomd.custom.Action):
    def __init__(self, n_steps, sim):
        self.n_steps = int(n_steps)
        self.sim = sim
        self.starting_step = sim.timestep

    def act(self, timestep):
        if timestep != 0:
            tps = np.round(self.sim.tps, 2)
            current_step = self.sim.timestep - self.starting_step
            eta = np.round((self.n_steps - current_step) / (60 * tps), 1)
            if eta <= 60.0:
                print(
                    f"Step {current_step} of {self.n_steps}; TPS: {tps}; ETA: "
                    f"{eta} minutes"
                )
            else:
                eta_hour = eta // 60
                eta_min = np.round(eta % 60, 0)
                print(
                    f"Step {current_step} of {self.n_steps}; TPS: {tps}; ETA: "
                    f"{eta_hour} hours, {eta_min} minutes"
                )


class PullParticles(hoomd.custom.Action):
    def __init__(self, shift_by, axis, neg_filter, pos_filter):
        self.shift_by = shift_by
        self.axis = axis
        self.neg_filter = neg_filter
        self.pos_filter = pos_filter

    def act(self, timestep):
        with self._state.cpu_local_snapshot as snap:
            neg_filter = snap.particles.rtag[self.neg_filter.tags]
            pos_filter = snap.particles.rtag[self.pos_filter.tags]
            snap.particles.position[neg_filter] -= self.shift_by * self.axis
            snap.particles.position[pos_filter] += self.shift_by * self.axis


class UpdateWalls(hoomd.custom.Action):
    def __init__(self, sim):
        self.sim = sim

    def act(self, timestep):
        self.update_walls()

    def update_walls(self):
        for wall_axis in self.sim._wall_forces:
            wall_force = self.sim._wall_forces[wall_axis][0]
            wall_kwargs = self.sim._wall_forces[wall_axis][1]
            self.sim.remove_force(wall_force)
            self.sim.add_walls(wall_axis, **wall_kwargs)


class ScaleEpsilon(hoomd.custom.Action):
    def __init__(self, sim, scale_factor):
        self.scale_factor = scale_factor
        self.sim = sim

    def act(self, timestep):
        self.sim.adjust_epsilon(scale_by=self.scale_factor)


class ScaleSigma(hoomd.custom.Action):
    def __init__(self, sim, scale_factor, scale_r_cut=False):
        self.scale_factor = scale_factor
        self.sim = sim
        self.scale_r_cut = scale_r_cut

    def act(self, timestep):
        self.sim.adjust_sigma(
            scale_by=self.scale_factor, scale_r_cut=self.scale_r_cut
        )


class ShiftEpsilon(hoomd.custom.Action):
    def __init__(self, sim, shift_by):
        self.shift_by = shift_by
        self.sim = sim

    def act(self, timestep):
        self.sim.adjust_epsilon(shift_by=self.shift_by)


class ShiftSigma(hoomd.custom.Action):
    def __init__(self, sim, shift_by, scale_r_cut=False):
        self.shift_by = shift_by
        self.sim = sim
        self.scale_r_cut = scale_r_cut

    def act(self, timestep):
        self.sim.adjust_sigma(
            shift_by=self.shift_by, scale_r_cut=self.scale_r_cut
        )


def _unwrapped_positions(state):
    """Unwrapped positions in tag order."""
    with state.cpu_local_snapshot as snap:
        order = snap.particles.rtag[: state.N_particles]
        xyz = np.array(snap.particles.position[order], dtype=float)
        image = np.array(snap.particles.image[order])
    box = state.box
    return calculations.unwrap_positions(xyz, image, (box.Lx, box.Ly, box.Lz))


class BondCrossingMonitor(hoomd.custom.Action):
    """Track the longest bond and record bonds passing through each other.

    For crossings, each bead is taken to move in a straight line between
    consecutive calls, so the trigger period must keep moves small next to
    bond lengths; `max_move` reports the largest move seen. A pair crosses
    when its four end points become coplanar at a moment when the two bonds
    intersect. Bonds are taken at their minimum image in an orthorhombic
    box.

    Parameters
    ----------
    check_crossings : bool, default True
        Test bond pairs for crossings; otherwise track bond lengths only.
    cutoff : float, default 1.5
        Largest distance between bond midpoints that is checked.
    tol : float, default 0.1
        Largest separation of the bonds at the coplanar moment.
    labels : array-like (n_particles,), optional
        Bonds whose first particles share a label are not tested against
        each other, e.g. chains in primitive path analysis.

    Attributes
    ----------
    crossings : list of tuple
        ``(timestep, bond_a, bond_b)`` for each crossing, as indices into
        the state's bond list.
    max_move : float
        Largest bead displacement between consecutive calls.
    max_bond : float
        Longest bond seen.
    """

    def __init__(self, check_crossings=True, cutoff=1.5, tol=0.1, labels=None):
        self.check_crossings = check_crossings
        self.labels = None if labels is None else np.asarray(labels)
        self.cutoff = cutoff
        self.tol = tol
        self.crossings = []
        self.max_move = 0.0
        self.max_bond = 0.0
        self._prev = None
        self._bonds = None

    def act(self, timestep):
        xyz = _unwrapped_positions(self._state)
        if self._bonds is None:
            self._bonds = np.array(
                self._state.get_snapshot().bonds.group, dtype=np.int64
            )
        box = self._state.box
        L = np.array([box.Lx, box.Ly, box.Lz])
        d = xyz[self._bonds[:, 1]] - xyz[self._bonds[:, 0]]
        d -= L * np.round(d / L)
        self.max_bond = max(self.max_bond, float(np.sqrt((d**2).sum(1).max())))
        if self._prev is not None:
            self.max_move = max(
                self.max_move,
                float(np.linalg.norm(xyz - self._prev, axis=1).max()),
            )
            if self.check_crossings:
                for a, b in self._crossing_pairs(self._prev, xyz, L):
                    self.crossings.append((timestep, int(a), int(b)))
        self._prev = xyz

    def _crossing_pairs(self, xyz0, xyz1, L):
        from scipy.spatial import cKDTree

        bonds = self._bonds

        def image(d):
            return d - L * np.round(d / L)

        mid = xyz0[bonds[:, 0]] + 0.5 * image(
            xyz0[bonds[:, 1]] - xyz0[bonds[:, 0]]
        )
        wrapped = np.mod(mid, L)
        wrapped[wrapped >= L] = 0.0
        pairs = cKDTree(wrapped, boxsize=L).query_pairs(
            self.cutoff, output_type="ndarray"
        )
        b1, b2 = bonds[pairs[:, 0]], bonds[pairs[:, 1]]
        disjoint = ~(b1[:, :, None] == b2[:, None, :]).any(axis=(1, 2))
        if self.labels is not None:
            disjoint &= self.labels[b1[:, 0]] != self.labels[b2[:, 0]]
        pairs, b1, b2 = pairs[disjoint], b1[disjoint], b2[disjoint]
        shift = -L * np.round((mid[pairs[:, 1]] - mid[pairs[:, 0]]) / L)

        def ends(xyz):
            a, c = xyz[b1[:, 0]], xyz[b2[:, 0]] + shift
            b = a + image(xyz[b1[:, 1]] - xyz[b1[:, 0]])
            d = c + image(xyz[b2[:, 1]] - xyz[b2[:, 0]])
            return a, b, c, d

        def volume(a, b, c, d):
            return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))

        e0, e1 = ends(xyz0), ends(xyz1)
        v0, v1 = volume(*e0), volume(*e1)
        flip = np.sign(v0) * np.sign(v1) < 0
        t = (v0[flip] / (v0[flip] - v1[flip]))[:, None]
        a, b, c, d = (
            (1 - t) * p0[flip] + t * p1[flip] for p0, p1 in zip(e0, e1)
        )
        u, w, r = b - a, d - c, a - c
        uu, uw, ww = (u * u).sum(1), (u * w).sum(1), (w * w).sum(1)
        ur, wr = (u * r).sum(1), (w * r).sum(1)
        den = uu * ww - uw**2
        s = (uw * wr - ww * ur) / den
        q = (uu * wr - uw * ur) / den
        gap = np.linalg.norm(r + s[:, None] * u - q[:, None] * w, axis=1)
        hit = (s > 0) & (s < 1) & (q > 0) & (q < 1) & (gap < self.tol)
        return pairs[flip][hit]


class ChainMonitor(hoomd.custom.Action):
    """Per-chain conformational quantities, logged through a hoomd Logger.

    Each quantity named in `quantities` is computed for every chain from
    the current state, at most once per timestep, when a logger asks for
    it. `add_to` registers its mean, standard deviation, minimum and maximum
    over chains (scalar) and its per-chain values (sequence, so GSD only).
    Quantities come from `flowermd.utils.calculations`. The action must be attached to the simulation, e.g. through a
    `hoomd.write.CustomWriter`; `act` does nothing.

    Available quantities:

    - "end_to_end_sq": squared end-to-end distance.
    - "radius_of_gyration_sq": squared radius of gyration.
    - "contour_length": sum of the bond lengths.
    - "bond_length_mean", "bond_length_std", "bond_length_max": statistics
      of each chain's bond lengths.
    - "end_displacement": largest distance either chain end has moved since
      the first evaluation, or since `reset_reference`.

    Parameters
    ----------
    chains : list of numpy.ndarray
        Particle tags of each linear chain in contour order, at least two
        beads each.
    quantities : sequence of str, optional
        Names of the quantities to compute; default all.

    Raises
    ------
    ValueError
        For an unknown quantity or a chain shorter than two beads.
    """

    quantities_available = (
        "end_to_end_sq",
        "radius_of_gyration_sq",
        "contour_length",
        "bond_length_mean",
        "bond_length_std",
        "bond_length_max",
        "end_displacement",
    )

    def __init__(self, chains, quantities=None):
        if quantities is None:
            quantities = self.quantities_available
        unknown = set(quantities) - set(self.quantities_available)
        if unknown:
            raise ValueError(f"Unknown quantities {sorted(unknown)}.")
        if min(len(c) for c in chains) < 2:
            raise ValueError("Every chain needs at least two beads.")
        self.quantities = tuple(quantities)
        self.chains = [np.asarray(c) for c in chains]
        self.n_bonds = np.array([len(c) - 1 for c in self.chains])
        self._ends = np.array([[c[0], c[-1]] for c in self.chains])
        self._reference = None
        self._timestep = None
        self._values = {}

    def act(self, timestep):
        pass

    def reset_reference(self):
        """Measure end displacements from the current positions."""
        self._reference = None
        self._timestep = None

    def values(self, name):
        """Per-chain values of quantity `name` in the current state."""
        if name not in self.quantities:
            raise ValueError(f"{name!r} is not monitored.")
        timestep = self._state._simulation.timestep
        if timestep != self._timestep:
            self._values = self._compute()
            self._timestep = timestep
        return self._values[name]

    def add_to(
        self,
        logger,
        statistics=("mean", "std", "min", "max"),
        per_chain=True,
        namespace="chains",
    ):
        """Register the monitored quantities with `logger`.

        Parameters
        ----------
        logger : hoomd.logging.Logger
        statistics : sequence of str, default ("mean", "std", "min", "max")
            Scalar statistics over chains, logged as (namespace, quantity,
            statistic).
        per_chain : bool, default True
            Also log per-chain values as (namespace, quantity, "values"),
            if the logger accepts sequences.
        namespace : str, default "chains"
        """
        reduce = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}
        sequence = hoomd.logging.LoggerCategories.sequence in logger.categories
        for name in self.quantities:
            for stat in statistics:
                logger[(namespace, name, stat)] = (
                    lambda n=name, f=reduce[stat]: float(f(self.values(n))),
                    "scalar",
                )
            if per_chain and sequence:
                logger[(namespace, name, "values")] = (
                    lambda n=name: self.values(n),
                    "sequence",
                )

    def _compute(self):
        xyz = _unwrapped_positions(self._state)
        box = self._state.box
        args = (xyz, self.chains, (box.Lx, box.Ly, box.Lz))
        wanted = set(self.quantities)
        out = {}
        if "end_to_end_sq" in wanted:
            out["end_to_end_sq"] = calculations.end_to_end_sq(*args)
        if "radius_of_gyration_sq" in wanted:
            out["radius_of_gyration_sq"] = calculations.radius_of_gyration_sq(
                *args
            )
        if "contour_length" in wanted:
            out["contour_length"] = calculations.contour_lengths(*args)
        if wanted & {"bond_length_mean", "bond_length_std", "bond_length_max"}:
            stats = calculations.bond_length_stats(*args)
            for name, value in zip(("mean", "std", "max"), stats):
                out[f"bond_length_{name}"] = value
        if "end_displacement" in wanted:
            ends = xyz[self._ends]
            if self._reference is None:
                self._reference = ends
            out["end_displacement"] = np.linalg.norm(
                ends - self._reference, axis=2
            ).max(1)
        return {k: out[k] for k in self.quantities}
