import hoomd
import numpy as np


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
    def __init__(self, sim, scale_factor):
        self.scale_factor = scale_factor
        self.sim = sim

    def act(self, timestep):
        self.sim.adjust_sigma(scale_by=self.scale_factor)


class ShiftEpsilon(hoomd.custom.Action):
    def __init__(self, sim, shift_by):
        self.shift_by = shift_by
        self.sim = sim

    def act(self, timestep):
        self.sim.adjust_epsilon(shift_by=self.shift_by)


class ShiftSigma(hoomd.custom.Action):
    def __init__(self, sim, shift_by):
        self.shift_by = shift_by
        self.sim = sim

    def act(self, timestep):
        self.sim.adjust_sigma(shift_by=self.shift_by)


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

    def __init__(self, check_crossings=True, cutoff=1.5, tol=0.1):
        self.check_crossings = check_crossings
        self.cutoff = cutoff
        self.tol = tol
        self.crossings = []
        self.max_move = 0.0
        self.max_bond = 0.0
        self._prev = None
        self._bonds = None

    def _unwrapped(self):
        with self._state.cpu_local_snapshot as snap:
            order = snap.particles.rtag[: self._state.N_particles]
            xyz = np.array(snap.particles.position[order], dtype=float)
            image = np.array(snap.particles.image[order])
        box = self._state.box
        return xyz + image * np.array([box.Lx, box.Ly, box.Lz])

    def act(self, timestep):
        xyz = self._unwrapped()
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
