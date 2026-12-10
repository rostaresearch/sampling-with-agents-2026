import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import openmm
from openmm import app, unit
from scipy.optimize import minimize

from fetch_inputs import INPUTS
from run_md import ENERGY, NM, TEMPERATURES, box_inradius, heavy_indices, load_inputs, make_system, vvvr


CORE_REVISION = "7451e125d2a3e72b660664d2829c4274f81be0ee"
BIAS_GRID = np.linspace(0, 2.5, 1001)
LAG_SAMPLES = 5
SAMPLE_STEPS = 10
STEP_PS = 0.002
BOUND_NM = 0.45
ESCAPE_NM = 1.00
CONTACT_NM = 0.35
ESCAPE_DWELL_SAMPLES = 20


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_core(path):
    spec = importlib.util.spec_from_file_location("kombi_core", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load KOMBI core: {path}")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def min_image(delta, box):
    lengths = np.diag(box)
    return delta - lengths * np.rint(delta / lengths)


def portal_groups(topology, host, restart):
    positions = restart.getPositions(asNumpy=True).value_in_unit(NM)
    oxygen = {atom.index for atom in host.atoms() if atom.element.symbol == "O"}
    axes = {}
    for first, second in topology.topology.bonds():
        if second.index in oxygen:
            first, second = second, first
        if first.index in oxygen and second.element.symbol == "C":
            vector = positions[first.index] - positions[second.index]
            axes[first.index] = vector / np.linalg.norm(vector)
    if set(axes) != oxygen:
        raise ValueError("Could not determine each CB7 carbonyl direction")
    vectors = np.asarray(list(axes.values()))
    axis = np.linalg.svd(vectors, full_matrices=False)[2][0]
    positive = [index for index, vector in axes.items() if np.dot(vector, axis) > 0]
    negative = [index for index in axes if index not in positive]
    if len(positive) != 7 or len(negative) != 7:
        raise ValueError("The CB7 portals do not each contain seven carbonyl oxygens")
    return positive, negative


def measure(context, host_ids, guest_ids, water_ids, mass, portals):
    state = context.getState(getPositions=True, getEnergy=True)
    box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(NM))
    if not np.allclose(box, np.diag(np.diag(box)), atol=1e-7):
        raise ValueError("KOMBI distance/contact calculation expects an orthorhombic box")
    positions = state.getPositions(asNumpy=True).value_in_unit(NM)
    host, guest = positions[host_ids], positions[guest_ids]
    center = host.mean(axis=0)
    radius = float(np.linalg.norm(min_image(guest.mean(axis=0) - center, box)))
    contact = float(np.linalg.norm(min_image(guest[:, None] - host[None, :], box), axis=-1).min())
    cavity_waters = int(np.sum(np.linalg.norm(min_image(positions[water_ids] - center, box), axis=-1) < 0.35))
    density = mass * 0.00166053906660 / abs(np.linalg.det(box))
    energy = state.getPotentialEnergy().value_in_unit(ENERGY)
    if not np.isfinite([radius, contact, density, energy]).all() or box_inradius(box) <= 1.0:
        raise ValueError("Invalid coordinates, energy or box size")
    coordinate = radius
    if portals:
        plus, minus = (positions[indices].mean(axis=0) for indices in portals)
        guest_center = guest.mean(axis=0)
        squared_minus = np.square(min_image(guest_center - minus, box)).sum()
        squared_plus = np.square(min_image(guest_center - plus, box)).sum()
        coordinate = abs(float(squared_minus - squared_plus)) / (2 * np.linalg.norm(min_image(plus - minus, box)))
    return radius, contact, cavity_waters, float(density), float(energy), coordinate


def audit_equilibration(directory, system_id, coordinates, mass):
    record = json.loads((directory / "run.json").read_text())
    if record["system"] != system_id or record["mode"] != "md" or record["centers_nm"]:
        raise ValueError("Expected matching unbiased NPT MD")
    if record["steps"] * STEP_PS < 19.99:
        raise ValueError("Need at least 20 ps of unbiased NPT preparation")
    if abs(record["temperature_k"] - TEMPERATURES[system_id]) > 0.01:
        raise ValueError("Equilibration temperature differs from the KOMBI run")
    with (directory / "samples.csv").open(newline="") as source:
        samples = np.array([[float(row["step"]), float(row["r_nm"]), float(row["box_inradius_nm"])]
                            for row in csv.DictReader(source)])
    final_step = record["steps"]
    older = samples[(samples[:, 0] > final_step - 5000) & (samples[:, 0] <= final_step - 2500)]
    newer = samples[samples[:, 0] > final_step - 2500]
    if min(len(older), len(newer)) < 8 or not np.isfinite(samples).all():
        raise ValueError("Need finite samples in both final 5 ps blocks")
    initial_box = np.asarray(coordinates.boxVectors.value_in_unit(NM))
    volume_factor = abs(np.linalg.det(initial_box)) / box_inradius(initial_box)**3
    densities = [float(np.mean(mass * 0.00166053906660 / (volume_factor * block[:, 2]**3)))
                 for block in (older, newer)]
    means = [float(block[:, 1].mean()) for block in (older, newer)]
    maximum_r = float(max(older[:, 1].max(), newer[:, 1].max()))
    result = {
        "preparation_ps": final_step * STEP_PS, "blocks_ps": [5, 5],
        "mean_density_g_ml": densities, "mean_distance_nm": means,
        "max_distance_in_final_10_ps_nm": maximum_r,
        "restart_sha256": sha256(directory / "restart.xml"),
    }
    if (maximum_r >= BOUND_NM or abs(means[1] - means[0]) > 0.08
            or abs(densities[1] - densities[0]) / densities[1] > 0.02
            or not 0.90 <= densities[1] <= 1.12):
        raise ValueError(f"Bound-state or density stability check failed: {result}")
    return result


class KombiFrontier:
    def __init__(self, core, temperature, seed, cap, shape):
        self.core = core
        self.beta = 1 / (0.00198720425864083 * temperature)
        self.rng = np.random.default_rng(seed)
        self.cap = cap
        self.shape = shape
        self.theta = []
        self.history = []

    def bias(self, radii, increments=None):
        increments = self.theta if increments is None else increments
        return sum((self.core.bias_eval(item, radii) for item in increments),
                   np.zeros_like(radii, dtype=float))

    def fit(self, values):
        old_theta = tuple(self.theta)
        self.history.append((np.asarray(values), old_theta))
        observed = np.concatenate([segment for segment, _ in self.history])
        spacing = float(np.clip(np.ptp(observed) / 8, 0.006, 0.025)) if self.shape == "monotone" else 0.025
        grid = np.arange(0, max(float(observed.max()) + 2 * spacing, 6 * spacing), spacing)
        occupancy = np.bincount(np.digitize(observed, (grid[:-1] + grid[1:]) * 0.5), minlength=len(grid))
        active = np.flatnonzero(occupancy >= 3)
        if len(active) < 3:
            return {"skipped": "fewer than three occupied anchors"}
        counts = [self.core.soft_counts(s[:-LAG_SAMPLES], s[LAG_SAMPLES:], grid, 0.6 * spacing)[np.ix_(active, active)]
                  for s, _ in self.history]
        anchors = grid[active]
        old_bias = self.bias(anchors)
        transition = self.core.dham_combine(counts, [self.bias(anchors, old) for _, old in self.history],
                                            beta=self.beta)
        source = int(np.argmin(abs(anchors - np.median(self.history[0][0]))))
        frontier = max(self.core.reachable_from(transition, source, tol=1e-8))
        if frontier <= source:
            return {"skipped": "no supported outward target", "source_nm": float(anchors[source])}

        bound = 3.0
        count = 3
        highest = float(anchors[frontier])
        if self.shape == "monotone":
            bounds = [(0.0, 6.0)] * count + [(0.0, 0.0)] * count + [(0.15, 0.26), (0.26, 0.44), (0.44, 0.72)]
            zero = np.r_[np.zeros(count), np.zeros(count), [0.20, 0.35, 0.55]]
            guesses = [zero, np.r_[np.repeat(3., count), np.zeros(count), [0.20, 0.35, 0.55]]]
        else:
            bounds = [(-bound, bound)] * count + [(0.0, highest)] * count + [(0.035, 0.18)] * count
            zero = np.r_[np.zeros(count), np.linspace(0, highest, count), np.repeat(0.07, count)]
            guesses = [zero, np.r_[np.array([2.0, 0.7, -0.7]),
                                   np.array([anchors[source], 0.0, highest]), np.repeat(0.07, count)],
                       np.r_[self.rng.uniform(-1., 1., count), self.rng.uniform(0, highest, count),
                             np.repeat(0.09, count)]]
        lag_ps = LAG_SAMPLES * SAMPLE_STEPS * STEP_PS

        def loss(theta):
            total = old_bias + self.core.bias_eval(theta, anchors)
            matrix = self.core.reweight(transition, total, beta=self.beta)
            passage = self.core.mfpt_to(matrix, frontier, lag_ps)[source]
            return float(np.log(passage)) if np.isfinite(passage) and passage > 0 else 100.0

        best = zero
        best_loss = loss(zero)
        for guess in guesses:
            result = minimize(loss, guess, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": 45, "ftol": 1e-8, "maxls": 15})
            if np.isfinite(result.fun) and result.fun < best_loss:
                best, best_loss = result.x.copy(), float(result.fun)
        scale = 1.0
        old_profile = self.bias(BIAS_GRID)
        candidate = self.core.bias_eval(best, BIAS_GRID)
        while np.ptp(old_profile + scale * candidate) > self.cap and scale > 1e-6:
            scale *= 0.5
        best = best.copy()
        best[:count] *= scale
        final_loss = loss(best)
        if final_loss < loss(zero) - 1e-5:
            self.theta.append(best)
        return {
            "source_nm": float(anchors[source]), "frontier_nm": highest,
            "anchors": len(anchors), "increment_kcal_mol_nm": best.reshape(3, -1).T.tolist(),
            "accepted": bool(final_loss < loss(zero) - 1e-5),
            "model_passage_before_ps": float(np.exp(loss(zero))),
            "model_passage_after_ps": float(np.exp(final_loss)),
            "bias_range_kcal_mol": float(np.ptp(self.bias(BIAS_GRID))),
        }


def stage(args):
    started = time.perf_counter()
    topology, coordinates, host, guest = load_inputs(args.system)
    host_ids, guest_ids = heavy_indices(host), heavy_indices(guest)
    water_ids = [atom.index for atom in topology.topology.atoms()
                 if atom.residue.name == "HOH" and atom.element.symbol == "O"]
    temperature = TEMPERATURES[args.system]
    system = make_system(topology, temperature, args.seed, host_ids, guest_ids, None, 1)
    mass = sum(system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles()))
    audit = audit_equilibration(args.equil, args.system, coordinates, mass)
    core = load_core(args.core)
    controller = KombiFrontier(core, temperature, args.seed, args.maximum_bias_kcal, args.bias_shape)
    restart_path = args.equil / "restart.xml"
    restart = openmm.XmlSerializer.deserialize(restart_path.read_text())
    portals = portal_groups(topology, host, restart) if args.coordinate == "portal" else None
    if portals:
        bias = openmm.CustomCentroidBondForce(
            3, "profile(abs(z)); z=(distance(g3,g2)^2-distance(g3,g1)^2)/(2*distance(g1,g2))"
        )
        group_atoms = [*portals, guest_ids]
    else:
        bias = openmm.CustomCentroidBondForce(2, "profile(distance(g1,g2))")
        group_atoms = [host_ids, guest_ids]
    table = openmm.Continuous1DFunction(np.zeros(len(BIAS_GRID)), float(BIAS_GRID[0]), float(BIAS_GRID[-1]))
    bias.addTabulatedFunction("profile", table)
    bias.addBond([bias.addGroup(indices, [1.] * len(indices)) for indices in group_atoms])
    bias.setUsesPeriodicBoundaryConditions(True)
    bias.setForceGroup(1)
    system.addForce(bias)
    properties = {"Threads": str(args.threads)} if args.platform == "CPU" else {"Precision": "mixed"}
    simulation = app.Simulation(topology.topology, system, vvvr(temperature, args.seed),
                                openmm.Platform.getPlatformByName(args.platform), properties)
    simulation.context.setPeriodicBoxVectors(*restart.getPeriodicBoxVectors())
    simulation.context.setPositions(restart.getPositions())
    simulation.context.setVelocities(restart.getVelocities())
    state_zero = measure(simulation.context, host_ids, guest_ids, water_ids, mass, portals)
    if state_zero[0] >= BOUND_NM or state_zero[1] > CONTACT_NM:
        raise ValueError(f"Restart is not a bound host–guest geometry: {state_zero}")
    args.out.mkdir(parents=True, exist_ok=False)
    topology.topology.setPeriodicBoxVectors(restart.getPeriodicBoxVectors())
    with (args.out / "bound-start.pdb").open("w") as handle:
        app.PDBFile.writeFile(topology.topology, restart.getPositions(), handle)
    (args.out / "bound-start.xml").write_bytes(restart_path.read_bytes())
    (args.out / "bound-system.xml").write_bytes((args.equil / "system.xml").read_bytes())
    (args.out / "equilibration-check.json").write_text(json.dumps(audit, indent=2) + "\n")
    simulation.reporters.append(app.DCDReporter(str(args.out / "escape.dcd"), 50))
    max_r = state_zero[0]
    hits = 0
    first_hit = None
    escape_step = None
    profile_kcal = np.zeros(len(BIAS_GRID))
    with (args.out / "trace.csv").open("w", newline="") as trace, (args.out / "updates.jsonl").open("w") as journal:
        writer = csv.writer(trace)
        writer.writerow(("step", "window", "time_ps", "separation_nm", "min_contact_nm",
                         "cavity_waters", "density_g_ml", "potential_kcal_mol", "bias_coordinate_nm", "bias_kcal_mol"))
        writer.writerow((0, 0, 0., *state_zero, 0.))
        for window in range(args.windows):
            segment = []
            for _ in range(args.steps_per_window // SAMPLE_STEPS):
                simulation.step(SAMPLE_STEPS)
                values = measure(simulation.context, host_ids, guest_ids, water_ids, mass, portals)
                radius, contact = values[:2]
                coordinate = values[-1]
                bias_energy = simulation.context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
                bias_energy = bias_energy.value_in_unit(ENERGY)
                predicted_bias = float(np.interp(coordinate, BIAS_GRID, profile_kcal))
                if abs(predicted_bias - bias_energy) > 0.02:
                    raise ValueError("Tabulated bias and measured collective variable disagree")
                max_r = max(max_r, radius)
                step = simulation.currentStep
                writer.writerow((step, window, step * STEP_PS, *values, bias_energy))
                segment.append(coordinate)
                if radius > ESCAPE_NM and contact > CONTACT_NM:
                    hits += 1
                    if first_hit is None:
                        first_hit = step
                    if hits >= ESCAPE_DWELL_SAMPLES:
                        escape_step = step
                        break
                else:
                    hits = 0
            trace.flush()
            if escape_step is not None:
                break
            event = {"window": window, "step": simulation.currentStep, **controller.fit(segment)}
            journal.write(json.dumps(event) + "\n")
            journal.flush()
            profile_kcal = controller.bias(BIAS_GRID)
            table.setFunctionParameters(profile_kcal * 4.184, float(BIAS_GRID[0]), float(BIAS_GRID[-1]))
            bias.updateParametersInContext(simulation.context)
            print(f"{args.system} window {window}: max r {max_r:.3f} nm, {event}", flush=True)
    simulation.saveState(str(args.out / "end.xml"))
    final_state = simulation.context.getState(getPositions=True, enforcePeriodicBox=True)
    topology.topology.setPeriodicBoxVectors(final_state.getPeriodicBoxVectors())
    with (args.out / "end.pdb").open("w") as handle:
        app.PDBFile.writeFile(topology.topology, final_state.getPositions(), handle)
    result = {
        "system": args.system, "escaped": escape_step is not None, "seed": args.seed,
        "first_geometric_hit_ps": None if first_hit is None else first_hit * STEP_PS,
        "confirmed_escape_ps": None if escape_step is None else escape_step * STEP_PS,
        "maximum_separation_nm": max_r, "executed_steps": simulation.currentStep,
        "budget_steps": args.windows * args.steps_per_window, "temperature_k": temperature,
        "maximum_bias_kcal_mol": args.maximum_bias_kcal, "accepted_kombi_updates": len(controller.theta),
        "bias_shape": args.bias_shape, "bias_coordinate": args.coordinate, "portal_groups": portals,
        "criterion": {"separation_nm": ESCAPE_NM, "min_contact_nm": CONTACT_NM,
                      "consecutive_observations": ESCAPE_DWELL_SAMPLES, "observation_ps": SAMPLE_STEPS * STEP_PS},
        "platform": args.platform, "openmm_version": openmm.__version__,
        "elapsed_s": time.perf_counter() - started, "reference_core_revision": CORE_REVISION,
        "core_sha256": sha256(args.core), "equilibration": audit,
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=INPUTS)
    parser.add_argument("--equil", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--platform", choices=("CPU", "CUDA"), default="CPU")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--steps-per-window", type=int, default=1000)
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--maximum-bias-kcal", type=float, default=28.0)
    parser.add_argument("--bias-shape", choices=("signed", "monotone"), default="monotone")
    parser.add_argument("--coordinate", choices=("distance", "portal"), default="distance")
    args = parser.parse_args()
    if (args.steps_per_window % SAMPLE_STEPS or args.steps_per_window < 200
            or args.windows < 1 or args.threads < 1 or args.seed < 1
            or not np.isfinite(args.maximum_bias_kcal) or args.maximum_bias_kcal <= 0):
        parser.error("Use positive settings and window lengths of at least 200 steps divisible by 10")
    stage(args)


if __name__ == "__main__":
    main()
