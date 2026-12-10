import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np
import openmm
from openmm import app, unit

from fetch_inputs import INPUTS, ROOT


NM = unit.nanometer
ENERGY = unit.kilocalorie_per_mole
TEMPERATURES = {"cb7-2": 298.0, "cb7-8": 298.0, "cb7-20": 298.0, "cb7-b2": 298.15}
HOST_HEAVY_ELEMENTS = Counter({"C": 42, "N": 28, "O": 14})
PERIODIC_OFFSETS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T


def load_inputs(system_id):
    folder = ROOT / "inputs" / system_id
    coordinates = app.AmberInpcrdFile(str(folder / "complex.rst7"))
    if coordinates.boxVectors is None:
        raise ValueError(f"{system_id}: coordinates have no periodic box")
    topology = app.AmberPrmtopFile(
        str(folder / "complex.prmtop"), periodicBoxVectors=coordinates.boxVectors
    )
    residues = list(topology.topology.residues())
    solutes = [residue for residue in residues if len(list(residue.atoms())) > 3]
    hosts = [residue for residue in solutes if Counter(
        atom.element.symbol for atom in residue.atoms()
        if atom.element is not None and atom.element.atomic_number > 1
    ) == HOST_HEAVY_ELEMENTS]
    if len(hosts) != 1 or len(solutes) != 2:
        raise ValueError(f"{system_id}: expected one CB7 and one guest, got {[r.name for r in solutes]}")
    host = hosts[0]
    guest = next(residue for residue in solutes if residue is not host)
    return topology, coordinates, host, guest


def heavy_indices(residue):
    return [atom.index for atom in residue.atoms()
            if atom.element is not None and atom.element.atomic_number > 1]


def system_info(topology, coordinates, host, guest, system):
    nonbonded = next(force for force in system.getForces() if isinstance(force, openmm.NonbondedForce))
    charges = np.array([
        nonbonded.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge)
        for index in range(system.getNumParticles())
    ])
    if abs(charges.sum()) > 0.01:
        raise ValueError(f"Non-neutral system, net charge {charges.sum():.5f} e")
    residues = Counter(residue.name for residue in topology.topology.residues())
    volume = abs(np.linalg.det(np.asarray(coordinates.boxVectors.value_in_unit(NM))))
    return {
        "atoms": system.getNumParticles(),
        "residue_counts": dict(residues),
        "host_residue": host.name,
        "guest_residue": guest.name,
        "host_charge_e": float(charges[[atom.index for atom in host.atoms()]].sum()),
        "guest_charge_e": float(charges[[atom.index for atom in guest.atoms()]].sum()),
        "guest_elements": dict(Counter(atom.element.symbol for atom in guest.atoms())),
        "net_charge_e": float(charges.sum()),
        "initial_volume_nm3": float(volume),
        "initial_box_inradius_nm": box_inradius(coordinates.boxVectors.value_in_unit(NM)),
    }


def box_inradius(box):
    box = np.asarray(box, dtype=float)
    heights = abs(np.linalg.det(box)) / np.linalg.norm(np.cross(box[[1, 2, 0]], box[[2, 0, 1]]), axis=1)
    return float(0.5 * heights.min())


def separation_nm(positions, box, host_ids, guest_ids):
    delta = positions[guest_ids].mean(axis=0) - positions[host_ids].mean(axis=0)
    fractional = np.linalg.solve(box.T, delta)
    images = (fractional - np.rint(fractional) + PERIODIC_OFFSETS) @ box
    return float(np.linalg.norm(images, axis=1).min())


def vvvr(temperature, seed):
    step = 0.002
    damping = np.exp(-0.5 * step)
    integrator = openmm.CustomIntegrator(step * unit.picoseconds)
    integrator.setRandomNumberSeed(seed)
    integrator.addGlobalVariable("kT", unit.MOLAR_GAS_CONSTANT_R * temperature * unit.kelvin)
    integrator.addGlobalVariable("decay", damping)
    integrator.addGlobalVariable("noise", np.sqrt(1.0 - damping**2))
    integrator.addPerDofVariable("trial", 0)
    integrator.addUpdateContextState()
    integrator.addComputePerDof("v", "decay*v + noise*sqrt(kT/m)*gaussian")
    integrator.addConstrainVelocities()
    integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
    integrator.addConstrainVelocities()
    integrator.addComputePerDof("x", "x + dt*v")
    integrator.addComputePerDof("trial", "x")
    integrator.addConstrainPositions()
    integrator.addComputePerDof("v", "v + (x-trial)/dt")
    integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
    integrator.addConstrainVelocities()
    integrator.addComputePerDof("v", "decay*v + noise*sqrt(kT/m)*gaussian")
    integrator.addConstrainVelocities()
    return integrator


def make_system(topology, temperature, seed, host_ids, guest_ids, center, spring):
    system = topology.createSystem(
        nonbondedMethod=app.PME, nonbondedCutoff=1.0 * NM,
        ewaldErrorTolerance=0.005, constraints=app.HBonds, rigidWater=True,
    )
    thermostat_temperature = temperature * unit.kelvin
    barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, thermostat_temperature, 25)
    barostat.setRandomNumberSeed(seed + 1)
    system.addForce(barostat)
    if center is not None:
        bias = openmm.CustomCentroidBondForce(2, "0.5*spring*(distance(g1,g2)-center)^2")
        bias.addGlobalParameter("center", center)
        bias.addGlobalParameter("spring", spring)
        host_group = bias.addGroup(host_ids, [1.0] * len(host_ids))
        guest_group = bias.addGroup(guest_ids, [1.0] * len(guest_ids))
        bias.addBond([host_group, guest_group])
        bias.setUsesPeriodicBoundaryConditions(True)
        bias.setForceGroup(1)
        system.addForce(bias)
    return system


def snapshot(simulation, host_ids, guest_ids, bias_center=None, spring=None):
    state = simulation.context.getState(getPositions=True, getEnergy=True)
    box = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(NM))
    positions = state.getPositions(asNumpy=True).value_in_unit(NM)
    distance = separation_nm(positions, box, host_ids, guest_ids)
    radius = box_inradius(box)
    energy = state.getPotentialEnergy().value_in_unit(ENERGY)
    if not np.isfinite([distance, radius, energy]).all() or radius <= 1.0:
        raise ValueError("Invalid coordinates, energy or box for the 1 nm PME cutoff")
    if bias_center is not None:
        observed = simulation.context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
        expected = 0.5 * spring * (distance - bias_center)**2
        if not np.isclose(observed.value_in_unit(unit.kilojoule_per_mole), expected, atol=0.002):
            raise ValueError("OpenMM bias and offline minimum-image coordinate disagree")
    return distance, radius, energy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=INPUTS)
    parser.add_argument("mode", choices=("inspect", "smoke", "md", "umbrella"))
    parser.add_argument("--platform", choices=("CPU", "CUDA", "OpenCL", "Reference"), default="CPU")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--temperature-k", type=float)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--centers-nm", help="Comma-separated umbrella centers in the order to run")
    parser.add_argument("--spring-kj", type=float, default=1500.0)
    parser.add_argument("--equil-steps", type=int, default=25000)
    parser.add_argument("--sample-steps", type=int, default=250000)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--trajectory-stride", type=int, default=500, help="Umbrella DCD interval, 0 to disable")
    parser.add_argument("--start-state", type=Path, help="Optional state XML from the same system")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode != "inspect" and args.out is None:
        parser.error("--out is required for runs")
    if args.stride < 1 or args.seed < 1 or args.threads < 1 or args.spring_kj <= 0 or args.trajectory_stride < 0:
        parser.error("Invalid stride, seed, threads or spring constant")
    centers = [float(value) for value in args.centers_nm.split(",")] if args.centers_nm else []
    if centers and args.mode != "umbrella":
        parser.error("--centers-nm applies only in umbrella mode")
    if args.mode == "umbrella" and (
        len(set(centers)) != len(centers) or not centers or min(centers) < 0
        or not np.isfinite(centers).all() or args.equil_steps < 1 or args.sample_steps < args.stride
        or args.sample_steps % args.stride
    ):
        parser.error("Set distinct nonnegative centers, positive equilibration and a stride dividing sample steps")
    if args.mode == "md" and args.steps < args.stride:
        parser.error("--steps must be at least --stride")

    topology, coordinates, host, guest = load_inputs(args.system)
    host_ids, guest_ids = heavy_indices(host), heavy_indices(guest)
    temperature = args.temperature_k if args.temperature_k is not None else TEMPERATURES[args.system]
    if not np.isfinite(temperature) or temperature <= 0:
        parser.error("Temperature must be finite and positive")
    system = make_system(topology, temperature, args.seed, host_ids, guest_ids,
                         centers[0] if centers else None, args.spring_kj)
    info = system_info(topology, coordinates, host, guest, system)
    if args.mode == "inspect":
        print(json.dumps(info, indent=2))
        return
    if centers and max(centers) >= info["initial_box_inradius_nm"]:
        parser.error("A window center reaches outside the unambiguous spherical volume of the input box")

    args.out.mkdir(parents=True, exist_ok=False)
    properties = {"Threads": str(args.threads)} if args.platform == "CPU" else {}
    integrator = vvvr(temperature, args.seed)
    simulation = app.Simulation(
        topology.topology, system, integrator,
        openmm.Platform.getPlatformByName(args.platform), properties,
    )
    simulation.context.setPositions(coordinates.positions)
    if args.start_state:
        restart = openmm.XmlSerializer.deserialize(args.start_state.read_text())
        simulation.context.setPeriodicBoxVectors(*restart.getPeriodicBoxVectors())
        simulation.context.setPositions(restart.getPositions())
    else:
        simulation.minimizeEnergy(maxIterations=120 if args.mode == "smoke" else 1500)
    simulation.context.setVelocitiesToTemperature(temperature * unit.kelvin, args.seed + 2)
    start_state = simulation.context.getState(getPositions=True)
    topology.topology.setPeriodicBoxVectors(start_state.getPeriodicBoxVectors())
    with (args.out / "start.pdb").open("w") as handle:
        app.PDBFile.writeFile(topology.topology, start_state.getPositions(), handle)
    (args.out / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    started = time.perf_counter()
    with (args.out / "samples.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "center_nm", "r_nm", "box_inradius_nm", "potential_kcal_mol"))
        if args.mode == "umbrella":
            if args.trajectory_stride:
                simulation.reporters.append(
                    app.DCDReporter(str(args.out / "trajectory.dcd"), args.trajectory_stride)
                )
            for index, center in enumerate(centers, start=1):
                simulation.context.setParameter("center", center)
                simulation.step(args.equil_steps)
                for _ in range(0, args.sample_steps, args.stride):
                    simulation.step(args.stride)
                    writer.writerow((simulation.currentStep, center,
                                     *snapshot(simulation, host_ids, guest_ids, center, args.spring_kj)))
                simulation.saveState(str(args.out / f"window-{index:03d}-{center:.4f}.xml"))
                handle.flush()
                print(f"{args.system}: sampled {center:g} nm", flush=True)
        else:
            steps = 100 if args.mode == "smoke" else args.steps
            stride = min(steps, args.stride)
            if args.mode == "md":
                simulation.reporters.append(app.DCDReporter(str(args.out / "trajectory.dcd"), stride))
            for begin in range(0, steps, stride):
                simulation.step(min(stride, steps - begin))
                writer.writerow((simulation.currentStep, "", *snapshot(simulation, host_ids, guest_ids)))
    simulation.saveState(str(args.out / "restart.xml"))
    record = {
        **info, "system": args.system, "mode": args.mode,
        "temperature_k": temperature, "pressure_bar": 1.0, "time_step_ps": 0.002,
        "collision_rate_per_ps": 1.0, "barostat_every_steps": 25, "integrator": "OVRVO (VVVR)",
        "cutoff_nm": 1.0, "ewald_tolerance": 0.005,
        "centers_nm": centers, "spring_kj_mol_nm2": args.spring_kj,
        "steps": simulation.currentStep, "equil_steps_per_window": args.equil_steps if centers else None,
        "sample_steps_per_window": args.sample_steps if centers else None, "stride": args.stride,
        "trajectory_stride": args.trajectory_stride if centers else (args.stride if args.mode == "md" else None),
        "seed": args.seed, "platform": args.platform, "openmm_version": openmm.__version__,
        "dynamics_seconds": round(time.perf_counter() - started, 3),
    }
    (args.out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
