import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pymbar import MBAR, timeseries

from fetch_inputs import ROOT


K_B_KCAL = 0.00198720425864083
STANDARD_VOLUME_NM3 = 1e24 / 6.02214076e23


def volume(low, high):
    return (4.0 * np.pi / 3.0) * (high**3 - low**3)


def effective_size(weights):
    return float(weights.sum()**2 / np.square(weights).sum()) if np.any(weights) else 0.0


def reweight(radius_by_window, centers, spring_kj, temperature_k):
    counts = np.array([len(radius) for radius in radius_by_window] + [0])
    radii = np.concatenate(radius_by_window)
    scale = 0.5 * spring_kj / (4.184 * K_B_KCAL * temperature_k)
    bias_u = scale * np.square(radii[None, :] - np.asarray(centers)[:, None])
    estimator = MBAR(np.vstack([bias_u, np.zeros(radii.size)]), counts, solver_protocol="robust")
    overlap = estimator.compute_overlap()["matrix"][:-1, :-1]
    weights = estimator.weights()[:, -1]
    return radii, weights, overlap


def association(radii, weights, bound, bulk_low, bulk_high, temperature):
    near = radii < bound
    far = (radii >= bulk_low) & (radii < bulk_high)
    bound_weight = weights[near].sum()
    bulk_weight = weights[far].sum()
    if min(bound_weight, bulk_weight) <= 0:
        raise ValueError("Both the bound region and the reference shell need nonzero sampled weight")
    concentration_standardized = bound_weight / bulk_weight * volume(bulk_low, bulk_high) / STANDARD_VOLUME_NM3
    delta_g = float(-K_B_KCAL * temperature * np.log(concentration_standardized))
    shell_mid = np.cbrt(0.5 * (bulk_low**3 + bulk_high**3))
    bulk_inner = weights[far & (radii < shell_mid)].sum()
    bulk_outer = weights[far & (radii >= shell_mid)].sum()
    return {
        "delta_g_kcal_mol": delta_g,
        "bound_ess": effective_size(weights[near]),
        "bulk_ess": effective_size(weights[far]),
        "bulk_outer_inner_density_ratio": float(bulk_outer / bulk_inner) if bulk_inner > 0 else None,
        "bound_probability": float(bound_weight),
        "bulk_probability": float(bulk_weight),
    }


def load_windows(run):
    record = json.loads((run / "run.json").read_text())
    if record["mode"] != "umbrella":
        raise ValueError("Expected an umbrella run, not an unbiased trajectory or smoke test")
    centers = sorted(record["centers_nm"])
    samples = {center: [] for center in centers}
    radii_limit = []
    with (run / "samples.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            samples[float(row["center_nm"])].append(float(row["r_nm"]))
            radii_limit.append(float(row["box_inradius_nm"]))
    if any(len(samples[center]) < 20 for center in centers) or len(centers) < 3:
        raise ValueError("Insufficient samples or umbrella windows for affinity analysis")
    thin = []
    for center in centers:
        radii = np.asarray(samples[center])
        if not np.isfinite(radii).all() or np.std(radii) < 1e-8:
            raise ValueError(f"Invalid or constant reaction coordinate for window {center:g} nm")
        indices = timeseries.subsample_correlated_data(radii)
        thin.append(radii[indices])
    if min(map(len, thin)) < 5:
        raise ValueError("At least one window has fewer than five decorrelated radial samples")
    return record, centers, thin, min(radii_limit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--bound-nm", type=float, default=0.45)
    parser.add_argument("--bulk-low-nm", type=float, default=1.40)
    parser.add_argument("--bulk-high-nm", type=float, default=1.60)
    args = parser.parse_args()
    if not 0 < args.bound_nm < args.bulk_low_nm < args.bulk_high_nm:
        parser.error("Expected 0 < bound < bulk-low < bulk-high")
    record, centers, windows, radius_limit = load_windows(args.run)
    if args.bulk_high_nm >= radius_limit:
        raise ValueError(f"Bulk shell exceeds the minimum spherical box limit of {radius_limit:.3f} nm")
    if centers[-1] < args.bulk_high_nm or centers[0] >= args.bound_nm:
        raise ValueError("Umbrella centers must span the bound region and the full bulk shell")

    radii, weights, overlap = reweight(
        windows, centers, record["spring_kj_mol_nm2"], record["temperature_k"]
    )
    result = association(radii, weights, args.bound_nm, args.bulk_low_nm, args.bulk_high_nm,
                         record["temperature_k"])
    min_overlap = float(np.minimum(np.diag(overlap, 1), np.diag(overlap, -1)).min())
    with (ROOT / "experimental.csv").open(newline="") as handle:
        experiment = next(row for row in csv.DictReader(handle) if row["system"] == record["system"])
    delta_g_exp = float(experiment["delta_g_kcal_mol"])
    warnings = ["Check independent replicas, both portal/pose populations, and bulk-shell stability before interpreting."]
    if min_overlap < 0.03:
        warnings.append("Weak neighboring umbrella overlap (<0.03 in at least one direction).")
    if min(result["bound_ess"], result["bulk_ess"]) < 30:
        warnings.append("Low effective sample size in at least one integration region.")
    density_ratio = result["bulk_outer_inner_density_ratio"]
    if density_ratio is None or not 0.5 < density_ratio < 2.0:
        warnings.append("Reference shell is not demonstrably flat after removing the radial Jacobian.")
    if abs(record["temperature_k"] - float(experiment["temperature_k"])) > 0.25:
        warnings.append("Simulation and experimental temperatures differ.")

    edges = np.linspace(0, args.bulk_high_nm, 41)
    mass = np.histogram(radii, bins=edges, weights=weights)[0]
    ref_density = result["bulk_probability"] / volume(args.bulk_low_nm, args.bulk_high_nm)
    with (args.run / "radial_pmf.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("r_low_nm", "r_high_nm", "radial_pmf_kcal_mol"))
        for low, high, weight in zip(edges[:-1], edges[1:], mass, strict=True):
            density = weight / volume(low, high)
            pmf = -K_B_KCAL * record["temperature_k"] * np.log(density / ref_density) if density > 0 else ""
            writer.writerow((low, high, pmf))
    np.savetxt(args.run / "window_overlap.csv", overlap, delimiter=",")
    output = {
        **result, "status": "provisional_single_run", "system": record["system"],
        "temperature_k": record["temperature_k"], "experimental_delta_g_kcal_mol": delta_g_exp,
        "simulation_minus_experiment_kcal_mol": result["delta_g_kcal_mol"] - delta_g_exp,
        "minimum_neighbor_overlap": min_overlap,
        "decorrelated_counts": dict(zip(centers, map(len, windows), strict=True)),
        "bound_nm": args.bound_nm, "bulk_shell_nm": [args.bulk_low_nm, args.bulk_high_nm],
        "min_box_inradius_nm": radius_limit, "warnings": warnings,
    }
    (args.run / "affinity.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
