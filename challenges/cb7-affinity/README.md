# CB7 affinity and KOMBI escape

**Question:** Can adaptive bias drive each guest out of an independently relaxed CB7 cavity? The benchmark also has experimental affinities for a separate equilibrium calculation. Times under adaptive bias are not rates or affinity estimates.

| Guest | Archived formal charge | Experimental ΔG° (kcal/mol) | Portal-directed KOMBI |
| --- | ---: | ---: | --- |
| Dopamine (`cb7-2`) | +1 | −6.31 ± 0.05 | Escape at 29.06 ps, 70 kcal/mol cap |
| p-Phenylenediamine (`cb7-8`) | +1 | −8.60 ± 0.06 | Escape at 28.36 ps, 70 kcal/mol cap |
| p-Xylylenediamine (`cb7-20`) | +2 | −12.62 ± 0.06 | Still in contact at 48 ps with a 70 kcal/mol cap. Escape at 18.12 ps in a separate 100 kcal/mol run. |
| Peter's B2 control (`cb7-b2`) | 0 | −13.4 ± 0.1 | Escape at 26.78 ps, 70 kcal/mol cap |

The aromatic guests were measured at 298 K in 50 mM acetate buffer in D₂O at reported pH 4.74. The archived model instead has 1,500 TIP3P waters and neutralising chlorides only. B2 was measured in water at 298.15 K. Its archived model has 1,445 TIP3P waters and different CB7 partial charges. Use it as a separate control, not as a fourth guest under an identical host Hamiltonian. Sources: [Set 2 experimental table](https://pmc.ncbi.nlm.nih.gov/articles/PMC5544526/), [B2 measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC3065999/) and [Peter and Rik's simulation setup](https://arxiv.org/abs/2507.04052).

## Download and run

- [Equilibrated bound restart package](reference/cb7_bound_restarts_20261208.tgz): state XML with positions, velocities and periodic box, matching unbiased system XML, topology view and 50 ps preparation records for all four systems. The `start.pdb` in those folders is the minimised structure before NPT. Use `restart.xml` as the bound starting point.
- [KOMBI summary](reference/kombi_summary_20261208.csv) and [run records](reference/cb7_kombi_traces_20261208.tgz): full scalar traces, fit updates and per-run validation for all 13 attempts. Full-solvent DCD trajectories are retained by the workshop organisers.
- [Input provenance and checksums](reference/sources.json): pinned URLs for [MobleyLab Set 2](https://github.com/MobleyLab/benchmarksets/tree/5233e0a1529b3c3ba9adf8c245de2b658e5fbf40/input_files/cb7-set2/prmtop-rst7) and the [OpenMMTools B2 control](https://github.com/choderalab/openmmtools/tree/f6fe77ad09a1122ffe87e29e5b76a4c2761b5be2/openmmtools/data/cb7-b2). `fetch_inputs.py` fetches the original AMBER topology and coordinates.

From this challenge directory in an isolated Python 3.11 environment:

```sh
python -m pip install -r requirements.txt
python fetch_inputs.py
mkdir -p outputs/reference-bound
tar -xzf reference/cb7_bound_restarts_20261208.tgz -C outputs/reference-bound
python run_kombi.py cb7-2 --equil outputs/reference-bound/equil-cb7-2 --core method_sources/kombi_7451e125/rkhs_dham_1d.py --coordinate portal --bias-shape monotone --maximum-bias-kcal 70 --platform CUDA --out outputs/dopamine-kombi-repeat
```

Use `--platform CPU` when CUDA is unavailable. Change the system ID and the corresponding restart folder for the other guests. A fresh `run_md.py cb7-2 md --steps 25000 --stride 250 --platform CUDA --out outputs/equil-fresh-cb7-2` regenerates a candidate bound state independently. The runner will refuse a start that fails its local stability checks. For an equilibrium analysis, `run_md.py` also supplies radial umbrella windows and `analyse_affinity.py` applies MBAR and the 1 M standard-state correction. No molecular affinity was estimated from the escape runs.

## Protocol and validation

Preparation used unbiased NPT at 1 bar with VVVR at a 2 fs step, a 1 ps⁻¹ collision rate, PME at 1.0 nm with tolerance 0.005, rigid water and bonds to hydrogen constrained. The two final 5 ps blocks had mean densities within 2% in each system. No guest exceeded 0.121 nm centre separation during the final 10 ps. All four portable XML restarts reloaded with the expected atom counts, finite CPU energies and matching SHA-256 values. This is a local stationarity check, not evidence of converged water exchange or equilibrium binding.

KOMBI fits bias increments every 2 ps using the pinned [RKHS-DHAM and MFPT core](method_sources/kombi_7451e125/rkhs_dham_1d.py). The reported escape criterion requires separation above 1.00 nm with a minimum host–guest heavy-atom distance above 0.35 nm for 20 consecutive frames sampled every 0.02 ps. Both 28 kcal/mol radial variants failed to meet that criterion within 48 ps. The stronger portal variant changes both the coordinate and the bias cap. The p-xylylenediamine repeat changed the cap and allowed up to 96 ps, so it is not a matched-budget comparison.

OpenMM 8.1.2 CUDA reported a shutdown crash after the records and trajectories had been written. The saved traces, stop steps, restart hashes and DCD records were independently checked. The results are single-seed demonstrations of forced escape. Do not interpret the apparent order of escape as an experimental affinity or off-rate ranking.
