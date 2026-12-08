# ASM QM/MM string: ATP hydrolysis in the Zika virus NS3 helicase

Preparation owner: Adrián García-Martínez (Universitat de València). Scientific lead/reviewer: Iñaki Tuñón (to confirm).

All material lives in the public repository [adrian55garcia/ASM-tutorial-amber24](https://github.com/adrian55garcia/ASM-tutorial-amber24), pinned here at commit [`76e0f59`](https://github.com/adrian55garcia/ASM-tutorial-amber24/tree/76e0f5907a28b89113ff38ecbc2103e6b6821db2). It is a complete, worked Adaptive String Method (ASM) calculation with Amber 24: inputs, the full string output, the umbrella-sampling data of all 90 windows, the WHAM PMF and a step-by-step [tutorial](https://github.com/adrian55garcia/ASM-tutorial-amber24/blob/76e0f5907a28b89113ff38ecbc2103e6b6821db2/TUTORIAL.md). Nothing is copied into this repository (the checkout is ~0.8 GB).

## Scientific question and observable

What is the mechanism and free-energy barrier of ATP hydrolysis in the active site of ZIKV NS3 helicase with ssRNA bound, and how much of that answer can be trusted from a string calculation in 7 collective variables?

Methodological questions this example illuminates:

- Given a converged string and its umbrella-sampling windows, how robust is the PMF along the path CV `s` to the integration method (WHAM vs on-the-fly umbrella integration), the bin width and the amount/blocks of data?
- Can an agent read the CV values along the path and recover the mechanism (dissociative Pγ–Oβγ cleavage, metaphosphate, water attack, proton relay through Glu286) without being told?
- Is a path found in a hand-chosen CV space a good reaction coordinate? The 90 window data sets are a natural input for committor-style or ML reaction-coordinate diagnostics.

Observable: the PMF along `s` (kcal/mol), the stationary points R, TS1, INT, TS2, P, and the activation free energy ΔG‡ and reaction free energy ΔG.

## System and assumptions

- ZIKV NS3h + 9-nt ssRNA + ATP·Mg²⁺ (AlphaFold3 ternary model), 88 448 atoms, solvated, ff14SB + OL3 + TIP3P.
- QM region: ATP, Mg²⁺ + 3 waters, nucleophilic water, side chains of Lys200, Thr201, Glu286, Arg459, Arg462 (125 atoms + 5 link atoms), DFTB3 (3OB-OPhyd parameters). Transferred protons carry deuterium mass.
- NVT, 300 K, 1 fs time step, Amber 24 sander (`asm = 1`).
- String: 7 CVs (distances Glu286 OE1–H, Ow–H, Ow–Pγ, Pγ–O3B, Mg–O3G, H–O3G, and the signed Pγ out-of-plane distance), 90 nodes, fixed ends at reactant and product from 50 ps DFTB3/MM MD. 26.1 ps string optimisation + 71.9 ps umbrella sampling per node (≈ 9 ns DFTB3/MM in total).
- Units: `s` in amu<sup>1/2</sup> Å (mass-weighted CVs), distances in Å, energies in kcal/mol.
- Fixed: the published simulation data. Free to change: analysis choices (integration method, binning, blocks, error estimation, reaction-coordinate diagnostics).

## Starting material

See [files.csv](files.csv). Everything listed is public (scripts MIT; data, figures and text CC BY 4.0) and ready. The heaviest extras (string-stage CV samples, full-system node structures, replica outputs; ≈ 0.4 GB) are in the GitHub Release of the source repository and are optional for the baseline.

## Smallest runnable baseline

Needs Python ≥ 3.8 with numpy and matplotlib, and gfortran. No Amber licence is needed for the analysis.

```sh
git clone https://github.com/adrian55garcia/ASM-tutorial-amber24.git   # ~0.8 GB
cd ASM-tutorial-amber24
git checkout 76e0f5907a28b89113ff38ecbc2103e6b6821db2
pip install -r requirements.txt
gfortran -O2 -o scripts/wham.exe scripts/wham.f90
python scripts/prepare_wham.py              # wham/<node>.dat from results/<node>_final.dat.gz
(cd wham && ../scripts/wham.exe > PMF.new)  # compare with the reference wham/PMF
bash scripts/make_all_figures.sh            # optional: regenerates figures/*.png
```

The WHAM step takes ~15 s on one CPU core. Keep outputs outside the reference files (e.g. `PMF.new`, or a local `outputs/` folder).

Rerunning the QM/MM string itself is **not** a workshop task: it took ~2.9 days on 90 cores (one sander replica per core, ~2.5 s/step). Section 3 of the tutorial and `setup/` contain all inputs needed to do it with Amber 24 elsewhere.

## Validation

- Reference: `wham/PMF` in the source repository. ΔG‡ = 11.2 kcal/mol (TS1, s = 4.32), INT 4.0, TS2 6.2, ΔG = −1.2 kcal/mol (DFTB3/MM).
- Consistency: WHAM on each half of the data (`wham/half1`, `wham/half2`) agrees with the full PMF to ~0.2 kcal/mol rms. Neighbouring windows overlap all along `s` (`scripts/plot_sampling.py`).
- Known trap: the on-the-fly umbrella-integration PMF written by ASM disagrees with WHAM (TS1 13.3 vs 11.2 kcal/mol; product +4.5 vs −1.2), and jumps by 1.7 kcal/mol after s ≈ 6 between 64 and 66 ps because of a single bin. A plausible-looking but wrong answer is to report the on-the-fly profile as the result. Explaining or fixing this disagreement is a good agent task.
- Level of theory: DFTB3/MM is not the final answer. In the source paper, a B3LYP-D3/6-31G\*/MM string started from this path gives 13.6 ± 0.7 kcal/mol (experiment for RNA-stimulated hydrolysis: 16.9 kcal/mol). Do not compare the DFTB3 barrier with experiment directly.

## Agent task

Pick one, with the shared baseline above as the starting point:

1. **Reproduce and stress-test the PMF.** Rerun WHAM; then vary bin width, discard equilibration, do block analysis or bootstrap, and report ΔG‡ and ΔG with uncertainties. Compare with umbrella integration (e.g. Kästner–Thiel) implemented independently from the same `<node>_final.dat.gz` data, and explain the disagreement with the on-the-fly ASM profile.
2. **Mechanism from data.** From `results/0_final_CV.string` and the window data, identify the stationary points and describe the sequence of bond breaking/forming and proton transfers. A scientist checks the chemistry against Section 5.6 of the tutorial and the paper.
3. **Reaction-coordinate diagnostics.** Use the 7-CV samples of every window (columns 3–9) to test whether `s` is a good reaction coordinate: e.g. orthogonal distance `z`, CV fluctuations at TS1, or a learned coordinate. State clearly what can and cannot be concluded without unbiased shooting trajectories (which are not provided).

The agent should return: commands run, code, the numbers with uncertainties, plots, and a short statement of what was verified and what remains assumption. A scientist must review any mechanistic claim and any statement about the reaction coordinate.

## Result record

For each result record: source commit (`76e0f59…`), command, environment (compiler/Python/package versions), agent and model used, runtime, output location and validation outcome.

Preparation check (8 Dec 2026, Claude Opus 5.5 in a Linux container, GNU Fortran 13.3.0, Python 3.13, numpy 2.5): the baseline WHAM commands above reproduced `wham/PMF` of commit `76e0f59` exactly (barrier 11.2465 kcal/mol, empty diff apart from the convergence line), in ~15 s. `make_all_figures.sh` was not run in this check.

## Sharing, credit and next steps

Public repository; scripts MIT, data/figures/text CC BY 4.0. Participants may use it with external AI services. Please cite:

- A. García-Martínez, J. J. Ruiz-Pernía, I. Tuñón. *J. Am. Chem. Soc.* **2026**, 148, 37154–37166. [doi:10.1021/jacs.6c11584](https://doi.org/10.1021/jacs.6c11584)
- K. Zinovjev, I. Tuñón. *J. Phys. Chem. A* **2017**, 121, 9764–9772. [doi:10.1021/acs.jpca.7b10842](https://doi.org/10.1021/acs.jpca.7b10842)

Next steps: confirm the scientific lead and table assignment.
