# dUTPase: can an ML potential recover a mutation trend?

Scientific lead: Edina Rosta. Prepared 7 December 2026.

Compare the same reaction-path geometries with different ML potentials, retaining the protein's electrostatic environment. Does the predicted profile change consistently between wild-type dUTPase, H145A and the armless T138Stop mutant? Where do models disagree, and what reference information is needed to judge accuracy?

This complements [Kirill's Claisen challenge](../mlmm-claisen/README.md). Here the paths and precomputed predictions are provided, so a table can complete an analysis offline before attempting fresh evaluations.

## What is available

| System | Saved configurations | QM atoms | External MM point charges |
| --- | ---: | ---: | ---: |
| WT | 24 | 132 | 5,083 |
| H145A | 23 | 137 | 5,011 |
| T138Stop / armless | 24 | 108 | 5,047 |

All configurations have QM charge **-2**, spin multiplicity **1**, one QM Mg ion and the original capped QM region. Coordinates and external charges are retained without reoptimisation. See [the report](reference/report.pdf), [all energies](reference/ENERGY_PROFILES.csv), [run provenance](RUN_RECORD.json) and [sharing manifest](files.csv). The canonical sequence is UniProt [P9WNS5](https://www.uniprot.org/uniprotkb/P9WNS5/entry), mapped from public structure [2PY4](https://www.rcsb.org/structure/2PY4) with the synthetic terminal tag removed; [sequence provenance](SEQUENCE_PROVENANCE.json) records the mapping.

![POLAR profiles with the native MM point-charge environment](reference/figures/embedded_profiles.png)

The embedded POLAR S/M profile maxima, relative to each path's first saved frame, are:

| System | POLAR S (kcal/mol) | POLAR M (kcal/mol) |
| --- | ---: | ---: |
| WT | 7.38 | 15.06 |
| H145A | 13.07 | 19.87 |
| T138Stop | 19.31 | 24.87 |

Both models give WT < H145A < T138Stop, but their profile heights and product energies differ. Agreement on this ordering is a useful result, not independent validation of the potentials.

**Energy definition matters.** POLAR's embedded electronic energy includes the native MM point-charge field. The archives do not supply the matching classical MM/boundary/Lennard-Jones energies or pointwise DFT outputs. MM coordinates change along the paths, so that missing classical contribution cannot be assumed constant. These maxima are **not complete QM/MM activation barriers or activation free energies**. OMol is supplied only as a gas-phase control; gas controls are labelled separately throughout.

## A practical table exercise

1. State the chemical reaction, charge, spin and energy definition. Optionally start with [the protein sequences](sequences.fasta) and propose the assembly, substrate, Mg coordination and catalytic water before inspecting the prepared geometries.
2. Verify the inputs and reproduce the cached profiles. Compare S/M in the same MM field, then compare all three models in the gas phase.
3. Run at least one fresh POLAR evaluation if compute access is available. Record the checkpoint hash, input, command, device, runtime and agreement with the corresponding cached value.
4. Explain one useful agreement and one disagreement. Identify the missing calculation that would distinguish model error from a difference in energy definition.

The reference structures and answers are visible in this shared repository: this is an open workflow control, not a blinded NAC prediction. Prepared BioW and 4CL structures are not included.

## Smallest baseline: no GPU or model download

Run from the repository root, using an isolated Python environment:

```sh
python -m pip install -r challenges/mlmm-dutpase/requirements.txt
python challenges/mlmm-dutpase/verify_inputs.py
python challenges/mlmm-dutpase/analyse_profiles.py
```

The verifier compares **all 71 NPZ inputs against the original Gaussian inputs inside the three unchanged archives**, including exact coordinates, elements, MM charges, charge/spin and source hashes. The analysis checks **213 precomputed model/configuration pairs** and writes figures and numerical tables to `challenges/mlmm-dutpase/outputs/`. The cached data in `reference/` remain unchanged. This baseline should take seconds on an ordinary laptop; an actual model evaluation has additional requirements below.

## Fresh ML calculations

The executed GPU environment used Python 3.12.3, Torch 2.10.0+cu128, MACE 0.3.17, graph_longrange 0.4.4, ASE 3.29.0 and float64. Create a separate environment for these heavier dependencies. On a CUDA compute node:

```sh
python3.12 -m venv dutpase-ml-env
source dutpase-ml-env/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r challenges/mlmm-dutpase/requirements-ml.txt
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=2
python challenges/mlmm-dutpase/fetch_models.py polar-m
```

Start with one WT frame:

```sh
python challenges/mlmm-dutpase/run_profiles.py \
  --method mace-polar-m \
  --checkpoint challenges/mlmm-dutpase/weights/MACE-POLAR-1-M.model \
  --dataset dUTPase_WT_original2013 --limit 1 --device cuda
```

For all three paths, remove `--limit 1` and add:

```sh
  --dataset dUTPase_H145A_original2013 \
  --dataset dUTPase_T138Stop_original2013
```

For POLAR S, fetch `polar-s`, set `--method mace-polar-s` and use `weights/MACE-POLAR-1-S.model`. For the **gas-only** OMol control, fetch `omol`, set `--method mace-omol` and use `weights/MACE-omol-0-extra-large-1024.model`.

Predictions go to the challenge-local `outputs/results/<method>/`. Use `--out-subdir outputs/my-run` to keep separate trials. `--device cpu` is supported with a compatible CPU Torch installation, but is slower. A fresh one-frame POLAR M CPU check with this repository runner took about 43 seconds excluding setup; [its numerical comparison](FRESH_CPU_CHECK.json) is recorded. Hardware and environment affect runtime. Compare fresh energies to the same frame and checkpoint under `reference/results/`; matching execution should give numerically close values. Differences in device or software version require an explicit tolerance rather than a claim of bitwise identity.

The 141 new mutant model/configuration pairs completed on one four-A100 JURECA node in a 106-second allocation, approximately 3.77 billed core-hours. Three checkpoint workers ran concurrently. WT results were reused only after exact source-byte and QM/MM array comparisons. These timings are a recorded small run, not a scaling benchmark or a promise for other machines.

## Files, dependencies and limits

- `datasets/<name>/manifest.json`: original frame order, atom mapping, source hashes, charge/spin and the reaction coordinate. `point_NNN.npz` contains `Z`, QM `xyz` in Å and `mm` columns `x,y,z,q` in Å and elementary charge.
- `sources/`: the original `wt.tgz`, `ha.tgz` and `armless.tgz` input archives. The source email and private correspondence are excluded.
- `reference/`: precomputed energies, plots and report. Raw QM forces from the original calculation are not distributed in this energy-profile example. A repeated POLAR run writes raw independent QM forces, which omit classical derivatives and link-force projection.
- `mace_point_mm.py` and `mm_embedding/`: the executed research adapter and checkpoint-matched numerical qualification summaries. Those earlier checks test coupling/derivatives, not dUTPase accuracy.
- `CHECKPOINTS.json` and `fetch_models.py`: pinned public checkpoint downloads with SHA256 verification. **No weights are committed.** Network access is required for model downloads and dependency installation; CUDA/PyTorch must fit the compute environment. Retain each upstream model's licence and attribution.

Full DFT/MM reference reconstruction additionally requires the original electronic outputs, native topology/parameters, boundary conventions and licensed simulation software; these are absent from the three input archives. No new DFT, ML fitting, ML geometry optimisation or MD is included. The runner is not a complete force-projected ML/MM path optimiser. AMP-BMS/MM, SO3LR, EMLE and sGDML were not newly qualified on these paths.

The combined coordinate is

```text
Q = r(Palpha,Oleaving) - r(Palpha,Owater)
    + 0.5 * [r(Owater,Htransfer) - r(Htransfer,Oacceptor)]    [Å]
```

The manifests give zero-based atom indices in each original Gaussian QM ordering. The late proton transfer in the armless geometry is inherited from the original QM/MM path, not discovered by a fresh ML trajectory. A distance crossover or a scan maximum does not by itself establish a transition state.

## Provenance, review and sharing

The three archives were sent by the calculation author on 31 August 2013. Their attached contemporary manuscript already lists the later published potential barriers of 18.0, 22.6 and 24.4 kcal/mol. The atom counts match the published study, but the archives predate its final revision and lack matching energy outputs. Keep those published full-QM/MM numbers separate from the electronic curves above.

Scientific lead review: Edina and the table should review the energy definitions and conclusions before treating this as an accuracy benchmark. Private workshop participant sharing is approved by the owner's upload request. External AI use is restricted to agreed tool/account settings for contributed material; this upload does not authorise public release.

Anna Lopata; Pablo G. Jambrina; Pankaz K. Sharma; Bernard R. Brooks; Judit Toth; Beata G. Vertessy; Edina Rosta. **Mutations Decouple Proton Transfer from Phosphate Cleavage in the dUTPase Catalytic Reaction.** *ACS Catalysis* **2015**, 5, 3225–3237. [DOI](https://doi.org/10.1021/cs502087f).

Model releases: [MACE-POLAR-1](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_polar_1), [MACE-OMol-0](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_omol_0).
