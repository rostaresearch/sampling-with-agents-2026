# Challenges and files

[Programme](../PROGRAMME.md) · [Participant guide](../PARTICIPANTS.md)

These are proposed examples, not confirmed table assignments. Read the challenge brief and manifest before starting.

| Folder | What is available | How to use it |
| --- | --- | --- |
| [LJ38 and Wales examples](lj38/README.md) | Python checks, checksum-pinned public coordinate downloads, prior first-encounter data and official Wales software links | Shared opening landscape example |
| [Global Optimisation with GMIN](GMIN/README.md). | Targets for various Lennard-Jones clusters, plus a nanoalloy and bulk silicon | run the stats.sh script in the corresponding subdirectory |
| [Pathways with OPTIM](OPTIM/README.md). | Pathway connections for the LJ38 cluster with single and multiple transition states | run OPTIM in the corresponding subdirectory.  |
| [Kinetic transition networks with PATHSAMPLE](PATHSAMPLE/README.md). | Create or extend kinetic transition networks;  global kinetic analysis and rare events | run PATHSAMPLE in the selected subdirectory.  |
| [Charlie's PRDX2 challenge](prdx2/README.md) | Public end-state structures, structural check and [OpenMM starting systems](prdx2/md/README.md) | Redox-linked conformational change. Contributor-prepared comparison data are held back. |
| [Rotated 600D potential](rotated-600d/README.md) | Analytic model, stationary-point check and reference values | Known-answer path benchmark with a two-dimensional reactive core |
| [CB7 affinity and KOMBI escape](cb7-affinity/README.md) | Experimental affinities, four solvated bound restarts, OpenMM runners and recorded escape tests | Compare biased escape pathways first. Use separate free-energy calculations to compare affinity. |
| [Four-state kinetics](toy-kinetics/README.md) | Offline NumPy exercise and tests | Quick fallback for committors and passage times |
| [ML/MM by agents](mlmm-claisen/README.md) | Link to the public challenge repository and reference PMFs; no inputs by design | Agents coordinate to go from nothing to an ML/MM PMF for the Claisen rearrangement |
| [dUTPase ML mutation benchmark](mlmm-dutpase/README.md) | 71 original QM/MM-field path inputs, POLAR S/M and gas-control predictions, plots and runnable scripts | Offline analysis first; optional fresh ML scoring on identical geometries. Electronic profiles are distinct from full QM/MM barriers. |
| [ML potentials and QM/MM benchmarking](mlmm-benchmarking/README.md) | Fixed-geometry comparison brief and optional PTPS/QueD sequence exercise | Use the synthetic input for the access check. Record any templates used for the near-attack conformation exercise. |
| [ASM string: ATP hydrolysis in ZIKV NS3 helicase](asm-zikv-atp-hydrolysis/README.md) | Link to a public, complete Amber 24 ASM DFTB3/MM calculation: inputs, string output, 90 umbrella windows, reference WHAM PMF and tutorial | Offline PMF analysis in seconds (WHAM vs umbrella integration, block errors), mechanism from CVs, reaction-coordinate diagnostics. No QM/MM rerun needed. |
| [Other candidates](../resources/README.md) | Original links and ideas | Ask leads for runnable inputs and validation before adding |

Install `requirements.txt` into an isolated Python environment for the scientific examples. The [technical access check](access-check/README.md) needs only the standard library.
