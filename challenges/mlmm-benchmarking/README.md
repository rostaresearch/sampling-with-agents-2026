# ML potentials and QM/MM benchmarking

**Question.** How accurately and efficiently can an ML potential reproduce reference energies and forces for configurations it has not seen before?

1. **Test access first.** Use the [synthetic access-check input](../access-check/input.json) to check the connection without transmitting scientific data.
2. **Start with one approved public, non-viral system.** Choose a small molecule or model reaction with a published reference and a few held-out geometries. Start with a single energy and force evaluation. Use a fixed geometry set before comparing sampling performance.
3. **Agree on the comparison before running it.** Record the model version, reference method, charge and chemical state. For a QM/MM reference, record the QM region and embedding. Compare relative energies in kcal/mol, forces in kcal/mol/Å, and elapsed time separately. Check whether the model covers the chemistry before interpreting any barrier comparison.
4. **Add a second case if there is time.** Ligand parameterisation is an option if the workshop has approval to use both the inputs and the reference parameters.

For a separately approved case, provide the full reactant-state geometry, chemical state and reference information.

## Voltaris MCP

Share supported input formats, resource limits and data handling for the proposed test. Use the synthetic fixture or files explicitly approved for the specific service under the [sharing guidance](../../docs/sharing.md). Keep credentials out of workshop submissions.

## Optional near-attack conformation challenge

The input is the [PTPS/QueD sequence](P65870.fasta) from *Escherichia coli* K-12. Record any structural templates used when submitting near-attack conformation predictions. Reference structures and QM/MM results are held back. [UniProt P65870](https://www.uniprot.org/uniprotkb/P65870/entry)

[Workshop programme and table topics](https://workshop-programme.rostaresearch.com/#tables) · [Input manifest](files.csv)
