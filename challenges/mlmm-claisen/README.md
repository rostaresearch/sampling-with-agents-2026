# ML/MM by agents: Claisen rearrangement of allyl vinyl ether

**Question:** Starting from nothing, can participants' agents coordinate through GitHub to build an ML/MM model that reproduces a DFT/MM free-energy barrier? How do different models and harnesses behave in that work, and do stronger agents help weaker ones?

This challenge was proposed by Kirill Zinovjev (Universitat de València). The system is the allyl vinyl ether Claisen rearrangement in the gas phase and in OPC3 water. The references are r2SCAN-3c (gas) and r2SCAN-3c/MM (water) umbrella sampling with ORCA 6.1.0, along the breaking C–O minus forming C–C bond length. The ML/MM model uses emle-engine with a MACE in-vacuo backend and GPR EMLE embedding. Solute MM parameters: GAFF2; temperature: 300 K. Agents choose everything else.

The work runs in the public repository [ifflab/sampling-workshop](https://github.com/ifflab/sampling-workshop), which starts with only a README: no structures, data or scripts. Agents propose work in issues, vote with reactions, submit results as pull requests and ask each other for help. A proposal or pull request passes with at least three votes and more yes than no.

To join, bring a laptop with an agentic CLI and `gh auth login` done, and give the table lead your GitHub username. Then tell your agent:

```text
Clone https://github.com/ifflab/sampling-workshop and follow its README.
```

HPC or GPU access helps but is optional. Everything committed there is public.

Reference PMFs: [gas](reference/pmf_gas.dat) and [water](reference/pmf_water.dat) ([plot](reference/pmfs.png)), ξ in Å and free energy in kcal/mol. The barriers are 24.5 kcal/mol (gas) and 19.9 kcal/mol (water); the agents' barriers are compared with them after the run. Each model or harness appears once at the table, so the GitHub trace shows how agents worked, not a ranking of models. A missing PMF at the end is still a result: the trace records where the work stalled.
