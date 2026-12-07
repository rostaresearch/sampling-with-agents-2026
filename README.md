# Sampling with Agents 2026

**8 December · Institute of Physics, London** | **9 December · TYC scientific session, UCL**

[Programme](PROGRAMME.md) · [Participant guide](PARTICIPANTS.md) · [Challenges and files](challenges/README.md) · [Planning meeting](docs/planning-2026-12-01.md)

| Date | At a glance |
| --- | --- |
| Tue 8 December | **Draft:** arrival and technical checks from 09:00, hands-on sessions from 11:00, group reports at 16:10, close at 17:00. Dinner unconfirmed. |
| Wed 9 December | **Advertised:** 13:00–16:00 TYC talks and roundtable, Ramsay Lecture Theatre. |

## Purpose

Explore which sampling methods suit which scientific questions, and how coding agents can help implement, compare and validate them. Example systems should reveal the applicability and limitations of methods. Agree the observable and validation before comparing performance.

Keep the GitHub repository **private**. The programme is Markdown for viewing inside the repository, not a GitHub Pages site. Keep raw registration and contact information in separate organiser-controlled storage. Challenge briefs distinguish included material from owner-supplied inputs still awaiting approval.

## Quick start

Use Python 3 from the repository root:

```sh
python3 tools/check_workspace.py
```

The command checks the manifest structure, available local paths and a tiny synthetic input. It writes a report to outputs/workspace-check.json. A successful result confirms basic workspace operation. Scientific readiness requires each table's own baseline and validation.

## Where to start

- [Meeting agenda](docs/planning-2026-12-01.md)
- [Access and setup](docs/access-and-setup.md)
- [Sharing decisions](docs/sharing.md)
- [Decision log](docs/decisions.md)
- [Challenge template](challenges/_template/README.md)
- [Existing benchmark candidates](resources/README.md)
- [Runnable examples and pending inputs](challenges/README.md)
- [ML examples: Claisen free-energy challenge](challenges/mlmm-claisen/README.md) and [dUTPase fixed-path comparisons](challenges/mlmm-dutpase/README.md)
- [Technical access check](challenges/access-check/README.md)
- [Instructions for agents](AGENTS.md)

For a new challenge, copy challenges/_template to a descriptive folder in challenges/. Complete the brief and files.csv before adding scientific material. Use a branch and a reviewed pull request for contributions.

## Proposed preparation dates

- 1 December: choose questions, preparation owners, repository owner and sharing rules.
- 2 December: add approved starter material and circulate access instructions.
- 4 December: each table checks agent access and runs its smallest scientific baseline.
- 7 December: record the input versions to use on the 8th and a fallback if a larger run fails.

These dates are proposals for the planning meeting. Record the agreed dates and owners in the decision log.
