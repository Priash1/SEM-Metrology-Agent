# Task coverage matrix

Statuses are assigned only where there is evidence: Not investigated · Specification understood ·
Implemented · Synthetic tested · Sandbox demonstrated · Reference validated · Blocked.

## Official tasks

The official track has 16 tasks. Their full specifications come from keyed read-only discovery
(`python main.py --mode discover`), which could not run in this session because no credentials
were available. Only the MEMS tasks below are known, from the previous session's discovery notes,
and those notes were not re-verified here.

| Official task | Known spec (unverified this session) | Family | Status | Evidence / blocker |
| --- | --- | --- | --- | --- |
| MEMS electrode width | tolerance 2 %, 600 s, 180 actions | periodic_bands / width | **Synthetic tested** | `tests/test_workflow.py`, benchmark; sandbox run blocked on credentials |
| MEMS electrode gap | named in previous notes; definition (which gap) unknown | periodic_bands / gap | **Synthetic tested** | Two gap populations detected; `auto` rejects an ambiguous definition |
| MEMS electrode pitch | named in previous notes; definition unknown | periodic_bands / unit_period or adjacent_spacing | **Synthetic tested** | Both definitions implemented; adjacent spacing rejected when it alternates |
| Remaining 13 tasks | unknown locally | — | **Not investigated** | Blocked: run `--mode discover` with credentials |

## Measurement families in the shared framework

| Family | Quantities | Status | Notes |
| --- | --- | --- | --- |
| Periodic bands (electrodes, lines, fingers, gratings) | width, gap, adjacent_spacing, unit_period, populations | Synthetic tested | Full autonomous workflow; real saved frame correctly rejected as defocused |
| Isolated line / waveguide width | width | Not implemented in the universal workflow | Legacy Phase-1 mock width only (`--mode mock`) |
| Circle / pillar / hole | diameter | Not implemented in the universal workflow | Legacy Phase-1 mock diameter only |
| Pair distance | centre distance | Not implemented in the universal workflow | Legacy Phase-1 mock distance only |
| 2-D lattice, angle, count/area, height | — | Not investigated | — |

Adding a family means adding a detector and an analyzer that return the same
`analysis` and `decision` structures. Spec, workflow, safety, budget and evidence are shared.
