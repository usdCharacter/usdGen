# usdGen documentation

The product introduction is the [repository README](../README.md). This page is the index.

## Using usdGen

- [Visual manual](site/index.html) — illustrated grooming workflow and operator reference. Open the generated `site/index.html` in a browser; see [the manual build guide](../tools/docs/README.md) to rebuild it from source.
- [pomade-tool.md](pomade-tool.md) — Pomade, the usdview hierarchical groom tool
- [storm-fur.md](storm-fur.md) — Storm hair shading, self-shadowing, and how to launch a groom
- [moonray-fur.md](moonray-fur.md) — Instanced fur through the MoonRay Hydra delegate (`hdMoonray`)
- [grow-azimuth.md](grow-azimuth.md) — Grow azimuth
- [limit-scatter.md](limit-scatter.md) — Scatter limits
- [feathers.md](feathers.md) — Procedural feathers: rachii, barbs, lamination without interpenetrations, styling, texture stamping, and Storm shading
- [scales.md](scales.md) — Procedural scales: anatomical profiling, non-interpenetrating roof-shingle lamination, styling/wear, 2D texture stamping, and Storm shading
- [groom-import.md](groom-import.md) — Operators, modes and data channels for imported grooms (card-grown hair, braids, twist, trim, ...)
- [groom importer](../tools/sisir/README.md) — Importer for external groom scenes and hair presets
- [workstation-protocol.md](workstation-protocol.md) — Manual display checks (tier T4). Not run in CI
- [../examples/README.md](../examples/README.md) — Example scenes
- [../examples/alab/README.md](../examples/alab/README.md) — ALab stoat source, license, consolidation, and groom recipe

## Design record

[../plan/README.md](../plan/README.md) is the design record: schemas, operators, imaging, and milestones. It is historical in places. Build and install steps are in the repository README, not in the plan.

## Historical notes

These directories record reviews and probes from when the design was being checked. They are not the current overview.

- [review/](review/) — review write-ups
- [prework/](prework/) — early probes
- [m1/](m1/) — milestone notes
- [freezes/](freezes/) — contract freeze notes

Agent instructions are [../AGENTS.md](../AGENTS.md).
