# OISA — Orchestrated Immune Simulation Architecture

Reference implementation accompanying the IEEE BIBM 2026 paper
**"OISA: A Formalism-Agnostic Orchestration Framework for Composable Immune
Digital Twins"** (N. Foulquier, LBAI Inserm U1227, UBO Brest).

OISA couples heterogeneous immunology models — continuous ODEs and spatial
agent-based models — into a single digital-twin pipeline, with **zero
modifications to the upstream model codebases**. The coupling is mediated by
three artifacts: the **ISSL** (Internal Simulation State Log, a JSON-LD
checkpoint format), the **Configuration Graph** (declarative wiring), and the
**Orchestrator** (9-component runtime).

This repository contains the code and data used to produce the coupled
influenza case study in the paper:

- **ODE model:** Miao et al. 2010, SBML BIOMD0000000546 (viral tissue
  dynamics: Ep, Eps, V)
- **ABM model:** Sego et al. 2020, full CompuCell3D *ViralInfectionVTM* (12
  steppables, 90×90×2 grid, commit `@5b7e42c`, vendored unmodified)
- **Transfer model:** blood-transit delay with model-derived transit-time
  distribution
- **Horizon:** 14 simulated days, Δt\_ODE = 6 h, Δt\_ABM = 24 h
- **Runtime UQ:** N = 20 stochastic CC3D replicates (5th–95th percentile
  envelopes reported in the paper)

## Repository layout

```
OISA/
├── models/
│   ├── ode_miao2010/           # Miao 2010 SBML adapter (libroadrunner)
│   │   ├── BIOMD0000000546.xml     # cached SBML (fetched from BioModels)
│   │   ├── miao2010_adapter.py     # Emit/Accept over the ISSL
│   │   ├── fetch_sbml.py           # one-shot SBML download helper
│   │   └── tests/                  # 23 adapter unit tests
│   ├── abm_sego2020/           # Sego 2020 CC3D adapter
│   │   ├── sego2020/               # vendored upstream CC3D model (unchanged)
│   │   ├── sego2020_adapter.py     # Emit/Accept + IPC glue
│   │   ├── oisa_bridge_steppable.py    # in-process CC3D steppable
│   │   ├── ViralInfectionVTM_OISA.{cc3d,py,xml}    # OISA-wrapped sim entry
│   │   └── tests/                  # 20 adapter unit tests
│   ├── transfer_blood_transit/ # ODE→ABM transfer model (blood transit lag)
│   │   ├── blood_transit_adapter.py
│   │   └── tests/                  # 8 unit tests
│   └── orchestrator/           # OISA core runtime
│       ├── orchestrator.py         # 9-component orchestrator
│       ├── run_demo.py             # 14-day single-replicate demo
│       ├── run_replicates.py       # N-replicate driver (used for N=20)
│       ├── run_sensitivity.py      # 3×3 κ × scaling sweep
│       └── tests/                  # 17 integration tests
├── schemas/
│   └── issl_v1.schema.json     # ISSL JSON Schema (Draft 2020-12)
├── figures/                    # figure generators (matplotlib) + paper PDFs
│   ├── generate_trajectory_figure.py
│   ├── generate_workflow_figure.py
│   └── oisa_{trajectory,workflow}.{pdf,png}
├── tests/
│   └── test_paper_consistency.py   # 51 tests — paper ↔ data consistency
└── results/
    ├── issl_14d_n20/           # 20 replicates × 56 ISSL checkpoints = 1,120 JSON
    ├── issl_14d -> issl_14d_n20    # stable alias used by figures and tests
    ├── sensitivity_analysis.json   # 3×3 grid + isolated baseline
    └── n20_run.log                 # 20-replicate run log (89.4 min wall)
```

## Environments

Two Python environments are required — the CC3D ABM and the ODE/orchestrator
sides have incompatible shared-library requirements and live in separate
envs. This split mirrors the paper (§V-A).

### 1. `cc3d48-env` — CompuCell3D 4.8.0 (ABM side, orchestrator driver)

```bash
# Install once (conda / mamba)
conda create -n cc3d48-env -c conda-forge -c compucell3d compucell3d=4.8.0 python=3.12
conda activate cc3d48-env
pip install libroadrunner==2.9.2 pytest jsonschema
```

**Critical:** before any command that imports `roadrunner` from within
`cc3d48-env`, prepend the conda libs to `LD_LIBRARY_PATH` to resolve a
`libexpat` symbol conflict:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

### 2. `venv/` — plotting (figure generators)

```bash
python3 -m venv venv
source venv/bin/activate
pip install matplotlib numpy
```

## Quickstart

### Reproduce a single 14-day coupled run

```bash
conda activate cc3d48-env
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
python models/orchestrator/run_demo.py --days 14 --output results/issl_influenza
```

Produces 56 ISSL checkpoints + two PNGs (viral load, immune response).

### Reproduce the paper's N=20 ensemble (≈ 90 min wall-time)

```bash
python models/orchestrator/run_replicates.py --days 14 --n 20 --output results/issl_14d_n20
```

Each replicate uses a distinct IPC directory; CC3D's time-seeded
MersenneTwister makes every replicate an independent stochastic realisation.

### Reproduce the sensitivity sweep (§V-A)

```bash
python models/orchestrator/run_sensitivity.py
# → results/sensitivity_analysis.json
```

### Regenerate paper figures

```bash
source venv/bin/activate
python figures/generate_trajectory_figure.py \
    --results results/issl_14d --output figures/oisa_trajectory
python figures/generate_workflow_figure.py \
    --output figures/oisa_workflow
```

## Testing

All test suites are independent and runnable in isolation.

```bash
conda activate cc3d48-env
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

# Adapter unit tests (23 + 20 + 8 = 51 tests)
pytest models/ode_miao2010/tests/ -v
pytest models/abm_sego2020/tests/ -v
pytest models/transfer_blood_transit/tests/ -v

# Orchestrator integration (17 tests)
pytest models/orchestrator/tests/ -v

# Paper ↔ data consistency (51 tests — requires results/issl_14d/ populated)
pytest tests/test_paper_consistency.py -v
```

Totals: **68 adapter/integration tests + 51 paper-consistency tests = 119
tests**, all green on the shipped `results/issl_14d_n20/` dataset.

## ISSL — the common signal format

The ISSL (Internal Simulation State Log) is the only communication channel
between adapters. Each adapter emits a JSON-LD document per checkpoint with
six sections: `envelope`, `continuous_state`, `discrete_state`,
`stochastic_state`, `derived_metrics`, and `watchdog`. The schema
(`schemas/issl_v1.schema.json`, Draft 2020-12) is authoritative; any record
in `results/issl_14d_n20/` validates against it.

A typical checkpoint is ~4 kB. The N=20 × 56-tick ensemble (1,120 files)
fits in 4.5 MB and is committed to this repo.

## Paper

The manuscript is maintained in the sibling repository
`~/workspace/IDT_sassy_paper/`:

- `paper/main.tex` — IEEEtran source (8 pages, strict BIBM limit)
- `docs/OISA_paper_IEEE_BIBM2026.md` — Markdown reference draft
- `schemas/issl_v1.schema.json` — identical to the copy shipped here

## License & attribution

- **OISA code** (everything outside `models/abm_sego2020/sego2020/`):
  research prototype, no warranty. License TBD before public release.
- **Sego 2020 ABM** (`models/abm_sego2020/sego2020/`): vendored upstream
  *ViralInfectionVTM* (CC3D Covid-19 Model Repository, BiocIU). See that
  folder's `Readme.rst` for upstream license and citation.
- **Miao 2010 ODE** (`models/ode_miao2010/BIOMD0000000546.xml`): sourced
  from BioModels (CC0). Cite Miao et al., *J. Virol.* 2010.

## Citation

If you use this code, please cite the paper (BibTeX will be added once the
BIBM 2026 proceedings DOI is available):

```
Foulquier, N. "OISA: A Formalism-Agnostic Orchestration Framework for
Composable Immune Digital Twins." IEEE BIBM 2026 (to appear).
```

Correspondence: `nathan.foulquier@univ-brest.fr`.
