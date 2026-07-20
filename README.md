### zlbg

---------

Constrastive learning for DESI LBG redshifts.

--------------------------------------------

### Installation
------------

Local development uses `pixi`, with `pyproject.toml` as the project manifest.

```bash
git clone https://github.com/JeanCHDJdev/desi-lbg.git
cd desi-lbg
pixi run setup
pixi shell
```

`pixi run setup` installs the environment and completes the repository bootstrap: installs `desi-lbg` in editable mode, clones `../QuasarNET` if needed, copies `lbgnet/*.py` into `QuasarNET/py/quasarnet/`, installs QuasarNET in editable mode, registers the default `lbg` kernel, and installs Dathomir if available. Run `pixi task list` to see the repository-managed task surface.

For manual kernel registration, use:
```bash
pixi run python -m ipykernel install --user --name lbg --display-name "lbg"
```

Common commands:

```bash
pixi task list
pixi run setup
pixi install
pixi run test
pixi run format
pixi run format-check
pixi shell
pixi clean && pixi run setup
```

## AI Workflow (Dathomir)

[Dathomir](https://github.com/JeanCHDJdev/dathomir) is installed automatically by `pixi run setup` and provides AI agent workflows for reproducible science: skills, agents, and hooks for hypothesis-driven development.

```bash
pixi run dathomir-init   # first-time project setup (interview-driven)
pixi run dathomir-sync   # pull template updates into an existing project
```

## Minor caveat
----------------

Due to an ingestion bug, three specific petals were used twice each during training. This has now been fixed, but the models have not been re-ran. This makes for minor data duplicates.