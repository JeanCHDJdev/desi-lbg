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
pixi install
pixi run setup
pixi shell
```

`pixi install` syncs the base environment. `pixi run setup` completes the repository bootstrap: it installs `desi-lbg` in editable mode, clones `../QuasarNET` if needed, copies `lbgnet/*.py` into `QuasarNET/py/quasarnet/`, installs QuasarNET in editable mode, and registers the default `lbg` kernel. Run `pixi task list` to see the repository-managed task surface.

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

## Minor caveat
----------------

Due to an ingestion bug, three specific petals were used twice each during training. This has now been fixed, but the models have not been re-ran. This makes for minor data duplicates.