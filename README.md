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

`pixi install` syncs the base environment and editable `desi-lbg` install. `pixi run setup` clones `../QuasarNET` if needed, copies `lbgnet/*.py` into `QuasarNET/py/quasarnet/`, and installs QuasarNET in editable mode. Run `pixi task list` to see the repository-managed task surface.

Common commands:

```bash
pixi task list
pixi run setup
pixi run install-kernel
pixi run format
pixi run format-check
pixi clean && pixi run setup
```

The editable `desi-lbg` install already pulls in `coruscant`, so there is no separate coruscant installation step.