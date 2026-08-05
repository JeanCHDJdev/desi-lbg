### zlbg

---------

Constrastive learning for DESI LBG redshift measurements and identification. This work was led while in apprenticeship at CEA Paris-Saclay by J. Choppin de Janvry under supervision of C. Yèche.
The pipeline also provides infrastructures to compare to the previous version of the `QuasarNET` pipeline (`lbgNET`) in the pipeline. 

--------------------------------------------

### Installation
------------

Local development uses `pixi`, with `pyproject.toml` as the project manifest. To install `pixi`:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Then, clone the repository and install dependencies. You can then start your shell.

```bash
git clone https://github.com/JeanCHDJdev/desi-lbg.git
cd desi-lbg
pixi run setup
pixi shell
```

`pixi run setup` installs the environment and completes the repository bootstrap: installs `desi-lbg` in editable mode, clones `QuasarNET`, copies `lbgnet/*.py` into `QuasarNET/py/quasarnet/`, installs QuasarNET in editable mode, registers the default `lbg` kernel, and installs `dathomir` if available. Run `pixi task list` to see the repository-managed task surface.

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

# AI Disclaimer
------------------

Part of this work was performed with the help of AI for coding routines and agentic workflows. The workflow used is `dathomir`, a custom science driven agentic setup, greatly inspired by [parallax](https://github.com/sweverett/parallax).

###  AI Workflow (Dathomir)

[Dathomir](https://github.com/JeanCHDJdev/dathomir) is installed automatically by `pixi run setup` and provides AI agent workflows for reproducible science: skills, agents, and hooks for hypothesis-driven development.

```bash
pixi run dathomir-init   # first-time project setup (interview-driven)
pixi run dathomir-sync   # pull template updates into an existing project
```