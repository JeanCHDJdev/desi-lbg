### zlbg

---------

Constrastive learning for DESI LBG redshifts.

--------------------------------------------

### Installation
------------

The recommended setup path matches the repository `make install` target exactly.

```bash
git clone https://github.com/JeanCHDJdev/desi-lbg.git
cd desi-lbg
make install
conda activate lbg
```

`make install` will:
- remove an existing `lbg` conda environment if it already exists;
- create `lbg` from `environment.yaml`;
- install `desi-lbg` in editable mode with the `[dev]` extras;
- clone `../QuasarNET` if needed, copy `lbgnet/*.py` into `QuasarNET/py/quasarnet/`, and install QuasarNET in editable mode.

Notebook kernel registration is intentionally separate because it is a user-level action. If you want a Jupyter kernel for this environment, run:

```bash
make install-kernel
```

The editable `desi-lbg` install already pulls in `coruscant`, so there is no separate coruscant installation step.

If you want to run the same setup manually instead of using `make install`, use the equivalent commands below:

```bash
git clone https://github.com/JeanCHDJdev/desi-lbg.git
cd desi-lbg
conda env create -n lbg -f environment.yaml
conda activate lbg
python -m pip install -e .[dev]
cd ..
if [ ! -d QuasarNET ]; then git clone https://github.com/ngbusca/QuasarNET.git; fi
cd desi-lbg
cp lbgnet/*.py ../QuasarNET/py/quasarnet/
python -m pip install -e ../QuasarNET
```

For notebook use, register the environment as a kernel after activation:

```bash
make install-kernel
```