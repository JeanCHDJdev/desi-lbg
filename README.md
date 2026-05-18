### zlbg

---------

Constrastive learning for DESI LBG redshifts. 

--------------------------------------------

### Installation
------------

```bash
git clone https://github.com/JeanCHDJdev/desi-lbg.git
cd ./desi-lbg
conda create -n lbg -c conda-forge python=3.10 "tensorflow<2.15" pandas pyarrow fitsio astropy numpy matplotlib scikit-learn scipy black umap-learn ipykernel healpy tqdm Iprogress cmocean -y
conda activate lbg
pip install black[jupyter]
pip install git+https://github.com/JeanCHDJdev/coruscant.git@master
pip install -e .
python -m ipykernel install --user --name lbg --display-name lbg
cd ..
git clone https://github.com/ngbusca/QuasarNET.git
cp desi-lbg/qnet/*py QuasarNET/py/quasarnet/
cd QuasarNET
pip install -e .
```