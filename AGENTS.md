## Objective

Build a new pipeline based on weighted supervised contrastive learning and compare to the performance of the previous network, lbgnet. The baseline training set is built in nb/1_training_set.ipynb. The test set is built in nb/2_test_set.ipynb.

## details

- quasarNET and lbgNET are similar terminology, lbgNET is simply quasarNET adapted to LBGs (Lyman Break galaxies).
- The objects observed are spectroscopic galaxies and quasars observed with teh Dark Energy Spectroscopic Instrument (DESI) in optical wavelengths
- LBGs are divided into three subtypes (LBGa=LBG, LBGme=LBGEA, LBGse=LAE). The available high fidelity templates 
- For lbgNET, we augment the dataset in order to leverage contrastive weighting.
- we use DESI spectra. These contain flux and inverse variance information, as well as depth.
- "lbg" is the recommended env. If you encounter env related issues, let the user deal with it.

