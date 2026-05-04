# Project Context

Use the top level AGENTS.md (one directory above) for global instructions. The following md context file is for the desi-lbg context.

## Objective

We are trying to build a new pipeline based on weighted supervised contrastive learning and compare to the performance of our previous network, lbgnet. The baseline training set is built in nb/1_training_set.ipynb. The test set is built in nb/2_test_set.ipynb

## details

- quasarNET and lbgNET are basically the same terminology, lbgNET is simply quasarNET adapted to LBGs.
- LBGs are divided into three subtypes (LBGa=LBG, LBGme=LBGEA, LBGse=LAE). The available high fidelity templates 
- For lbgNET, we augment the dataset in order to leverage contrastive weighting.
- we use DESI spectra. These contain flux and inverse variance information, as well as depth.
- "lbg-down" is the recommended env. If you encounter env related issues, let the user deal with it.


## instructions

Finish your replies by asking questions and directions to the user.
