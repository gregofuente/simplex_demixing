## Simplex Demixing: Disentangling Multiple Light-Flavor Jets at Colliders

### Introduction

Simplex demixing is a topic modeling framework that is compatible with any deep architecture for machine learning classification. Broadly speaking, simplex demixing translates a multi-category classifier trained on mixed data into a bounded geometric object with *T* vertices, one for each latent topic. Simplex demixing is defined in Ref. [[1]](#ref-1), where it is used to extract multiple jet topics, or operational jet flavors, from simulated collider data. 

### Set-up

We implement simplex demixing using Keras with the TensorFlow backend. To use much of the code provided in this repository, the following packages are required:
- TensorFlow and [tf-keras](https://pypi.org/project/tf-keras/).
- [EnergyFlow](https://github.com/thaler-lab/EnergyFlow).
- Common scientific libraries, such as `numpy`, `scipy`, `scikit-learn`, `matplotlib`, and `corner`.

### Organization

The repository contains the following directories:
- Demixer module: this directory contains the key scripts for simplex demixing. The core machine learning implementation is in `simplex_demixer.py`.
- Analysis: this directory contains example scripts adapted from the three-mixture and fourteen-mixture studies discussed in Ref. [[1]](#ref-1).
- Tutorial: the notebook `tutorial.ipynb` in this directory reviews the post-processing steps required to infer the mixing fractions of topics in the data.

### References 
<a id="ref-1">[1]</a> G. de la Fuente and J. Thaler, *[Simplex Demixing: Disentangling Multiple Light-Flavor Jets at Colliders](https://arxiv.org/abs/2607.24921)*, arXiv:2607.24921.

