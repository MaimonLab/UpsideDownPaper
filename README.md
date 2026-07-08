## *The Drosophila central complex and navigation in three dimensions*

This repository contains code for producing the analyses and figures in: *The Drosophila central complex and navigation in three dimensions*, Peter Mussells Pires, Stephen C. Thornquist, Jazz L. Weisman, L. F. Abbott & Gaby Maimon (2026) \<add link to DOI >


### Repository structure

- `notebooks/` contains jupyter notebooks that generate the data panels in each figure:

    - `EPG_imaging.ipynb` (Figure 2)
    - `PFL3_stimulation_horizontal_surface.ipynb` (Figures 3 and S1)
    - `PFL3_stimulation_vertical_surface.ipynb` (Figure S2)

- `free_behaviour/` source code for analysis of data from freely walking flies (processing data and plotting). This code is needed to run the jupyter notebooks. 

- `imaging/` source code for analysis of imaging data. This code reads `.siff` imaging files and generates `.hdf` files of the processed data (ΔF/F<sub>0</sub>, EPG phase, etc.) which are used by `EPG_imaging.ipynb` to generate the plots.



### Data for running code

The data needed to run the jupyter notebooks are hosted [here](https://doi.org/110.5281/zenodo.21266644). The raw imaging data (`.siff` files) and behavioral videos are not included, but the plots in the jupyter notebooks can be generated without them.




### Additional code

The following code was used to process data (but are not required to run the notebooks)

Code for reading `.siff` files:
https://github.com/maimonlab/siffpy and https://github.com/maimonlab/corrosiff


Code for segmenting glomeruli:
https://github.com/maimonlab/fourcorr


Code for centroid tracking: https://github.com/MaimonLab/bowltracker/tree/pmp


<!-- Maybe these links should include specific commit?   -->
