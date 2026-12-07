This directory represents output from swiftmhc when it used a model pretrained without BA loss.
We used the model to reproduce the 202 X-ray structures, for RMSD determination.
The resulting models are stored in the directory 3d-models-with-openmm. OpenMM was used for refining them.
Notice that one model is missing, because of an OpenMM error.

The file CA-rmsd-with-openmm.csv lists the peptide C-alpha RMSD per 3D model to the X-ray structure that it must reproduce.
It was created using the 'rmsd-calpha.bash' script in the scripts/ directory in the root directory of this dataset.
