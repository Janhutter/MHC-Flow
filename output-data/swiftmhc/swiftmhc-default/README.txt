This directory contains output data from SwiftMHC ran in default setup.
There were 3 modes:
 1. on 7726 cases, just BA prediction, no structures generated
 2. on 202 X-ray structures, with structure prediction, no OpenMM refinement ('without-openmm' in filename)
 3. on 202 X-ray structures, with structure prediction, with OpenMM refinement ('with-openmm' in filename)

For the BA prediction(1), we have 10 files named like predict-ba-clusterX.csv.
These contain the BA scores, equivalent to 1.0 - log_50000(Kd) or 1.0 - log_50000(IC50).
Both true and predicted BA scores are in these files.

For the BA prediction(1), we have 10 files named like predict-ba-clusterx-timings.txt.
These contain the GNU time output for the swiftmhc BA prediction run on pretrained models.

For the structural on the 202 X-ray structures (2 & 3), we have 10 files named xray_clusterx-affinities.csv.
These contain the BA scores, equivalent to 1.0 - log_50000(Kd) or 1.0 - log_50000(IC50).
True affinities were manually set to 1.0 for X-ray structures.

For the structural predictions(2 & 3), we have the directories 3d-models-with-openmm and 3d-models-without-openmm,
containing the models named after the PDB ID of the corresponding X-ray structures.
We also have the files named like model-xray-clusterx-with-openmm-timings.txt and model-xray-clusterx-without-openmm-timings.txt
that contain the GNU time output for the swiftmhc structural prediction run on pretrained models.

Other files:
 * ramachandran-with-openmm.csv, ramachandran-without-openmm.csv: tables with psi and phi angles per residue
 * omegas-with-openmm.csv, omegas-without-openmm.csv: tables with omega angles of each peptide bond between two residues
 * chirality-with-openmm.csv, chirality-without-openmm.csv: tables with the chirality of each residue with a side chain
 * clashes-with-openmm.csv, clashes-without-openmm.csv: tables listing the number and intensity of clashes within each 3D model
 * CA-rmsd-with-openmm.csv, CA-rmsd-without-openmm.csv: tables listing the peptide C-alpha RMSD value to the X-ray structure that it must reproduce.
These files were created using the scripts in the scripts/ directory located in the root directory of this dataset.
