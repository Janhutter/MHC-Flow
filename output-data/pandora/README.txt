This directory contains the output from PANDORA when it was made to reproduce all 202 X-ray structures.
The subdirectories are named by the PDB ID of each X-ray structure that was modeled. Inside these directories,
the output data can be found. The file molpdf_DOPE.tsv tells which output models (pdb files) in this directory have the lowest
energy scores (molpdf or DOPE).

timings.txt contains the output of the bash time command for all models together. Divide this by 202 to get the average time.

The directory best contains the best model, according to the energy scores.

Other files:
 * best-models-CA-rmsds.csv: table of the peptide C-alpha RMSD per best model to the X-ray structure it must reproduce
 * best-models-chirality.csv: table of chiralities for each residue with a side chain
 * best-models-clashes.csv: table of clashes per best model between the peptide and itself or the MHC
 * best-models-omegas.csv: table of omega angles per peptide bond between two residues
 * best-models-ramachandran.csv: table of phi and psi angles per residue
These files were created using the scripts in the scripts/ directory in the root of this dataset
