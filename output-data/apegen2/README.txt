This directory contains the output of APE-Gen 2.0 when it was reproducing the 202 X-ray structures.

The subdirectories are named after the PDB ID of the X-ray structures that were reproduced and contain the output data.
Files in these directories named successful_conformations_statistics.csv contain the energy values for each generated model.
These files identify the number of the model. The actual model is stored in a file named results/6_final_conformations/pMHC_xxxx.pdb,
where xxxx is the number.

The time for Ape-Gen 2.0 to complete each model is stored in files named like 1XXX-time.txt, where 1XXX is the corresponding PDB ID.
This time was measured using the GNU time command.

The directory best contains the best model, according to the energy scores.
We adjusted the chain identifiers to have M for MHC and P for peptide.

Other files:
 * best-models-CA-rmsds.csv: table of the peptide C-alpha RMSD per best model to the X-ray structure it must reproduce
 * best-models-chirality.csv: table of chiralities for each residue with a side chain
 * best-models-clashes.csv: table of clashes per best model between the peptide and itself or the MHC
 * best-models-omegas.csv: table of omega angles per peptide bond between two residues
 * best-models-ramachandran.csv: table of phi and psi angles per residue
These files were created by the scripts under the scripts/ directory in the root of this dataset.
