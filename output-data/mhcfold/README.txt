This directory contains the output data from MHCfold.

The subdirectory results-xray contains all MHCfold models, made to reproduce X-ray structures.
The file xray.time.txt contains the output of the GNU time command on the MHCfold run for reproducing the X-ray data.

The file ba_classification_results.csv contains the BA scores, output for the 7726 BA input cases.
The file ba.time.txt contains the output of the GNU time command on the MHCfold run for generating the BA scores.

Other files:
 * results-xray/CA-rmsds-full-relaxed.csv: table with peptide C-alpha RMSD per model to the X-ray structure it must reproduce
 * results-xray/clashes_full_relaxed.csv: table of clashes per model between the peptide and the MHC or the peptide itself
 * results-xray/ramachandran_full_relaxed.csv: phi and psi angles per residue
 * results-xray/omegas_full_relaxed.csv: omega angles per peptide bond between two residues
 * results-xray/chirality_full_relaxed.csv: chirality of each amino acid with a side chain
These files were created by the scripts under the scripts/ directory in the root of this dataset, but changes were made to the script
'rmsd-calpha.bash' because the MHCfold models have different chain identifiers: A & B instead of M & P
