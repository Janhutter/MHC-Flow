AlphaFold2-FineTune was run to produce models of 6057 pMHC-I cases.
These represent the 7726 BA datapoints from IEDB, but due to redundancy the number of models was less than the number of BA values.
The directory ba-models contains all models generated for this dataset.
The file ba-model-result.tsv contains the output PAE values for the models. These are supposed to correspond to BA scores and were used to measure AUC.
The file ba-model-timings.txt contains the output for the GNU time command on this AlphaFold2-FineTune run.
Divide the real time by 6057 to get the average time per model.

AlphaFold2-FineTune was run to produce models of 202 X-ray structures.
The directory xray-models contains all models generated for this dataset.
The directory xray-models-renamed contains the same models, but the residues have been given different chain identifiers, to separate MHC from peptide.
Chain M for MHC and P for peptide.
The file xray-model-result.tsv contains the output PAE values for the models.
The file xray-model-timings.txt contains the output for the bash shell time built-in on this AlphaFold2-FineTune run.
Divide the real time by 202 to get the average time per model.

Other files:
 * xray-models-CA-rmsd.csv: peptide C-alpha RMSD per model to the X-ray structures that it must reproduce
 * xray-models-chirality.csv: chiralities for each amino acid with a side chain
 * xray-models-omegas.csv: omega angle for every peptide bond between two residues
 * xray-models-ramachandran.csv: phi and psi angles for every residue
 * xray-models-renamed-clashes.csv: clashes observed per 3D model, between the peptide and the MHC or the peptide itself
 These files were created by the scripts under the scripts/ directory in the root of this dataset. However, for the script
'scripts/rmsd-calpha.bash' some adjustments needed to be made to correct for the obnormal residue numbering of these models.
