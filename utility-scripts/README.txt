All chirality measurements in this dataset were done using the script 'measure_chirality.py'.
All clash measurements on the peptide structures in this dataset were done using the script 'measure_clashes.py'.
All omega angle measurements in this dataset were done using the script 'measure_omega_angles.py'.
All psi and phi angles in this dataset were measured using the script 'measure_ramachandran_angles.py'.

All C-alpha RMSD calculations in this dataset were done using the script 'rmsd-calpha.bash', using X-ray structures as reference.
In cases where the chain identifiers were not M (for MHC) and P (for peptide), we adjusted the script.

Point mutations were detected in the data using the script 'find_mutations.py'.
The corresponding ΔΔG values were calculated using the script 'get_ddG.py'.

The script 'tmalign_all_against_all.py' was used in the analysis to use TM-align to compare every MHC X-ray structure to every other MHC X-ray structure to get the RMSD values.
