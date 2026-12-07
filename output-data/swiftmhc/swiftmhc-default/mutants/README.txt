The files named results-wt-cluster?.csv contain the SwiftMHC output per cluster.
Each file was output on the network model that was trained for this specific cluster.
The peptides in these files are all single amino acid changes to other peptides in the 7,726 BA dataset, represented by the
file named IEDB-BA-with-clusters.csv in the input data.

The file mutants.csv contains data about the mutants that were investigated. That is: peptide, allele, Kd/IC50 (as mut_value & wt_value).
The mutants and wild types come from the same dataset and a single amino acid swaps of each other.

The file ddG.csv is a table that holds the ΔΔG (mutant - wild-type) for every wild-type, mutant combination.
In this table, the mutant and wild type IDs correspond to the IDs in the file IEDB-BA-with-clusters.csv from the input data.
