This directory contains the results of two attention weight evaluations by SwiftMHC.
Such output is given by SwiftMHC, when debug_attention_weights is set to True in config.py.

The subdirectory 2gtw-cluster4 contains the results for the structure 2gtw, peptide LAGIGILTV bound to MHC HLA-A*02:01.
The network model for cluster 4 was used to generate these.

The subdirectory 1hhk-cluster3 contains the results for the structure 1hhk, peptide LLFGYPVYV bound to MHC HLA-A*02:01.
The network model for cluster 3 was used to generate these.

Both subdirectories contain txt files with withspace separated weight matrices.
One row per peptide residue, one column per MHC residue.
The files are named so that the SwiftMHC block (iteration) number is embedded in the file name, preceded by a 'b'.
The head number is embedded in the file name, preceded by a 'h'.
