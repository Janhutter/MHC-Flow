The models in this directory were trained using commands like this:

  swiftmhc_run -b 16 -w 5 -1 1000 -2 100 train_dataset_for_fold_x.hdf5 valid_dataset_for_fold_x.hdf5 test_dataset_for_fold_x.hdf5 --disable-struct-loss

The datasets were preprocessed from the data under input-data/swiftmhc/ and in the file input-data/IEDB-BA-with-clusters.csv
