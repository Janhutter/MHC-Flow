# MHCflurry NETWORK MODELS

This directory contains all the network models, trained by MHCflurry.
See input-data directory for the input data tables. (train_foldx.csv, valid_foldx.csv, BA-clusterx.csv)

mhcflurry-hyperparameters.yaml contains the MHCflurry settings that were used.

The directories named "train_" contain the models resulting from training.
The directories named "valid_" contain the models resulting from model selection on a validation set.

## MHCflurry model training for fold x

```
  mhcflurry-class1-train-allele-specific-models --data train_foldx.csv  --out-models-dir mhcflurry/train-foldx --hyperparameters mhcflurry-hyperparameters.yaml
```

## MHCflurry model selection for fold x

```
  mhcflurry-class1-select-allele-specific-models --models-dir train-foldx  --out-models-dir valid-foldx --data valid_foldx.csv
```

## MHCflurry model use for cluster x

```
  mhcflurry-predict BA-clusterx.csv --out result-clusterx.csv --models valid-foldx
```
