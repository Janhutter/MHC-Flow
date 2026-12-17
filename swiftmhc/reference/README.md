# SwiftMHC reference code

This directory contains the predictor, preprocessing, loss, and early stopping
code from the public [SwiftMHC training repository](https://github.com/rooshutter/swiftmhc/tree/e2fd18ae3929eca82908cd016ccc89cda0ec42eb).
The model dimensions and parameter layout match the released 8K checkpoints.

The integration exposes the dataset's structural encoder to in-memory X-ray
records and masks affinity loss when an experimental record has no binding
measurement. The predictor uses the original relative position function from
[position-encoding 1.0.0](https://github.com/X-lab-3D/position-encoding) through
a local import. An unused OpenFold data-pipeline import was removed to support
the workspace's NumPy version. The original license and notices accompany the
source.
