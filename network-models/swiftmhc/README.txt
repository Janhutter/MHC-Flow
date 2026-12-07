# SwiftMHC NETWORK MODELS

This directory contains the SwiftMHC (PyTorch) network models.
The software was trained 30 times for 3 different configurations and 10 different folds.

Default mode:
swiftmhc-default/model-for-fold-2.pth
swiftmhc-default/model-for-fold-1.pth
swiftmhc-default/model-for-fold-6.pth
swiftmhc-default/model-for-fold-0.pth
swiftmhc-default/model-for-fold-4.pth
swiftmhc-default/model-for-fold-7.pth
swiftmhc-default/model-for-fold-8.pth
swiftmhc-default/model-for-fold-3.pth
swiftmhc-default/model-for-fold-5.pth
swiftmhc-default/model-for-fold-9.pth

With BA loss disabled during training/validation:
swiftmhc-ba-disabled/model-for-fold-2.pth
swiftmhc-ba-disabled/model-for-fold-1.pth
swiftmhc-ba-disabled/model-for-fold-6.pth
swiftmhc-ba-disabled/model-for-fold-0.pth
swiftmhc-ba-disabled/model-for-fold-4.pth
swiftmhc-ba-disabled/model-for-fold-7.pth
swiftmhc-ba-disabled/model-for-fold-8.pth
swiftmhc-ba-disabled/model-for-fold-3.pth
swiftmhc-ba-disabled/model-for-fold-5.pth
swiftmhc-ba-disabled/model-for-fold-9.pth

With Structural losses (i.e. FAPE, torsion, violations) disabled during training:
swiftmhc-structure-disabled/model-for-fold-2.pth
swiftmhc-structure-disabled/model-for-fold-1.pth
swiftmhc-structure-disabled/model-for-fold-6.pth
swiftmhc-structure-disabled/model-for-fold-0.pth
swiftmhc-structure-disabled/model-for-fold-4.pth
swiftmhc-structure-disabled/model-for-fold-7.pth
swiftmhc-structure-disabled/model-for-fold-8.pth
swiftmhc-structure-disabled/model-for-fold-3.pth
swiftmhc-structure-disabled/model-for-fold-5.pth
swiftmhc-structure-disabled/model-for-fold-9.pth

The README files in the subdirectories provide details about the specific models.

The model stored as final-model-trained-on-everything.pth is trained on the entire 8k HLA-A*02:01 9-mer dataset.
