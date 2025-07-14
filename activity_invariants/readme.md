# Distribution shifts - and fixed-points under finetuning

## Experiment 1: finetuning on corrupted versions of CIFAR.

Results: negative. Optimal transport distance between models is indistinguishable between different datasets and different replicates on the same dataset. However, the model performance is also very similar between datasets, indicating that this may reflect a failure to learn corruption-specific features. 


