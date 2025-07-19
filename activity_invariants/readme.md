# Distribution shifts - and fixed-points under finetuning

## Experiment 1: finetuning on corrupted versions of CIFAR.

Results: negative. Optimal transport distance between models is indistinguishable between different datasets and different replicates on the same dataset. However, the model performance is also very similar between datasets, indicating that this may reflect a failure to learn corruption-specific features. 


## Experiment 2: are different regions of the world represented differently?

(In the FMoW dataset)

Results: Positive. Different regions (subsets of the data) are represented differently in by a mixture-trained network.

## Experiment 3: Finetuning Resnet50 on subsets of FMoW

Fairly promising results. Generally self-distances seem smaller that other distances, although this is probably not significant and there are exceptions. That said, the effect seems to be of reasonable magnitude for the size of the finetuning effect. e





