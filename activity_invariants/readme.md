# Distribution shifts and fixed-points under finetuning

## Experiment set 0: finetuning dynamics of internal representations

Does optimal transport provide a good method for comparing internal neural network representations?

### Experiment 0.1: finetuning on corrupted versions of CIFAR.

Results: negative. Optimal transport distance between models is indistinguishable between different datasets and different replicates on the same dataset. However, the model performance is also very similar between datasets, indicating that this may reflect a failure to learn corruption-specific features. 


### Experiment 0.2: are different regions of the world represented differently?

(In the FMoW dataset)

Results: Positive. Different regions (subsets of the data) are represented differently in by a mixture-trained network.

### Experiment 0.3: Finetuning Resnet50 on subsets of FMoW

Fairly promising results. Generally self-distances seem smaller that other distances, although this is probably not significant and there are exceptions. That said, the effect seems to be of reasonable magnitude for the size of the finetuning effect.

### Experiment 0.4: hyper-parameter tuning for FMoW performance

Little improvement, although data augmentations seems helpful. The 60% in-distribution performance is comparable to previous results.

### Experiment 0.5: Application to a simplified FMoW task with only 10 categories

Surprisingly low performance still, ~75%. Distance between models are best for finetuning by: 1) pretrain on all data, 2) finetune the bottom on specific regions. That said, they are still not great: we get minor but, not major specialization in terms of accuracy, and still a good amount of overlap in distance measures.

These results are weakened by the fact that the task is challenging (low network performance, but this matches state of the art.)
