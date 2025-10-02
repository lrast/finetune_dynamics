# Resenet finetuning experiments for label shift:

## Goal:
Find deviations from optimal behavior induced by implicit constraints in a neural network, either due to pretraining or to network structure.

Context: resnet50 for CIFAR 10 under label shift.

## Do different fine-tuning approaches result in noticable deviations from an information maximizing channel?

Ans: no, they do not. 

## Important Notes:
I find little impact of sample-weighted training, but significant impact from training with smaller subsamples of the training data. This is consistent with previous observations.
