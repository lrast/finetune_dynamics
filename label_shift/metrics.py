# Adaptation metrics

import torch

from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassConfusionMatrix


def copula_density(model, test_set, prior):
    """ Frequency adjusted confusion matrix """
    model = model.to('mps')

    confusion_matrix = MulticlassConfusionMatrix(10)
    for imgs, targets in DataLoader(test_set, batch_size=128):
        preds = model.forward(imgs.to('mps')).max(1).indices.cpu()

        confusion_matrix.update(preds, targets)

    confusion_matrix = confusion_matrix.compute()

    assert (confusion_matrix.sum(1) == 1000).all()

    prior = prior / prior.sum()
    conditional_dist = (confusion_matrix / 1000) 

    output_dist = torch.as_tensor(prior, dtype=torch.float) @ conditional_dist
    return conditional_dist / output_dist
