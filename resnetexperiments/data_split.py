# Subselection dataloaders
import torch
from torch.utils.data import Subset


def weighted_split(dataset, weights, tvseed=1142):
    """ Consistent train / validation split
        both sampled according to the weights
    """
    targets = torch.tensor(dataset.targets)
    unique_targets, counts = torch.unique(targets, return_counts=True)

    # compute the total number that we will take from each bin
    weights = torch.as_tensor(weights / weights.max())
    limiting_size = counts[weights == 1.].min()

    sizes = (limiting_size * weights).int()

    val_inds = []
    train_inds = []

    for num_samples, target_val in zip(sizes, unique_targets):
        val_len = int(0.05*num_samples)
        train_len = int(0.95*num_samples)

        # note that we are using the seed in every index.
        # Not a huge problem, but could be improved.
        random_permutation = torch.randperm(num_samples.item(), generator=torch.Generator().manual_seed(10)) 

        target_locations = torch.where(targets == target_val)[0]
        shuffled_locations = target_locations[random_permutation]

        val_inds.append(shuffled_locations[0:val_len])
        train_inds.append(shuffled_locations[val_len:val_len+train_len])

    val_inds = torch.cat(val_inds)
    train_inds = torch.cat(train_inds)

    val_set = Subset(dataset, val_inds)
    train_set = Subset(dataset, train_inds)

    return train_set, val_set

