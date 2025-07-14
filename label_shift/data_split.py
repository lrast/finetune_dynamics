# Subselection dataloaders
import torch
from torch.utils.data import Subset


def consistent_weighted_split(dataset, weights, seed=1142):
    """ Consistent train / validation split
        both sampled according to the weights
    """
    targets = torch.tensor(dataset.targets)
    unique_targets, counts = torch.unique(targets, return_counts=True)

    indices_by_target = {target.item(): torch.where(targets == target)[0]
                         for target in unique_targets}
    # note that this uses the same random permutation for every target
    index_perm = {target.item(): torch.randperm(len(indices_by_target[target.item()]),
                                                generator=torch.Generator().manual_seed(seed))
                  for target in unique_targets}

    # compute the total number that we will take from each bin
    weights = torch.as_tensor(weights / weights.max())
    limiting_size = counts[weights == 1.].min()
    total_sizes = (limiting_size * weights).int()

    # take the correct number from every bin
    train_inds = []
    val_inds = []

    for i, target_value in enumerate(unique_targets):
        hard_train_val_cutoff = int(0.95 * counts[i])

        train_end = int(0.95 * total_sizes[i])
        val_end = int(0.05 * total_sizes[i])

        assert train_end <= hard_train_val_cutoff

        target_value = target_value.item()
        train_selection = index_perm[target_value][0:train_end]
        val_selection = index_perm[target_value][hard_train_val_cutoff:hard_train_val_cutoff+val_end]

        train_inds.extend(indices_by_target[target_value][train_selection])
        val_inds.extend(indices_by_target[target_value][val_selection])

    train_inds = list(map(int, train_inds))
    val_inds = list(map(int, val_inds))

    train_set = Subset(dataset, train_inds)
    val_set = Subset(dataset, val_inds)

    return train_set, val_set
