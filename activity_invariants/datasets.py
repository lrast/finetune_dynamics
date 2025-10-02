import wilds
import torch

from torch.utils.data import Dataset


class SmallFMoW(Dataset):
    """ Small version of the fmow dataset with only 10 categories """
    def __init__(self, split, transform=None, region=None):
        super(SmallFMoW, self).__init__()

        full_dataset = wilds.get_dataset(dataset="fmow", root_dir='/Users/luke/Datasets/')

        self.split = split
        self.data = full_dataset.get_subset(split, transform=transform)
        self.category_ids = [1, 11, 15, 22, 29, 30, 36, 42, 47, 54]
        self.category_decode = {val: ind for ind, val in enumerate(self.category_ids)}

        # select datapoints in the relevant categories
        y_array = self.data.y_array
        selector = torch.zeros(y_array.shape, dtype=bool)

        if region is None:
            region_select = torch.ones(y_array.shape, dtype=bool)
        else:
            region_select = (self.data.metadata_array[:, 0] == region)

        for category in self.category_ids:
            selector = (selector | ((y_array == category) & region_select))
        self.selector = selector
        self.inds = torch.where(selector)[0]

        # easy access to the metadata
        self.y_array = self.data.y_array[self.inds].apply_(lambda y: self.category_decode[y])
        self.metadata_array = self.data.metadata_array[self.inds]
        
    def __len__(self):
        return len(self.inds)

    def __getitem__(self, idx):
        baseline = self.data[self.inds[idx]]

        return baseline[0], torch.tensor(self.category_decode[baseline[1].item()]), \
               baseline[2]


class CoarseFMoW(object):
    """CoarseFMoW: Easier version of FMoW made by grouping
        easily confused labels together

        see the notebook 0.4-merge_categories for details of the grouping
    """
    def __init__(self, split, transform=None, region=None):
        super(CoarseFMoW, self).__init__()

        full_dataset = wilds.get_dataset(dataset="fmow", root_dir='/Users/luke/Datasets/')

        self.split = split
        self.data = full_dataset.get_subset(split, transform=transform)

        self.old_to_new_ind ={0: 3, 1: 1, 2: 1, 3: 3, 4: 8, 5: 1, 6: 1, 7: 1, 8: 1,
                              9: 1, 10: 1, 11: 8, 12: 0, 13: 1, 14: 1, 15: 1, 16: 1,
                              17: 1, 18: 0, 19: 1, 20: 1, 21: 1, 22: 0, 23: 1, 24: 1,
                              25: 3, 26: 0, 27: 6, 28: 4, 29: 1, 30: 1, 31: 3, 32: 1,
                              33: 4, 34: 1, 35: 9, 36: 1, 37: 1, 38: 3, 39: 1, 40: 1,
                              41: 0, 42: 1, 43: 0, 44: 0, 45: 3, 46: 1, 47: 6, 48: 1,
                              49: 5, 50: 2, 51: 7, 52: 2, 53: 4, 54: 5, 55: 1, 56: 2,
                              57: 9, 58: 2, 59: 2, 60: 4, 61: 6}

        make_new = lambda y: self.old_to_new_ind[y]

        if region is None:
            region_select = torch.ones(self.data.metadata_array.shape[0], dtype=bool)
        else:
            region_select = (self.data.metadata_array[:, 0] == region)

        self.inds = torch.where(region_select)[0]

        # easy access to the metadata
        self.y_array = self.data.y_array[self.inds].apply_(make_new)
        self.metadata_array = self.data.metadata_array[self.inds]
        self.metadata_array[:, 2].apply_(make_new)

    def __len__(self):
        return len(self.inds)

    def __getitem__(self, idx):
        baseline = self.data[self.inds[idx]]

        return baseline[0], torch.tensor(self.old_to_new_ind[baseline[1].item()]), \
               baseline[2]
