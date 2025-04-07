# stable model versions

import torch
import torchvision
import pytorch_lightning as pl

from torch import nn
from collections import OrderedDict


class ResNet_ft(pl.LightningModule):
    """ Resnet model for finetuning on CIFAR10

        Includes facilities to load backbone and freeze weights 
    """
    def __init__(self, backbone=False, to_freeze=[]):
        super(ResNet_ft, self).__init__()

        self.model = nn.Sequential(
                OrderedDict([
                    ('resnet', torchvision.models.resnet34()),
                    ('fc', nn.Linear(1000, 10))
                ])
            )
        
        if backbone:
            self.load_weights(backbone)
        if to_freeze:
            # freeze the top weights of the network
            self.freeze_layers(to_freeze)

        self.loss = nn.CrossEntropyLoss()

    def load_weights(self, ckpt):
        """ load weights from the checkpoint """
        weights = torch.load(ckpt, weights_only=True)
        self.load_state_dict(weights['state_dict'])

    def freeze_layers(self, layer_names):
        """ set requires_grad to false on named layers """
        modules = dict(self.named_modules())

        for key in layer_names:
            for param in modules[key].parameters():
                param.requires_grad = False

    def forward(self, xs):
        return self.model.forward(xs)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1E-3)

    def training_step(self, batch, batch_idx):
        imgs, targets = batch

        predictions = self.forward(imgs)
        loss = self.loss(predictions, targets)
        self.log("train_loss", loss.item())
        return loss

    def validation_step(self, batch, batch_idx):
        imgs, targets = batch

        predictions = self.forward(imgs)
        loss = self.loss(predictions, targets)

        accuracy = (predictions.max(1).indices == targets).sum() / predictions.shape[0]
        
        self.log("val_loss", loss.item())
        self.log("val_accuracy", accuracy.item())
