# finetuning resnet50 models on different region data.

import torch
import wandb
import wilds
import safetensors

import pytorch_lightning as pl

from torch import nn

from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from wilds.common.data_loaders import get_train_loader
from wilds.common.grouper import CombinatorialGrouper


class BasicModel(pl.LightningModule):
    """ Resnet 50 followed by fully connected"""
    def __init__(self, region_number):
        super(BasicModel, self).__init__()
        self.save_hyperparameters()
        self.region_number = region_number

        self.resnet = resnet50(ResNet50_Weights.DEFAULT)
        self.fc = nn.Linear(1000, 62)

        self.classification_loss = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.fc(self.resnet(x))

    def training_step(self, batch, batchind=None):
        x, y, metadata = batch

        if (metadata[:, 0] != self.region_number).any():
            return None

        loss = self.classification_loss(self.forward(x), y)

        self.log('Train loss', loss)
        return loss

    def validation_step(self, batch, batch_ind=None):
        x, y, metadata = batch

        outputs = self.forward(x)
        predictions = torch.argmax(outputs, axis=1)
        accuracy = (predictions == y).to(torch.float32).mean()

        loss = self.classification_loss(outputs, y)

        if (metadata[:, 0] != self.region_number).any():
            self.log('OOD accuracy', accuracy)
        else:
            self.log('Val loss', loss)
            self.log('Val accuracy', accuracy)

    def test_step(self, batch, batch_ind=None):
        x, y, metadata = batch
        outputs = self.forward(x)
        predictions = torch.argmax(outputs, axis=1)
        accuracy = (predictions == y).to(torch.float32).mean()
        self.log("accuracy_all", accuracy)

        if len(metadata[:, 0].unique() == 1):
            group = metadata[0, 0].item()
            self.log(f'accuracy_{group}', accuracy)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=3e-4)
        return optimizer


def train_model(region_number):
    # initialize from the previous general purpose trained model.
    model = BasicModel(region_number)
    weights = safetensors.torch.load_file('models/wilds_ft/initial.safetensors')

    model.load_state_dict(weights)

    dataset = wilds.get_dataset(dataset="fmow", root_dir='/Users/luke/Datasets/')
    transform = transforms.Compose([transforms.ToTensor(), 
                                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                                    ])
    train_split = dataset.get_subset("train", transform=transform)
    val_split = dataset.get_subset("val", transform=transform)

    grouper = CombinatorialGrouper(dataset, ['region'])
    train_dl = get_train_loader(
                             "group", train_split, grouper=grouper, n_groups_per_batch=1,
                             batch_size=32, num_workers=4, persistent_workers=True
                        )
    val_dl = get_train_loader(
                             "group", val_split, grouper=grouper, n_groups_per_batch=1,
                             batch_size=32, num_workers=4, persistent_workers=True
                        )

    wandb.init(reinit=True, project='finetune')
    logger = WandbLogger(project='finetune')
    early_stopping = EarlyStopping(monitor="Val accuracy", mode="max", patience=5)
    checkpoint_callback = ModelCheckpoint(dirpath=f'models/wilds_ft_rep/region_{region_number}/',
                                          save_top_k=1,
                                          monitor="Val accuracy", mode='max')

    trainer = pl.Trainer(logger=logger, callbacks=[checkpoint_callback, early_stopping])
    trainer.fit(model, train_dl, val_dl)
    wandb.finish()


if __name__ == '__main__':
    step = 0
    if step == 0:
        for region in range(6):
            train_model(region)

    if step == 1:
        pass



