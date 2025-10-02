# trying out different resnet backbones

import torch
import wandb
import wilds

import pytorch_lightning as pl

from torch import nn
from torch.utils.data import DataLoader

from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights, resnet34, ResNet34_Weights, \
                               resnet50, ResNet50_Weights, resnet101, ResNet101_Weights


from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint


class BasicModel(pl.LightningModule):
    """ Resnet 18 followed by fully connected"""
    def __init__(self, backbone):
        super(BasicModel, self).__init__()
        self.save_hyperparameters()

        if backbone == 'resnet18':
            self.resnet = resnet18(ResNet18_Weights.DEFAULT)
        elif backbone == 'resnet34':
            self.resnet = resnet34(ResNet34_Weights.DEFAULT)
        elif backbone == 'resnet50':
            self.resnet = resnet50(ResNet50_Weights.DEFAULT)
        elif backbone == 'resnet101':
            self.resnet = resnet101(ResNet101_Weights.DEFAULT)
        else:
            raise Exception('unknown backbone')

        self.fc = nn.Linear(1000, 62)

        self.classification_loss = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.fc(self.resnet(x))

    def training_step(self, batch, batchind=None):
        x, y, _ = batch
        loss = self.classification_loss(self.forward(x), y)

        self.log('Train loss', loss)
        return loss

    def validation_step(self, batch, batch_ind=None):
        x, y, _ = batch
        outputs = self.forward(x)
        predictions = torch.argmax(outputs, axis=1)
        accuracy = (predictions == y).to(torch.float32).mean()
        
        loss = self.classification_loss(outputs, y)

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


def train_model(backbone):
    model = BasicModel(backbone)

    dataset = wilds.get_dataset(dataset="fmow", root_dir='/Users/luke/Datasets/')
    transform = transforms.Compose([transforms.ToTensor(), 
                                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                                    ])
    train_split = dataset.get_subset("train", transform=transform)
    val_split = dataset.get_subset("val", transform=transform)

    train_dl = DataLoader(train_split, batch_size=32,
                          shuffle=True, num_workers=4, persistent_workers=True)
    val_dl = torch.utils.data.DataLoader(val_split, batch_size=32,
                                         num_workers=4, persistent_workers=True)

    wandb.init(reinit=True, project='finetune')
    logger = WandbLogger(project='finetune')
    early_stopping = EarlyStopping(monitor="Val accuracy", mode="max", patience=5)
    checkpoint_callback = ModelCheckpoint(dirpath=f'models/wilds/{backbone}/',
                                          save_top_k=1,
                                          monitor="Val accuracy", mode='max')

    trainer = pl.Trainer(logger=logger, callbacks=[checkpoint_callback, early_stopping])
    trainer.fit(model, train_dl, val_dl)
    wandb.finish()


if __name__ == '__main__':
    for backbone in ['resnet101']:
        train_model(backbone)
