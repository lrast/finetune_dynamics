# Experiment 5: pretrain and finetune experiments for a simplified, 10 class FMoW

import torch
import wandb

import pytorch_lightning as pl

from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler, RandomSampler

from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from datasets import SmallFMoW


class SweepModel(pl.LightningModule):
    """ Sweeping  """
    def __init__(self, **config):
        super(SweepModel, self).__init__()

        self.save_hyperparameters()
        self.resnet = resnet50(ResNet50_Weights.DEFAULT)

        self.fc = nn.Sequential( 
                *[layer for i in range(self.hparams.num_layers-1)
                  for layer in [nn.Linear(1000, 1000), 
                                nn.Dropout(p=self.hparams.dropout),
                                nn.ReLU()
                                ]],
                nn.Linear(1000, 10)
            )

        self.classification_loss = nn.CrossEntropyLoss()

        if config.get('ft', False):
            # load saved weights
            weights = torch.load('models/wilds_simple/resample_qea0rwv9/epoch=11-step=10440.ckpt',
                                 weights_only=True)['state_dict']
            self.load_state_dict(weights)

            # freeze weights above layer 2:
            for module in [self.fc, self.resnet.fc, self.resnet.layer4, self.resnet.layer3]:
                params = list(module.parameters())
                for p in params:
                    p.requires_grad = False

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
        lr = self.hparams.lr
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        return optimizer


class RandomRightAngleRotation:
    def __call__(self, img):
        k = torch.randint(4, (1,))[0]
        return torch.rot90(img, k, [1, 2])


def make_dataloaders(**config):
    """ Make dataloaders with data augmentations """

    transforms_baseline = [T.ToTensor(), 
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                           ]

    if config['has_rotations']:
        train_transform = T.Compose(transforms_baseline+[RandomRightAngleRotation()])
    else:
        train_transform = T.Compose(transforms_baseline)

    val_transform = T.Compose(transforms_baseline)

    print('region: ', config.get('region', None))
    train_split = SmallFMoW("train", transform=train_transform, region=config.get('region', None))
    val_split = SmallFMoW("val", transform=val_transform, region=config.get('region', None))

    if config['frequency_resample']:
        values, counts = train_split.y_array.unique(return_counts=True)
        value_to_ind = {val.item(): ind for ind, val in enumerate(values)}

        weights = (100. / counts)

        element_weights = torch.tensor([weights[value_to_ind[t.item()]]
                                        for t in train_split.y_array])
        train_sampler = WeightedRandomSampler(element_weights, len(element_weights))

    else:
        train_sampler = RandomSampler(train_split, replacement=False)

    train_dl = DataLoader(train_split, num_workers=4, persistent_workers=True,
                          batch_size=config['batch_size'],
                          sampler=train_sampler
                          )

    val_dl = DataLoader(val_split, num_workers=4, persistent_workers=True,
                        batch_size=64,
                        )

    return train_dl, val_dl


def train_model(model, train_dl, val_dl, name=''):
    """ Run model training. Return best achieved validation error """
    with wandb.init(project='finetune', reinit=True) as run:
        logger = WandbLogger(project='finetune')
        early_stopping = EarlyStopping(monitor="Val accuracy", mode="max", patience=6)
        checkpoint_callback = ModelCheckpoint(dirpath=f'models/wilds_simple/{name}{run.id}',
                                              save_top_k=1,
                                              monitor="Val accuracy", mode='max')

        trainer = pl.Trainer(logger=logger,
                             callbacks=[checkpoint_callback, early_stopping])
        trainer.fit(model, train_dl, val_dl)


if __name__ == '__main__':
    task = 'sweep_ft'
    if task == 'initial':
        manual_cfg = {
            'lr': 3E-4,
            'num_layers': 2,
            'dropout': 0.1,
            'batch_size': 32,
            'has_rotations': True,
            'frequency_resample': False
        }

        model = SweepModel(**manual_cfg)
        train_dl, val_dl = make_dataloaders(**manual_cfg)
        train_model(model, train_dl, val_dl, name='baseline_')

        manual_cfg = {
            'lr': 3E-4,
            'num_layers': 2,
            'dropout': 0.1,
            'batch_size': 32,
            'has_rotations': True,
            'frequency_resample': True
        }

        model = SweepModel(**manual_cfg)
        train_dl, val_dl = make_dataloaders(**manual_cfg)
        train_model(model, train_dl, val_dl, name='resample_')

    elif task == 'sweep':
        for region in range(5):
            cfg = {
                'lr': 3E-4,
                'num_layers': 2,
                'dropout': 0.1,
                'batch_size': 32,
                'has_rotations': True,
                'frequency_resample': True
            }

            model = SweepModel(**cfg)
            train_dl, val_dl = make_dataloaders(**cfg, region=region)
            train_model(model, train_dl, val_dl, name=f'regionft_{region}_')

    elif task == 'sweep_ft':
        for region in range(5):
            cfg = {
                'lr': 3E-4,
                'num_layers': 2,
                'dropout': 0.1,
                'batch_size': 32,
                'has_rotations': True,
                'frequency_resample': True,
                'ft': True
            }

            model = SweepModel(**cfg)
            train_dl, val_dl = make_dataloaders(**cfg, region=region)
            train_model(model, train_dl, val_dl, name=f'regionft_frombaseline_{region}_')
