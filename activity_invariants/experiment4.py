# Experiment 4: hyperparameter sweep to improve the accuracy of the initial training

import torch
import wandb
import wilds

import pytorch_lightning as pl

from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler, RandomSampler, Sampler

from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint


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
                nn.Linear(1000, 62)
            )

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
        lr = self.hparams.lr
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        return optimizer


class RandomRightAngleRotation:
    def __call__(self, img):
        k = torch.randint(4, (1,))[0]
        return torch.rot90(img, k, [1, 2])


class BalanceResampler(Sampler):
    """ resample the dataset until
        1. class frequencies are balanced
        2. all samples are used at least once.
     """
    def __init__(self, dataset, generator=None):
        self.generator = generator or torch.Generator()


def make_dataloaders(**config):
    """ Make dataloaders with data augmentations """
    dataset = wilds.get_dataset(dataset="fmow", root_dir='/Users/luke/Datasets/')

    transforms_baseline = [T.ToTensor(), 
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                           ]

    if config['has_rotations']:
        train_transform = T.Compose(transforms_baseline+[RandomRightAngleRotation()])
    else:
        train_transform = T.Compose(transforms_baseline)

    val_transform = T.Compose(transforms_baseline)

    train_split = dataset.get_subset("train", transform=train_transform)
    val_split = dataset.get_subset("val", transform=val_transform)

    if config['frequency_resample']:
        # guaranteed to return in sorted order
        values, counts = train_split.y_array.unique(return_counts=True)
        weights = (100. / counts)

        element_weights = torch.tensor([weights[t] for t in train_split.y_array])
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


def train_model(model, train_dl, val_dl, runid):
    """ Run model training. Return best achieved validation error """
    logger = WandbLogger(project='finetune')
    early_stopping = EarlyStopping(monitor="Val accuracy", mode="max", patience=6)
    checkpoint_callback = ModelCheckpoint(dirpath=f'models/screen/{runid}',
                                          save_top_k=1,
                                          monitor="Val accuracy", mode='max')

    trainer = pl.Trainer(logger=logger,
                         callbacks=[checkpoint_callback, early_stopping])
    trainer.fit(model, train_dl, val_dl)

    return trainer


project = 'finetune'


def sweep_step():
    # initialize from the previous general purpose trained model.
    with wandb.init(project=project) as run:
        config = run.config
        model = SweepModel(**config)

        train_dl, val_dl = make_dataloaders(**config)
        train_model(model, train_dl, val_dl, run.id)


sweep_cfg_all = {
    "project": "finetune",
    "name": "baseline_sweep",
    "method": "random",
    "metric": {"goal": "maximize", "name": 'Val accuracy'},
    "parameters": {
        "lr": {"min": 1E-5, "max": 1E-3},
        "num_layers": {"values": [1, 2, 3]},
        "dropout": {"min": 0., "max": 0.8},
        "batch_size": {"values": [16, 32, 64, 128]},

        "has_rotations": {"values": [True, False]},
        "frequency_resample": {"values": [True, False]}
    },
}


if __name__ == '__main__':
    task = 'trial'

    if task == 'sweep_all':
        sweep_id = wandb.sweep(sweep=sweep_cfg_all, project=project)
        wandb.agent(sweep_id, function=sweep_step, count=16)
    elif task == 'trail':
        pass

