# Script for experiment 1 training: train the network on a variety of different
# noise conditions.

import numpy as np
import torch
import wandb
import glob

import pytorch_lightning as pl

from torch import nn
from torch.utils.data import TensorDataset, random_split, DataLoader

from torchvision.models import resnet18, ResNet18_Weights
from torchvision.datasets import CIFAR10
from torchvision import transforms

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from activity_tracking import ActivityRecorder


class BasicModel(pl.LightningModule):
    """ Resnet 18 followed by fully connected"""
    def __init__(self):
        super(BasicModel, self).__init__()
        self.resnet = resnet18(ResNet18_Weights.DEFAULT)
        self.fc = nn.Linear(1000, 10)

        self.classification_loss = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.fc(self.resnet(x))

    def training_step(self, batch, batchind=None):
        x, y = batch
        loss = self.classification_loss(self.forward(x), y)

        self.log('Train loss', loss)
        return loss

    def validation_step(self, batch, batch_ind=None):
        x, y = batch
        outputs = self.forward(x)
        predictions = torch.argmax(outputs, axis=1)
        accuracy = (predictions == y).to(torch.float32).mean()
        
        loss = self.classification_loss(outputs, y)
        self.log('Val loss', loss)
        self.log('Val accuracy', accuracy)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer


def load_corrupted(name, severity=5, root_dir='/Users/luke/Datasets'):
    """ Load data with specific synthetic corruption """

    transform = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    if name == 'none':
        cifar_vanilla = CIFAR10(root=root_dir, train=False,
                                transform=transforms.Compose(
                                            [transforms.ToTensor(),
                                             transform])
                                )

        targets = cifar_vanilla.targets
        selection = cifar_vanilla.data / 256

    else:
        full_data = np.load(f'{root_dir}/CIFAR-10-C/{name}.npy') / 256

        selection = full_data[10000*(severity - 1):10000*severity]
        targets = np.load(f'{root_dir}/CIFAR-10-C/labels.npy'
                          )[10000*(severity - 1):10000*severity]
        
    outputs = transform(torch.as_tensor(selection).permute([0, 3, 1, 2]).to(torch.float32))

    return TensorDataset(outputs,
                         torch.as_tensor(targets)
                         )


def train_model(corruption_name, seed):
    model = BasicModel()

    dataset = load_corrupted(corruption_name)
    split_gen = torch.Generator().manual_seed(seed)

    train_split, val_split = random_split(dataset, (0.90, 0.1), generator=split_gen)
    train_dl = DataLoader(train_split, batch_size=32,
                          shuffle=True, num_workers=4, persistent_workers=True)
    val_dl = torch.utils.data.DataLoader(val_split, batch_size=32,
                                         num_workers=4, persistent_workers=True)

    wandb.init(reinit=True, project='finetune')
    logger = WandbLogger(project='finetune')
    early_stopping = EarlyStopping(monitor="Val accuracy", mode="max", patience=5)
    checkpoint_callback = ModelCheckpoint(dirpath=f'models/corruption_{corruption_name}/seed_{seed}/',
                                          save_top_k=1,
                                          monitor="Val accuracy", mode='max')

    trainer = pl.Trainer(logger=logger, callbacks=[checkpoint_callback, early_stopping])
    trainer.fit(model, train_dl, val_dl)
    wandb.finish()


if __name__ == '__main__':
    step = 2

    corruption_names = ['none', 'gaussian_noise', 'contrast', 'impulse_noise', 'gaussian_blur']
    seeds = [10, 20, 42, 55]
    
    # model training
    if step == 0:    
        for seed in seeds:
            for corruption in corruption_names:
                train_model(corruption, seed)

    # data collection
    if step == 1:
        for seed in seeds:
            for model_corruption in corruption_names:
                ckpt = glob.glob(f'models/corruption_{model_corruption}/seed_{seed}/*')[0]
                model = BasicModel.load_from_checkpoint(ckpt)
                model.to('mps')

                for data_corruption in corruption_names:
                    data_dir = f'data/modelcorruption_{model_corruption}/seed_{seed}/datacorruption_{data_corruption}/'
                    recorder = ActivityRecorder(model, ['resnet.layer2'], data_dir, num_per_file=10000)
                    dl = DataLoader(load_corrupted(data_corruption), batch_size=128)
                    for batch in iter(dl):
                        _ = model.forward(batch[0].to('mps'))
                    recorder.close()

                del model
                torch.mps.empty_cache()

    # comparing representation under different levels of corruption
    if step == 2:
        data_corruption = 'impulse_noise'
        model_corruption = 'none'
        seed = 10

        ckpt = glob.glob(f'models/corruption_{model_corruption}/seed_{seed}/*')[0]
        model = BasicModel.load_from_checkpoint(ckpt)
        model.to('mps')

        for severity in range(1, 6):
            save_dir = f'data/corruption_baseline/severity_{severity}'
            recorder = ActivityRecorder(model, ['resnet.layer2'], save_dir, num_per_file=10000)

            dl = DataLoader(load_corrupted(data_corruption, severity=severity), batch_size=128)
            for batch in iter(dl):
                _ = model.forward(batch[0].to('mps'))

            recorder.close()



