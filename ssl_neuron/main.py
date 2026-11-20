import os
import random
import numpy as np
import torch
import json
import argparse
import wandb
from ssl_neuron.train import Trainer
from ssl_neuron.graphdino import create_model
from ssl_neuron.datasets import build_dataloader

parser = argparse.ArgumentParser()
parser.add_argument('--config', help='Path to config file.', type=str, default='./configs/config.json')
parser.add_argument('--wandb_entity', help='W&B team or user.', type=str, default='ecker-lab')
parser.add_argument('--wandb_project', help='W&B project name.', type=str, default='graphdino')
parser.add_argument('--run_name', help='W&B run name.', type=str, default=None)
parser.add_argument('--seed', help='Random seed (overrides config).', type=int, default=None)
parser.add_argument('--ckpt_dir', help='Checkpoint folder (overrides config).', type=str, default=None)



def main(args):
    # load config
    config = json.load(open(args.config))

    # seed: command line overrides config; saved in config so W&B records it
    if args.seed is not None:
        config['trainer']['seed'] = args.seed
    seed = config['trainer']['seed']
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)  # seeds CPU + GPU; DataLoader + numpy seeds (the y-rotation uses numpy via scipy)
        
    # checkpoint folder: command line overrides config; created if missing
    if args.ckpt_dir is not None:
        config['trainer']['ckpt_dir'] = args.ckpt_dir
    os.makedirs(config['trainer']['ckpt_dir'], exist_ok=True)


    # start W&B run (set WANDB_MODE=offline or disabled to skip uploading)
    wandb.init(entity=args.wandb_entity, project=args.wandb_project,
               name=args.run_name, config=config)
    
    # load data
    print('Loading dataset: {}'.format(config['data']['class']))
    train_loader, val_loader = build_dataloader(config)

    # build model 
    model = create_model(config)
    trainer = Trainer(config, model, [train_loader, val_loader])

    print('Start training.')
    trainer.train()
    wandb.finish()
    print('Done.')


if __name__ == '__main__':    
    args = parser.parse_args()
    main(args)