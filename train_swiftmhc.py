"""Train or evaluate standalone SwiftMHC on an MHC-Flow benchmark split."""

import argparse
import logging
from pathlib import Path

import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from swiftmhc.reference.config import config as model_config
from swiftmhc.reference.loss import get_calpha_rmsd, get_loss
from swiftmhc.reference.modules.predictor import Predictor
from swiftmhc.reference.tools.train import EarlyStopper
from swiftmhc.training_data import SwiftMHCTrainingDataset


def run_epoch(model, loader, device, fine_tune, optimizer=None, report_rmsd=False):
    model.train(optimizer is not None)
    loss_sum = 0.0
    count = 0
    rmsds = {}
    xray_rmsds = []
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = {
                key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            if optimizer is not None:
                optimizer.zero_grad()
            output = model(batch)
            loss = get_loss(
                model_config.model_type, output, batch,
                affinity_tune=True, fape_tune=True, torsion_tune=True, fine_tune=fine_tune,
            )['total']
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite SwiftMHC loss for samples {batch["ids"]}')
            if optimizer is not None:
                loss.backward()
                clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

            count += len(batch['ids'])
            loss_sum += loss.item() * len(batch['ids'])
            if report_rmsd:
                batch_rmsds = get_calpha_rmsd(output, batch)
                rmsds.update(batch_rmsds)
                unlabeled = (~batch['affinity_valid']).tolist()
                xray_rmsds.extend(
                    batch_rmsds[name] for name, no_affinity in zip(batch['ids'], unlabeled)
                    if no_affinity and name in batch_rmsds
                )

    metrics = {'loss': loss_sum / count}
    if rmsds:
        metrics['mean_binder_ca_rmsd'] = sum(rmsds.values()) / len(rmsds)
    if xray_rmsds:
        metrics['mean_xray_ca_rmsd'] = sum(xray_rmsds) / len(xray_rmsds)
        metrics['xray_count'] = len(xray_rmsds)
    return metrics


def train(model, train_loader, valid_loader, device, config, output):
    # SwiftMHC keeps Adam's state across phases and reloads the phase's best weights.
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    for phase, max_epochs in enumerate(config['phase_epochs'], start=1):
        if max_epochs == 0:
            continue
        fine_tune = phase == 2
        early_stop = EarlyStopper(patience=config['patience'])
        best_loss = float('inf')
        checkpoint = output / f'best-phase-{phase}.pth'
        for epoch in range(1, max_epochs + 1):
            training = run_epoch(model, train_loader, device, fine_tune, optimizer)
            validation = run_epoch(model, valid_loader, device, fine_tune)
            loss = validation['loss']
            logging.info('Phase %d epoch %d/%d train loss %.6f validation loss %.6f',
                         phase, epoch, max_epochs, training['loss'], loss)
            if loss < best_loss:
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(model.state_dict(), temporary)
                temporary.replace(checkpoint)
                best_loss = loss
            early_stop.update(loss)
            if early_stop.stops_early():
                break
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    final_checkpoint = output / 'best-predictor.pth'
    temporary = final_checkpoint.with_suffix('.tmp')
    torch.save(model.state_dict(), temporary)
    temporary.replace(final_checkpoint)


def make_loader(config, split, device):
    dataset = SwiftMHCTrainingDataset(
        config['dataset'], config['data_dir'], split, config.get('fold', 0), model_config,
    )
    logging.info('%s split: %d structures', split, len(dataset))
    return DataLoader(
        dataset, batch_size=config['batch_size'], shuffle=split == 'train',
        collate_fn=dataset.collate, num_workers=config['num_workers'],
        persistent_workers=config['num_workers'] > 0, pin_memory=device.type == 'cuda',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Load SwiftMHC predictor weights')
    parser.add_argument('--test-only', action='store_true', help='Evaluate the selected checkpoint')
    args = parser.parse_args()
    with args.config.open() as handle:
        config = yaml.safe_load(handle)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    torch.manual_seed(config.get('seed', 42))
    device = torch.device(config['device'])
    model = Predictor(model_config).to(device=device, dtype=torch.float32)
    output = Path(config['output_dir'].format(fold=config.get('fold', 0)))
    if args.checkpoint or args.test_only:
        checkpoint = args.checkpoint or output / 'best-predictor.pth'
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})

    epochs = config['phase_epochs']
    if not args.test_only:
        if len(epochs) != 2 or any(epoch < 0 for epoch in epochs) or sum(epochs) == 0:
            raise ValueError('phase_epochs must specify two nonnegative epoch counts with at least one active phase')
        output.mkdir(parents=True, exist_ok=True)
        train(model, make_loader(config, 'train', device), make_loader(config, 'valid', device),
              device, config, output)
    test = run_epoch(model, make_loader(config, 'test', device), device, bool(epochs[1]), report_rmsd=True)
    for name, value in test.items():
        logging.info('test %s: %s', name, value)


if __name__ == '__main__':
    main()
