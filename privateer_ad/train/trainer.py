import logging

from copy import deepcopy
from pprint import pprint
from typing import List, Dict, Any, Optional

import mlflow
import numpy as np
import torch

from tqdm import tqdm
from sklearn.metrics import (classification_report,
                             roc_curve,
                             roc_auc_score,
                             average_precision_score,
                             precision_recall_curve)

from privateer_ad.config import TrainingConfig


class ModelTrainer:
    """
    PyTorch model trainer with early stopping and comprehensive metrics tracking.

    Handles the complete training workflow including training loops, validation,
    metrics computation, and early stopping functionality. Integrates with MLflow
    for experiment tracking and supports anomaly detection specific evaluation
    with balanced and unbalanced metrics computation.

    The trainer implements validation logic that computes optimal
    thresholds using ROC analysis and tracks both balanced and unbalanced
    performance metrics to provide comprehensive model assessment.

    Attributes:
        model (torch.nn.Module): The PyTorch model being trained
        optimizer: Training optimizer
        device (torch.device): Computational device for training
        training_config (TrainingConfig): Training parameters and settings
    """

    def __init__(
            self,
            model: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            device: torch.device,
            training_config: TrainingConfig = None):
        """
        Initialize model trainer with configuration and early stopping setup.

        Sets up the training environment including device placement, loss function
        configuration, and early stopping tracking. Validates optimization direction
        and initializes checkpoint management for best model preservation.

        Args:
            model (torch.nn.Module): PyTorch model to train
            optimizer: Optimizer for gradient updates
            device (torch.device): Device for training computations
            training_config (TrainingConfig, optional): Training configuration parameters
        """
        logging.info('Instantiate ModelTrainer...')
        self.rng = np.random.default_rng(seed=42)

        self.model = model
        self.optimizer = optimizer
        self.device = device

        # Inject dependencies
        self.training_config = training_config or TrainingConfig()

        self.model = self.model.to(self.device)
        self.loss_fn = getattr(torch.nn, self.training_config.loss_fn_name)(reduction='none')

        # Initialize early stopping tracking
        if self.training_config.es_enabled:
            self.es_not_improved_epochs = 0
            valid_directions = ('maximize', 'minimize')
            if self.training_config.direction not in valid_directions:
                raise ValueError(f'optimization_direction must be one of {valid_directions}. '
                                 f'Current value: {self.training_config.direction}')

        # Initialize metrics and best checkpoint
        self.metrics = {}
        self.best_checkpoint: Dict[str, Any] = {
            'epoch': 0,
            'model_state_dict': deepcopy(self.model.state_dict()),
            'optimizer_state_dict': deepcopy(self.optimizer.state_dict()),
            'metrics': {}
        }


    def training(self, train_dl, val_dl, start_epoch: int = 0) -> Dict[str, Any]:
        """
        Execute complete training process with validation and early stopping.

        Orchestrates the full training workflow including epoch-by-epoch training
        and validation loops, metrics tracking, best model checkpoint management,
        and early stopping evaluation. Maintains comprehensive experiment tracking
        throughout the process.

        Args:
            train_dl: Training data loader
            val_dl: Validation data loader
            start_epoch (int): Starting epoch for training continuation

        Returns:
            Dict[str, Any]: Best checkpoint containing model state, optimizer state,
                           metrics, and epoch information
        """
        logging.info('Start Training...')
        try:
            for epoch in range(start_epoch, start_epoch + self.training_config.epochs):
                local_epoch = epoch - start_epoch

                # Training phase
                train_report = self._training_loop(epoch=epoch, train_dl=train_dl)

                # Validation phase
                val_report = self._validation_loop(val_dl=val_dl, epoch=epoch)

                # Log metrics
                self.log_metrics(train_report | val_report, epoch)

                # Check if this is the best model so far
                is_best = self._is_best_checkpoint()

                if is_best:
                    self.best_checkpoint.update({
                        'metrics': deepcopy(self.metrics),
                        'epoch': epoch,
                        'model_state_dict': deepcopy(self.model.state_dict()),
                        'optimizer_state_dict': deepcopy(self.optimizer.state_dict())
                    })

                # Early stopping check
                if self._check_early_stopping(epoch=local_epoch, is_best=is_best):
                    break
        except KeyboardInterrupt:
            logging.warning('Training interrupted by user...')
        pprint(self.get_training_summary())
        logging.info('Training completed.')
        # Set model to best checkpoint
        self.model.load_state_dict(self.best_checkpoint['model_state_dict'])
        return self.best_checkpoint

    def _training_loop(self, epoch: int, train_dl) -> Dict[str, float]:
        """Execute single training epoch with gradient updates and loss tracking."""
        self.model.train()
        self.model.to(self.device)

        total_loss = 0.0
        progress_bar = tqdm(train_dl, desc=f'Epoch {epoch} - Train')

        for inputs in progress_bar:
            x = inputs[0]['encoder_cont'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            output = self.model(x)

            # Compute loss
            batch_loss = torch.mean(self.loss_fn(x, output))

            # Backward pass
            batch_loss.backward()
            self.optimizer.step()
            total_loss += batch_loss.item()

            # Update progress bar
            progress_bar.set_postfix({'loss': batch_loss.item()})
        avg_loss = total_loss / len(train_dl)
        return {'loss': avg_loss}

    def _validation_loop(self, val_dl, epoch: Optional[int] = None) -> Dict[str, float]:
        """
        Validation with threshold optimization and balanced metrics.

        Performs validation evaluation including reconstruction error computation,
        optimal threshold selection using ROC analysis, and calculation of both
        balanced and unbalanced performance metrics for thorough model assessment.

        Returns:
            Dict[str, float]: Validation metrics including loss,
                             threshold, balanced and unbalanced performance scores
        """
        self.model.eval()

        with torch.no_grad():
            progress_bar = tqdm(val_dl, desc=' ' * 5 + 'Validation')
            x : List[float] = []
            y_score: List[np.ndarray] | np.ndarray = []
            y_true: List[np.ndarray] | np.ndarray = []

            for inputs in progress_bar:
                batch_input = inputs[0]['encoder_cont'].to(self.device)
                batch_y_true = np.squeeze(inputs[1][0])
                batch_output = self.model(batch_input)  # all samples

                batch_loss = self.loss_fn(batch_input, batch_output)  # reconstruction loss
                batch_y_score_per_sample = torch.mean(input=batch_loss, dim=(1, 2))

                x.extend(batch_input.tolist())
                y_true.extend(batch_y_true.tolist())
                y_score.extend(batch_y_score_per_sample.cpu().tolist())  # reconstruction error per sample
                progress_bar.set_postfix({'val_loss': torch.mean(batch_y_score_per_sample).item()})

            y_score = np.array(y_score, dtype=np.float32)
            y_true = np.array(y_true, dtype=np.int32)
        target_names = ['benign', 'malicious']

        # Split benign and malicious samples
        benign_y_scores = y_score[y_true == 0]
        malicious_y_scores = y_score[y_true == 1]
        # get min number of samples per class
        n_samples_per_class = min(map(len, [benign_y_scores, malicious_y_scores]))
        n_benign_y_scores = self.rng.permutation(x=benign_y_scores, axis=0)[:n_samples_per_class]
        n_malicious_y_scores = self.rng.permutation(x=malicious_y_scores, axis=0)[:n_samples_per_class]
        # shuffle and select min number of samples per class

        # concatenate benign and malicious samples to get balanced dataset
        balanced_y_scores = np.concatenate([n_benign_y_scores, n_malicious_y_scores])
        balanced_y_true = np.concatenate([np.zeros(n_samples_per_class, dtype=np.int32),
                                             np.ones(n_samples_per_class, dtype=np.int32)])

        balanced_y_scores = balanced_y_scores
        balanced_y_true = balanced_y_true
        # Compute threshold from balanced data samples
        fpr, tpr, thresholds = roc_curve(y_true=balanced_y_true, y_score=balanced_y_scores)
        optimal_idx = np.argmin(np.sqrt(np.power(fpr, 2) + np.power(1 - tpr, 2)))
        threshold = thresholds[optimal_idx]

        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(
            y_true=y_true,
            probas_pred=y_score
        )
        aligned_precision = precision_curve[:-1]
        aligned_recall = recall_curve[:-1]

        roc_threshold = thresholds[optimal_idx]
        selected_threshold = roc_threshold
        fbeta_score = None

        strategy = self.training_config.threshold_strategy

        if (strategy == 'precision_at_target'
                and pr_thresholds.size > 0):
            target_precision = self.training_config.target_precision
            candidate_indices = np.where(aligned_precision >= target_precision)[0]
            if candidate_indices.size > 0:
                best_idx = candidate_indices[0]
                chosen_precision = aligned_precision[best_idx]
                chosen_recall = aligned_recall[best_idx]
                selected_threshold = pr_thresholds[best_idx]
                logging.info(
                    'Using precision_at_target threshold: %.6f (precision=%.2f, recall=%.2f, target precision=%.2f)',
                    selected_threshold,
                    chosen_precision,
                    chosen_recall,
                    target_precision
                )
            else:
                logging.warning(
                    'Target precision %.2f not reachable (max=%.2f). Falling back to ROC-based threshold.',
                    target_precision,
                    aligned_precision.max(initial=0.0)
                )
        elif strategy == 'f_beta' and pr_thresholds.size > 0:
            beta = self.training_config.threshold_beta
            beta_sq = beta ** 2
            denom = (beta_sq * aligned_precision) + aligned_recall
            f_scores = np.zeros_like(aligned_precision)
            valid_mask = denom > 0
            f_scores[valid_mask] = (1 + beta_sq) * aligned_precision[valid_mask] * aligned_recall[valid_mask] / denom[valid_mask]

            if np.any(valid_mask):
                best_idx = int(np.argmax(f_scores))
                selected_threshold = pr_thresholds[best_idx]
                fbeta_score = float(f_scores[best_idx])
                logging.info(
                    'Using f_beta threshold: %.6f (F_beta=%.4f, precision=%.2f, recall=%.2f, beta=%.2f)',
                    selected_threshold,
                    f_scores[best_idx],
                    aligned_precision[best_idx],
                    aligned_recall[best_idx],
                    beta
                )
            else:
                logging.warning('F-beta computation invalid. Falling back to ROC-based threshold.')

        threshold = selected_threshold

        # Compute metrics
        metrics = self.calculate_metrics(rec_errors=y_score,
                                         y_true=y_true,
                                         threshold=threshold,
                                         target_names=target_names,
                                         prefix='')
        balanced_metrics = self.calculate_metrics(rec_errors=balanced_y_scores,
                                                  y_true=balanced_y_true,
                                                  threshold=threshold,
                                                  target_names=target_names,
                                                  prefix='balanced')

        report_dict = {'loss': np.mean(y_score),
                       'threshold': float(threshold)}

        if self.training_config.threshold_strategy == 'precision_at_target':
            report_dict['threshold_precision_target'] = float(self.training_config.target_precision)
        elif self.training_config.threshold_strategy == 'f_beta' and fbeta_score is not None:
            report_dict['threshold_fbeta_beta'] = float(self.training_config.threshold_beta)
            report_dict['threshold_fbeta_score'] = fbeta_score

        report_dict |= metrics | balanced_metrics

        report_dict = {f'_'.join(['val', k]) :  v for k, v in report_dict.items()}
        return report_dict

    def calculate_metrics(self, rec_errors, y_true, threshold, target_names, prefix=''):
        y_pred = np.where(rec_errors >= threshold, 1, 0)
        macro_metrics = classification_report(y_true=y_true,
                                              y_pred=y_pred,
                                              target_names=target_names,
                                              output_dict=True)['macro avg']
        macro_metrics.update({
            'roc_auc': roc_auc_score(y_true=y_true, y_score=rec_errors),
            'average_precision': average_precision_score(y_true=y_true, y_score=rec_errors)
        })

        if prefix != '':
            macro_metrics = {'_'.join([prefix, k]): v for k, v in macro_metrics.items()}
        return macro_metrics

    def log_metrics(self, metrics: Dict[str, float], epoch: int):
        """Update internal metrics and log to MLflow and console."""
        # Update internal metrics
        self.metrics.update(metrics)

        # Log to MLFlow
        try:
            if mlflow.active_run():
                mlflow.log_metrics(self.metrics, step=epoch)
        except Exception as e:
            logging.debug(f"Skipping MLflow logging (no active run): {e}")

        # Format and log to console
        formatted_metrics = [f'{key}: {str(round(value, 5))}' for key, value in self.metrics.items()]
        logging.info(f'Metrics: {" ".join(formatted_metrics)}')

    def _is_best_checkpoint(self) -> bool:
        """Determine if current metrics represent the best checkpoint based on target metric."""
        current_value = self.metrics[self.training_config.target_metric]
        best_value = self.best_checkpoint['metrics'].get(self.training_config.target_metric,
                                                         -np.inf if self.training_config.direction == 'maximize'
                                                         else np.inf)

        if self.training_config.direction == 'maximize':
            return current_value > best_value
        else:  # minimize
            return current_value < best_value

    def _check_early_stopping(self, epoch: int, is_best: bool) -> bool:
        """
        Evaluate early stopping criteria with warmup period and patience tracking.

        Args:
            epoch (int): Current local epoch number
            is_best (bool): Whether current checkpoint is the best so far

        Returns:
            bool: True if training should stop, False to continue
        """
        if not self.training_config.es_enabled:
            return False

        # Skip early stopping during warmup period
        if epoch <= self.training_config.es_warmup:
            return False

        if is_best:
            self.es_not_improved_epochs = 0
            return False
        else:
            self.es_not_improved_epochs += 1

            # Log early stopping status
            logging.warning(
                f'{self.training_config.target_metric} has not improved for '
                f'{self.es_not_improved_epochs} epochs.'
            )
            logging.warning(
                f"{self.training_config.target_metric}: "
                f"best={self.best_checkpoint['metrics'][self.training_config.target_metric]:.5f}"
                f" - current={self.metrics[self.training_config.target_metric]:.5f}\n"
            )

        # Check if patience limit reached
        if self.es_not_improved_epochs >= self.training_config.es_patience:
            logging.warning(f'Early stopping triggered. No improvement for {self.es_not_improved_epochs} epochs.')
            return True

        return False

    def get_training_summary(self) -> Dict[str, Any]:
        """Generate comprehensive training summary with key statistics and configurations."""
        return {'best_epoch': self.best_checkpoint['epoch'],
                'best_metrics': self.best_checkpoint['metrics'],
                'total_epochs_trained': self.best_checkpoint['epoch'],
                'early_stopping_triggered': (self.training_config.es_enabled and
                                             self.es_not_improved_epochs >= self.training_config.es_patience),
                'training configuration': self.training_config.model_dump(),
                'optimizer configuration': ''}
