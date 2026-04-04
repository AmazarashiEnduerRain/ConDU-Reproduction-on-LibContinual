import math
import os
import sys
import torch

import numpy as np
import core.model as arch
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp

from pprint import pprint
from contextlib import redirect_stdout
from time import time
from tqdm import tqdm
from core.data import get_dataloader
from core.utils import *
from core.model.buffer import *
from core.model import bic
from torch.utils.data import DataLoader
from core.utils import Logger, fmt_date_str
from torch.optim.lr_scheduler import MultiStepLR, LambdaLR
from copy import deepcopy

from core.scheduler import CosineSchedule, PatienceSchedule, CosineAnnealingWarmUp, CosineAnnealingWarmUpConDU

from core.data import get_multi_dataset_dataloader
from core.data.dataloader import get_all_test_loaders


class Trainer(object):
    """
    The Trainer.
    
    Build a trainer from config dict, set up optimizer, model, etc.
    """

    def __init__(self, rank, config):

        self.rank = rank
        self.config = config
        self.distribute = self.config['n_gpu'] > 1  # 暂时不考虑分布式训练
        assert not self.distribute
        if self.distribute:
            dist.init_process_group(backend='nccl', init_method='tcp://127.0.0.1:23456', world_size=self.config['n_gpu'], rank=rank)
        self.logger = self._init_logger(config)           
        self.device = self._init_device(config)

        #pprint(config)
        # Write config into log file only
        with redirect_stdout(self.logger.file):
            pprint(config)
        
        
        self.init_cls_num, self.inc_cls_num, self.task_num = self._init_data(config)
        self.model = self._init_model(config) 
        (
            self.train_loader,
            self.test_loader,
        ) = self._init_dataloader(config)
        
        self.buffer = self._init_buffer(config)

        self.task_idx = 0 
        (
            self.init_epoch,
            self.inc_epoch,
            self.optimizer,
            self.scheduler,
        ) = self._init_optim(config)

        self.train_meter, self.test_meter = self._init_meter()

        self.val_per_epoch = config['val_per_epoch']

        if self.config["classifier"]["name"] == "bic":
            self.stage2_epoch = config['stage2_epoch']

    def _init_logger(self, config, mode='train'):
        '''
        Init logger.

        Args:
            config (dict): Parsed config file.

        Returns:
            logger (Logger)
        '''

        save_path = config['save_path']

        log_path = os.path.join(save_path, "log", config['classifier']['name'])
        os.makedirs(log_path, exist_ok=True)
        
        log_prefix = f"{config['dataset']}..{config['backbone']['name']}--ep{config['epoch']}--s{config['seed']}__{datetime.now().strftime('%Y-%m-%d_%H-%M')}"
        log_file = os.path.join(log_path, f"{log_prefix}.log")
        logger = Logger(log_file)

        # hack sys.stdout
        sys.stdout = logger

        return logger

    def _init_device(self, config):
        """"
        Init the devices from the config.
        
        Args:
            config(dict): Parsed config file.
            
        Returns:
            device: a device.
        """
        init_seed(config['seed'], config['deterministic'])

        device = torch.device(f'cuda:{config["device_ids"][self.rank]}')
        torch.cuda.set_device(device)

        return device

    def _init_files(self, config):
        pass

    def _init_writer(self, config):
        pass

    def _init_meter(self, ):
        """
        Init the AverageMeter of train/val/test stage to cal avg... of batch_time, data_time,calc_time ,loss and acc1.

        Returns:
            tuple: A tuple of train_meter, val_meter, test_meter.
        """
        train_meter = AverageMeter(
            "train",
            ["batch_time", "data_time", "calc_time", "loss", "acc1"],
        )

        test_meter = AverageMeter(
            "test",
            ["batch_time", "data_time", "calc_time", "acc1"],
        )

        return train_meter, test_meter

    def _init_optim(self, config):
        """
        Init the optimizers and scheduler from config, if necessary, load the state dict from a checkpoint.

        Args:
            config (dict): Parsed config file.

        Returns:
            tuple: A tuple of optimizer, scheduler.
        """

        if 'init_epoch' in config.keys():
            init_epoch = config['init_epoch']
        else:
            init_epoch = config['epoch']

        model = self.model.module if self.distribute else self.model

        if self.task_idx == 0 and 'init_optimizer' in config.keys():
            optimizer = get_instance(
                torch.optim, "init_optimizer", config, params=model.get_parameters(config)
            )
        else:
            optimizer = get_instance(
                torch.optim, "optimizer", config, params=model.get_parameters(config)
            )

        # Per-dataset learning rate override(Support ConDU)
        if 'task_learning_rates' in config:
            task_lr = config['task_learning_rates'][self.task_idx]
            for pg in optimizer.param_groups:
                pg['lr'] = task_lr
                pg['initial_lr'] = task_lr

        # Check if the learning rate scheduler specified in the configuration is "CosineSchedule"
        if config['lr_scheduler']['name'] == "CosineSchedule":
            scheduler = CosineSchedule(optimizer, K=config['lr_scheduler']['kwargs']['K'])
        elif config['lr_scheduler']['name'] == "PatienceSchedule":
            scheduler = PatienceSchedule(optimizer, patience = config['lr_scheduler']['kwargs']['patience'], factor = config['lr_scheduler']['kwargs']['factor'])
        elif config['lr_scheduler']['name'] == "Constant":
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: 1)
        elif config['lr_scheduler']['name'] == "CosineAnnealingWarmUp":
            T_max = len(self.train_loader.get_loader(self.task_idx))
            T_max *= init_epoch if self.task_idx == 0 else config['epoch']
            scheduler = CosineAnnealingWarmUp(optimizer, config['lr_scheduler']['kwargs']['warmup_length'], T_max)
        elif config['lr_scheduler']['name'] == "CosineAnnealingWarmUpConDU":
            max_iters = config.get('max_iterations', None)
            if max_iters is not None:
                T_max = max_iters
            else:
                T_max = len(self.train_loader.get_loader(self.task_idx))
                T_max *= init_epoch if self.task_idx == 0 else config['epoch']
            scheduler = CosineAnnealingWarmUpConDU(optimizer, config['lr_scheduler']['kwargs']['warmup_length'], T_max)
        else:
            scheduler = get_instance(torch.optim.lr_scheduler, "lr_scheduler", config, optimizer=optimizer)

        return init_epoch, config['epoch'], optimizer, scheduler

    def _init_data(self, config):
        return config['init_cls_num'], config['inc_cls_num'], config['task_num']

    def _init_model(self, config):
        """
        Init model(backbone+classifier) from the config dict and load the pretrained params or resume from a
        checkpoint, then parallel if necessary .

        Args:
            config (dict): Parsed config file.

        Returns:
            tuple: A tuple of the model and model's type.
        """
        # For backward compatibility, some backbone initialization doesn't take device as argument
        try:
            backbone = get_instance(arch, "backbone", config, **{'device': self.device})
        except TypeError:
            backbone = get_instance(arch, "backbone", config)

        model = get_instance(arch, "classifier", config, **{'device': self.device, 'backbone': backbone}).to(self.device)

        if self.distribute:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.device]
            )

        return model
    
    def _init_dataloader(self, config):
        '''
        Init DataLoader
        Change! Support multidataset_dataloader.
        Args:
            config (dict): Parsed config file.

        Returns:
            train_loaders (list): Each task's train dataloader.
            test_loaders (list): Each task's test dataloader.
        '''
        if config['dataset'] == 'multi-dataset':
            train_loaders = get_multi_dataset_dataloader(config, "train")
            test_loaders = get_multi_dataset_dataloader(config, "test", cls_map=train_loaders.cls_map)
        else:
            train_loaders = get_dataloader(config, "train")
            test_loaders = get_dataloader(config, "test", cls_map=train_loaders.cls_map)

        # Add DistributedSampler to each dataloader
        if self.distribute:
            for loaders in [train_loaders, test_loaders]:
                for i, dataloader in enumerate(loaders.dataloaders):
                    dataset = dataloader.dataset
                    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True)
                    loaders.dataloaders[i] = DataLoader(
                        dataset,
                        sampler=sampler,
                        batch_size=dataloader.batch_size // self.config['n_gpu'],
                        num_workers=dataloader.num_workers,
                        drop_last=dataloader.drop_last
                    )

        return train_loaders, test_loaders
    
    def _init_buffer(self, config):
        '''
        Init Buffer
        
        Args:
            config (dict): Parsed config file.

        Returns:
            buffer (Buffer): a buffer for old samples.
        '''
        buffer = get_instance(arch, "buffer", config)

        return buffer

    def _is_condu_method(self):
        """Whether the current trainer is running the ConDU reproduction path."""
        return self.config["classifier"]["name"] == "ConDU"

    def _uses_condu_full_eval(self, model=None):
        """ConDU-only full-task evaluation hook for seen+unseen task testing."""
        if model is None:
            model = self.model.module if self.distribute else self.model
        return self._is_condu_method() and hasattr(model, 'setup_all_tasks')

    def _uses_iteration_budget(self):
        """Keep ConDU's iteration-budget loop isolated from the default epoch loop."""
        return self._is_condu_method() and self.config.get('max_iterations', None) is not None

    def train_loop(self,):
        """
        The norm train loop:  before_task, train, test, after_task
        """
        experiment_begin = time()
        method_name = self.config["classifier"]["name"]
        testing_times = self.config['testing_times']

        # 记录每个 task 的 average last accuracy
        batch_last_acc_list = np.zeros((self.task_num))
        task_last_acc_list = np.zeros((self.task_num))

        # 记录每个 task 的 best last accuracy
        best_batch_last_acc_list = np.zeros((self.task_num))
        best_task_last_acc_list = np.zeros((self.task_num))

        acc_table = np.zeros((self.task_num, self.task_num)) # A numpy array with shape [task_num, task_num], where [i, j] is acc of model on task j after learning task i
        bwt_list, frgt_list = [], []
        full_eval_modes = None
        full_eval_stats = None

        model = self.model.module if self.distribute else self.model
        
        if method_name == 'RAPF':
            model.model.classes_names = self.train_loader.cls_map

        # ConDU: pre-register all task metadata so inference works for unseen tasks.
        # Keep this path explicit so non-ConDU methods are not redirected just
        # because they happen to expose a helper with the same name.
        _use_full_eval = self._uses_condu_full_eval(model)
        if _use_full_eval:
            model.setup_all_tasks(self.test_loader)
            configured_eval_mode = self.config.get('classifier', {}).get('kwargs', {}).get('eval_mode', 'mixed')
            full_eval_modes = ['mixed', 'agnostic'] if configured_eval_mode == 'both' else [configured_eval_mode]
            full_eval_stats = {
                mode: {
                    'batch_last_acc_list': np.zeros((self.task_num)),
                    'task_last_acc_list': np.zeros((self.task_num)),
                    'best_batch_last_acc_list': np.zeros((self.task_num)),
                    'best_task_last_acc_list': np.zeros((self.task_num)),
                    'acc_table': np.zeros((self.task_num, self.task_num)),
                }
                for mode in full_eval_modes
            }

        for task_idx in range(self.task_num):
            self.task_idx = task_idx
            if self.rank == 0:
                print(f"================Task {task_idx} Start!================")
            
            if hasattr(model, 'before_task'):
                model.before_task(task_idx, self.buffer, self.train_loader.get_loader(task_idx), self.test_loader.get_loader(task_idx))
            
            if self.rank == 0:
                print(f"Trainable Parameters for Task {task_idx} : {count_parameters(model)} / {count_all_parameters(model)} ({count_parameters(model)*100/count_all_parameters(model):.2f}%)")

            _, _, self.optimizer, self.scheduler = self._init_optim(self.config)
            dataloader = self.train_loader.get_loader(task_idx)

            if method_name == "bic":

                w_decay = 2e-4 * self.task_num / (task_idx + 1) # in source code?
                self.optimizer = optim.SGD(model.get_parameters(self.config), lr = 0.1, momentum = 0.9, weight_decay = w_decay)
                self.scheduler = MultiStepLR(self.optimizer, milestones = [100, 150, 200], gamma = 0.1)

                dataloader, val_bias_dataloader = self.model.spilt_and_update(dataloader, self.buffer, task_idx, self.config)

            elif isinstance(self.buffer, (LinearBuffer, LinearHerdingBuffer)) and self.buffer.buffer_size > 0 and task_idx > 0:
                datasets = dataloader.dataset
                if isinstance(datasets.images, list):
                    datasets.images.extend(self.buffer.images)
                    datasets.labels.extend(self.buffer.labels)
                elif isinstance(datasets.images, np.ndarray):
                    datasets.images = np.concatenate((datasets.images, self.buffer.images), axis=0)
                    datasets.labels = np.concatenate((datasets.labels, self.buffer.labels), axis=0)
                else:
                    assert 0

                dataloader = DataLoader(
                    datasets,
                    shuffle = True,
                    batch_size = self.config['batch_size'],
                    drop_last = False,
                    num_workers = self.config['num_workers']
                )
            
            # ConDU few-shot: replace dataloader with few-shot sampled loader
            if method_name == 'ConDU' and hasattr(model, 'few_shot_loader') and model.few_shot_loader is not None:
                dataloader = model.few_shot_loader

            if method_name in ["LoRAsub_DRS"]:
                print('Replacing Optim & Scheduler')
                self.optimizer = self.model.get_optimizer(self.config['optimizer']['kwargs']['lr'], self.config['optimizer']['kwargs']['weight_decay'])
                self.scheduler = CosineSchedule(self.optimizer, K=self.config['epoch'])

            if method_name == 'CL_LoRA':
                self.model.set_optim(self.optimizer)

            if self.rank == 0:
                print(f"================Task {task_idx} Training!================")
                print(f"The training samples number : {len(dataloader.dataset)}")
            
            # Reset Best Record
            best_batch_last_acc, best_task_last_acc = 0., 0.
            if _use_full_eval:
                best_batch_last_acc_by_mode = {mode: 0.0 for mode in full_eval_modes}
                best_task_last_acc_by_mode = {mode: 0.0 for mode in full_eval_modes}
            best_bwt, best_frgt = float('-inf'), float('inf')

            # Iteration-based training support (ConDU): when max_iterations is set,
            # compute enough epochs to cover the iteration budget and break early.
            # When max_iterations is NOT set, behavior is identical to original epoch-based loop.
            # Note: +1 to match original ConDU's range(total_iterations + 1) convention,
            # where iteration 0 also performs a training step.
            _use_iteration_budget = self._uses_iteration_budget()
            if _use_iteration_budget:
                _max_iterations_cfg = self.config['max_iterations']
                _max_iterations = _max_iterations_cfg + 1
                _batches_per_epoch = len(dataloader)
                _num_epochs = math.ceil(_max_iterations / _batches_per_epoch)
                _global_iter = 0
            else:
                _max_iterations_cfg = None
                _num_epochs = self.init_epoch if task_idx == 0 else self.inc_epoch

            for epoch_idx in range(_num_epochs):
                if self.rank == 0:
                    print("================Train on train set================")

                if _use_iteration_budget:
                    remaining = _max_iterations - _global_iter
                    train_meter = self._train(epoch_idx, dataloader, max_iter=remaining, iter_offset=_global_iter)
                    _global_iter += min(_batches_per_epoch, remaining)
                else:
                    train_meter = self._train(epoch_idx, dataloader)

                acc1 = torch.tensor(train_meter.avg("acc1"), device=self.device)
                loss = torch.tensor(train_meter.avg("loss"), device=self.device)
                if self.distribute:
                    # Aggregate accuracy across all processes
                    dist.barrier()
                    dist.all_reduce(acc1, op=dist.ReduceOp.SUM)  # Sum accuracy across processes
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    acc1 = acc1 / self.config['n_gpu']  # Normalize by world size
                    loss = loss / self.config['n_gpu']
                    dist.barrier()

                acc1 = acc1.item()
                loss = loss.item()
                
                if self.rank == 0:
                    if _use_iteration_budget:
                        print(f"Epoch [{epoch_idx}/{_num_epochs}] Iter [{_global_iter}/{_max_iterations}] Learning Rate {self.scheduler.get_last_lr()}\t|\tLoss: {loss:.4f} \tAverage Acc: {acc1:.2f} ")
                    else:
                        print(f"Epoch [{epoch_idx}/{self.init_epoch if task_idx == 0 else self.inc_epoch}] Learning Rate {self.scheduler.get_last_lr()}\t|\tLoss: {loss:.4f} \tAverage Acc: {acc1:.2f} ")

                # Iteration-based early stop (ConDU)
                if _use_iteration_budget and _global_iter >= _max_iterations:
                    break

                if (epoch_idx + 1) % self.val_per_epoch == 0 or (epoch_idx + 1) == self.inc_epoch:
                    if self.rank == 0:
                        print(f"================Validation on test set================")

                    # Disable validation for some method
                    if method_name in ['TRGP',
                                       'RanPAC',
                                       'MInfLoRA2',
                                       'MInfLoRA3',
                                       'PRAKA',
                                       'TRGP_CLIP',
                                       'LoRAsub_DRS',
                                       'CL_LoRA',
                                       'ConDU',
                        ]:
                        if self.rank == 0:
                            print(f" * Disabled validation for this method")
                    else:
                        test_acc = self._validate(task_idx)

                        batch_last_acc, per_task_acc = test_acc['avg_acc'], test_acc['per_task_acc']
                        best_batch_last_acc = max(batch_last_acc, best_batch_last_acc)

                        task_last_acc = np.mean(per_task_acc)
                        best_task_last_acc = max(task_last_acc, best_task_last_acc)

                        frgt, bwt = compute_frgt(acc_table, per_task_acc, task_idx), compute_bwt(acc_table, per_task_acc, task_idx)
                        best_frgt, best_bwt = min(frgt, best_frgt), max(bwt, best_bwt)

                        if self.rank == 0:
                            print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc:.2f})")
                            print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc:.2f})")
                            print(f" * Forgetting: {frgt:.3f} (Best: {best_frgt:.3f})")
                            print(f" * Backward Transfer: {bwt:.2f} (Best: {best_bwt:.2f})")
                            print(f" * Per-Task Acc: {per_task_acc}")

                if self.config['lr_scheduler']['name'] == "PatienceSchedule":
                    self.scheduler.step(train_meter.avg('loss'))
                    if self.scheduler.get_last_lr() < self.config['lr_scheduler']['kwargs']['stopping_lr']:
                        if self.rank == 0:
                            print(f"{self.scheduler.get_last_lr()} < {self.config['lr_scheduler']['kwargs']['stopping_lr']}, stopping this task now")
                        break
                elif self.config['classifier']['name'] in ['MOE_ADAPTER4CL', 'DMNSP', 'DMNSP_CIL', 'ConDU']:
                    pass  # already stepped per-iteration in _train
                else:
                    self.scheduler.step()

            if hasattr(model, 'after_task'):
                model.after_task(task_idx, self.buffer, self.train_loader.get_loader(task_idx), self.test_loader.get_loader(task_idx))

            # ConDU-only output diagnosis hook. This is not required by the generic
            # LibContinual trainer path and may be removed without affecting it.
            self._run_reconstruction_diagnosis(task_idx)

            # Update Buffer
            if method_name not in ['bic', 'ERACE', 'ERAML']:
                self.buffer.total_classes += self.init_cls_num if task_idx == 0 else self.inc_cls_num
                if self.buffer.buffer_size > 0:
                    if self.buffer.strategy == 'herding':
                        herding_update(self.train_loader.get_loader(task_idx).dataset, self.buffer, model.backbone, self.device)
                    elif self.buffer.strategy == 'random':
                        random_update(self.train_loader.get_loader(task_idx).dataset, self.buffer)
                    elif self.buffer.strategy == 'balance_random':
                        balance_random_update(self.train_loader.get_loader(task_idx).dataset, self.buffer)

            # Stage 2 Training : BIC (Stage 2 start after buffer being updated)
            if self.config["classifier"]["name"] == "bic" and task_idx > 0:

                bias_scheduler = optim.lr_scheduler.LambdaLR(model.bias_optimizer, lr_lambda=lambda e: 1)

                for epoch_idx in range(self.stage2_epoch):
                    if self.rank == 0:
                        print("================ Train on the train set (stage2)================")
                    train_meter = self.stage2_train(epoch_idx, val_bias_dataloader)

                    if self.rank == 0:
                        print(f"Epoch [{epoch_idx}/{self.stage2_epoch}] Learning Rate {bias_scheduler.get_last_lr()}\t|\tLoss: {train_meter.avg('loss'):.4f} \tAverage Acc: {train_meter.avg('acc1'):.2f} ")

                    if (epoch_idx+1) % self.val_per_epoch == 0 or (epoch_idx+1) == self.inc_epoch:
                        if self.rank == 0:
                            print("================ Test on the test set (stage2)================")

                        test_acc = self._validate(task_idx)

                        batch_last_acc, per_task_acc = test_acc['avg_acc'], test_acc['per_task_acc']
                        best_batch_last_acc = max(batch_last_acc, best_batch_last_acc)

                        task_last_acc = np.mean(per_task_acc)
                        best_task_last_acc = max(task_last_acc, best_task_last_acc)

                        frgt, bwt = compute_frgt(acc_table, per_task_acc, task_idx), compute_bwt(acc_table, per_task_acc, task_idx)
                        best_frgt, best_bwt = min(frgt, best_frgt), max(bwt, best_bwt)

                        if self.rank == 0:
                            print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc:.2f})")
                            print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc:.2f})")
                            print(f" * Forgetting: {frgt:.3f} (Best: {best_frgt:.3f})")
                            print(f" * Backward Transfer: {bwt:.2f} (Best: {best_bwt:.2f})")
                            print(f" * Per-Task Acc: {per_task_acc}")

                    #bias_scheduler.step()

            for test_idx in range(testing_times):
                if self.rank == 0:
                    print(f"================Test {test_idx+1}/{testing_times} of Task {task_idx}!================")

                if _use_full_eval:
                    for eval_mode in full_eval_modes:
                        test_acc = self._validate_all_tasks(task_idx, eval_mode=eval_mode)
                        batch_last_acc, per_task_acc = test_acc['avg_acc'], test_acc['per_task_acc']
                        task_last_acc = np.mean(per_task_acc)

                        best_batch_last_acc_by_mode[eval_mode] = max(batch_last_acc, best_batch_last_acc_by_mode[eval_mode])
                        best_task_last_acc_by_mode[eval_mode] = max(task_last_acc, best_task_last_acc_by_mode[eval_mode])

                        if self.rank == 0:
                            prefix = f"[{eval_mode}] " if len(full_eval_modes) > 1 else ""
                            print(f" * {prefix}[Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc_by_mode[eval_mode]:.2f})")
                            print(f" * {prefix}[Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc_by_mode[eval_mode]:.2f})")
                            print(f" * {prefix}Per-Task Acc: {per_task_acc}")

                        stats = full_eval_stats[eval_mode]
                        stats['batch_last_acc_list'][task_idx] += batch_last_acc
                        stats['task_last_acc_list'][task_idx] += task_last_acc
                        stats['acc_table'][task_idx] += np.array(per_task_acc)
                else:
                    test_acc = self._validate(task_idx)

                    batch_last_acc, per_task_acc = test_acc['avg_acc'], test_acc['per_task_acc']
                    best_batch_last_acc = max(batch_last_acc, best_batch_last_acc)

                    task_last_acc = np.mean(per_task_acc)
                    best_task_last_acc = max(task_last_acc, best_task_last_acc)

                    frgt, bwt = compute_frgt(acc_table, per_task_acc, task_idx), compute_bwt(acc_table, per_task_acc, task_idx)
                    best_frgt, best_bwt = min(frgt, best_frgt), max(bwt, best_bwt)

                    if self.rank == 0:
                        print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc:.2f})")
                        print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc:.2f})")
                        print(f" * Forgetting: {frgt:.3f} (Best: {best_frgt:.3f})")
                        print(f" * Backward Transfer: {bwt:.2f} (Best: {best_bwt:.2f})")
                        print(f" * Per-Task Acc: {per_task_acc}")

                    batch_last_acc_list[task_idx] += batch_last_acc # avg_acc_list[task_idx] += avg_acc
                    task_last_acc_list[task_idx] += task_last_acc
                    acc_table[task_idx][:task_idx + 1] += np.array(per_task_acc)

            if _use_full_eval:
                for eval_mode in full_eval_modes:
                    stats = full_eval_stats[eval_mode]
                    stats['best_batch_last_acc_list'][task_idx] = best_batch_last_acc_by_mode[eval_mode]
                    stats['best_task_last_acc_list'][task_idx] = best_task_last_acc_by_mode[eval_mode]

                    # Take mean of testing_times
                    stats['batch_last_acc_list'][task_idx] /= testing_times
                    stats['task_last_acc_list'][task_idx] /= testing_times
                    stats['acc_table'][task_idx] /= testing_times

                    batch_last_acc = stats['batch_last_acc_list'][task_idx]
                    task_last_acc = stats['task_last_acc_list'][task_idx]

                    if self.rank == 0:
                        suffix = f" ({eval_mode})" if len(full_eval_modes) > 1 else ""
                        print(f"================Result of Task {task_idx} Testing{suffix}!================")
                        print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc_by_mode[eval_mode]:.2f})")
                        print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc_by_mode[eval_mode]:.2f})")
                        print(f" * Per-Task Acc (all): {stats['acc_table'][task_idx]}")

                    # ConDU-only agnostic-output diagnosis. This helper is optional
                    # and is not part of the original LibContinual trainer flow.
                    if eval_mode == 'agnostic':
                        self._run_seen_agnostic_diagnosis(task_idx)
            else:
                best_batch_last_acc_list[task_idx] = best_batch_last_acc
                best_task_last_acc_list[task_idx] = best_task_last_acc

                # Take mean of testing_times
                batch_last_acc_list[task_idx] /= testing_times
                task_last_acc_list[task_idx] /= testing_times
                acc_table[task_idx] /= testing_times

                batch_last_acc = batch_last_acc_list[task_idx]
                task_last_acc = task_last_acc_list[task_idx]

                frgt, bwt = compute_frgt(acc_table, acc_table[task_idx], task_idx), compute_bwt(acc_table, acc_table[task_idx], task_idx)
                best_frgt, best_bwt = min(frgt, best_frgt), max(bwt, best_bwt)
                if task_idx > 1:
                    frgt_list.append(frgt)
                    bwt_list.append(bwt)

                if self.rank == 0:
                    print(f"================Result of Task {task_idx} Testing!================")
                    print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc:.2f})")
                    print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc:.2f})")
                    print(f" * Forgetting: {frgt:.3f} (Best: {best_frgt:.3f})")
                    print(f" * Backward Transfer: {bwt:.2f} (Best: {best_bwt:.2f})")
                    print(f" * Per-Task Acc: {acc_table[task_idx][:task_idx + 1]}")

        if self.rank == 0:
            if _use_full_eval:
                for eval_mode in full_eval_modes:
                    stats = full_eval_stats[eval_mode]
                    batch_last_acc = stats['batch_last_acc_list'][task_idx]
                    best_batch_last_acc = stats['best_batch_last_acc_list'][task_idx]
                    task_last_acc = stats['task_last_acc_list'][task_idx]
                    best_task_last_acc = stats['best_task_last_acc_list'][task_idx]
                    acc_np = np.array(stats['acc_table'])

                    batch_ovr_avg_acc = np.mean(stats['batch_last_acc_list'])
                    best_batch_ovr_avg_acc = np.mean(stats['best_batch_last_acc_list'])
                    task_ovr_avg_acc = np.sum(np.sum(acc_np[:task_idx + 1], axis=1) / np.arange(1, task_idx + 2)) / (task_idx + 1)

                    print(f"================Overall Result of {self.task_num} Tasks ({eval_mode})!================")
                    print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc:.2f})")
                    print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc:.2f})")
                    print(f" * [Batch] Overall Avg Acc : {batch_ovr_avg_acc:.2f} (Best: {best_batch_ovr_avg_acc:.2f})")
                    print(f" * [Task] Overall Avg Acc : {task_ovr_avg_acc:.2f}")
                    print(f" * Average Acc Table : \n{acc_np}")

                    T = self.task_num
                    per_ds_avg = []
                    per_ds_last = []
                    per_ds_transfer = []
                    for j in range(T):
                        per_ds_last.append(acc_np[T - 1, j])
                        per_ds_avg.append(np.mean(acc_np[:, j]))
                        if j > 0:
                            per_ds_transfer.append(np.mean(acc_np[: j, j]))

                    ds_names = []
                    if hasattr(self.train_loader, 'cls_map'):
                        ds_names = [self.train_loader.cls_map[i] for i in range(T)]

                    condu_avg = np.mean(per_ds_avg)
                    condu_last = np.mean(per_ds_last)
                    condu_transfer = np.mean(per_ds_transfer) if per_ds_transfer else 0.0

                    print(f"================ConDU Metrics ({eval_mode})================")
                    header = f"{'Dataset':<15} {'Average':>8} {'Last':>8} {'Transfer':>10}"
                    print(header)
                    print("-" * len(header))
                    for j in range(T):
                        name = ds_names[j] if ds_names else f"Task {j}"
                        trf_str = f"{per_ds_transfer[j - 1]:8.2f}" if j > 0 else f"{'--':>8}"
                        print(f"{name:<15} {per_ds_avg[j]:8.2f} {per_ds_last[j]:8.2f} {trf_str:>10}")
                    print("-" * len(header))
                    print(f"{'Mean':<15} {condu_avg:8.2f} {condu_last:8.2f} {condu_transfer:10.2f}")
            else:
                batch_ovr_avg_acc = np.mean(batch_last_acc_list) #batch_ovr_avg_acc = np.mean(avg_acc_list)
                best_batch_ovr_avg_acc = np.mean(best_batch_last_acc_list) # best_batch_ovr_avg_acc = np.mean(best_avg_acc_list)
                task_ovr_avg_acc = np.sum(np.sum(acc_table[:task_idx + 1], axis = 1) / np.arange(1, task_idx + 2)) / (task_idx + 1)
                ovr_bwt = np.mean(bwt_list) if len(bwt_list) > 0 else float('-inf')
                ovr_frgt = np.mean(frgt_list) if len(frgt_list) > 0 else float('inf')

                print(f"================Overall Result of {self.task_num} Tasks!================")
                print(f" * [Batch] Last Average Acc: {batch_last_acc:.2f} (Best: {best_batch_last_acc:.2f})")
                print(f" * [Task] Last Average Acc: {task_last_acc:.2f} (Best: {best_task_last_acc:.2f})")
                print(f" * Forgetting: {frgt:.3f} (Best: {best_frgt:.3f})")
                print(f" * Backward Transfer: {bwt:.2f} (Best: {best_bwt:.2f})")
                print(f" * [Batch] Overall Avg Acc : {batch_ovr_avg_acc:.2f} (Best: {best_batch_ovr_avg_acc:.2f})")
                print(f" * [Task] Overall Avg Acc : {task_ovr_avg_acc:.2f}")
                print(f" * Overall Frgt : {ovr_frgt:.3f}")
                print(f" * Overall BwT : {ovr_bwt:.2f}")
                print(f" * Average Acc Table : \n{acc_table}")

            print(f"================Model Performance Analysis================")
            print(f" * Time Costs : {(time() - experiment_begin):.2f} sec")
            fps = compute_fps(model, self.config)
            avg_fps, best_fps = fps['avg_fps'], fps['best_fps']
            print(f" * Average FPS (Best FPS) : {avg_fps:.0f} ({best_fps:.0f})")

    def stage2_train(self, epoch_idx, dataloader):
        """
        The stage 2 train stage of method : BIC

        Args:
            epoch_idx (int): Epoch index

        Returns:
            dict:  {"avg_acc": float}
        """
        model = self.model.module if self.distribute else self.model

        model.eval()
        for layer in model.bias_layers:
            layer.train()

        meter = self.train_meter
        meter.reset()
        
        total = len(dataloader)
        for b, batch in tqdm(enumerate(dataloader), total=total, disable=(self.rank != 0)):

            output, acc, loss = model.stage2(batch)
            
            meter.update("acc1", 100 * acc)
            meter.update("loss", loss.item())

        return meter

    def _train(self, epoch_idx, dataloader, max_iter=None, iter_offset=0):
        """
        The train stage.

        Args:
            epoch_idx (int): Epoch index
            max_iter (int or None): If set, stop after this many batches in this epoch.
                Only used by iteration-based methods (e.g. ConDU). Default None preserves
                original epoch-based behavior for all existing methods.
            iter_offset (int): Global iteration offset for per-iteration scheduler stepping.
                Only used when max_iter is set. Default 0 preserves original behavior.

        Returns:
            meter: AverageMeter with training stats.
        """
        model = self.model.module if self.distribute else self.model

        model.train()
        if self.config['classifier']['name'] == 'bic':
            for layer in model.bias_layers:
                layer.eval()

        meter = deepcopy(self.train_meter)
        meter.reset()

        total = len(dataloader) if max_iter is None else min(len(dataloader), max_iter)
        # Original ConDU sets seed once at startup; skip per-epoch re-seeding
        # for iteration-based training to match original behavior.
        if max_iter is None:
            init_seed(self.config['seed'] + epoch_idx, self.config['deterministic']) # Ensure Reproducibility
        for b, batch in tqdm(enumerate(dataloader), total=total, disable=(self.rank != 0)):
            if max_iter is not None and b >= max_iter:
                break

            batch['batch_id'] = b

            # These method's LR is updated every iterations, not epochs
            if self.config['classifier']['name'] in ['MOE_ADAPTER4CL', 'DMNSP', 'DMNSP_CIL', 'ConDU']:
                self.scheduler.step(iter_offset + b)

            if self.config["classifier"]["name"] in ['TRGP', 'DMNSP', 'DMNSP_CIL', 'TRGP_CLIP',
                                                    'GPM', 'MoE_Test2', 'API', 'L2P']:
                self.optimizer.zero_grad()
                output, acc, loss = model.observe(batch)
            elif self.config["classifier"]["name"] in ['bic']:
                output, acc, loss = model.observe(batch)
                self.optimizer.zero_grad()
                loss.backward(retain_graph=True)
            else:
                output, acc, loss = model.observe(batch)
                self.optimizer.zero_grad()
                loss.backward()

            self.optimizer.step()

            if self.config["classifier"]["name"] in ['ERACE', 'ERAML']:
                model.add_reservoir()

            meter.update("acc1", 100 * acc)
            meter.update("loss", loss.item())

        return meter

    def _validate(self, task_idx):

        dataloaders = self.test_loader.get_loader(task_idx)

        model = self.model.module if self.distribute else self.model
        model.eval()

        if self.config["classifier"]["name"] == 'bic':
            for layer in model.bias_layers:
                layer.eval()

        per_task_acc = []
        count_all, correct_all = 0, 0

        if self.config['testing_per_task']:

            count_task, correct_task = 0, 0

            with torch.no_grad():
                for t, dataloader in enumerate(dataloaders):
                    correct_task, count_task = 0, 0

                    for b, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc = f"Testing on Task {t} data", disable=self.rank != 0):  # Disable tqdm for non-master processes
                        
                        if self.config['setting'] == 'task-aware':
                            output, acc = model.inference(batch, task_id=t)
                        elif self.config['setting'] == 'task-agnostic':
                            output, acc = model.inference(batch)
                        
                        correct_task += int(acc * batch['label'].shape[0])
                        count_task += batch['label'].shape[0]

                    correct_all += correct_task
                    count_all += count_task

                    if self.distribute:
                        pass

                    per_task_acc.append(round(correct_task * 100 / count_task, 2))

            if self.distribute:
                pass

        else:

            datasets = [dl.dataset for dl in dataloaders]

            all_images = np.concatenate([ds.images for ds in datasets], axis=0)
            all_labels = np.concatenate([ds.labels for ds in datasets], axis=0)

            merged_dataset = deepcopy(datasets[0])
            merged_dataset.images = all_images
            merged_dataset.labels = all_labels

            merged_loader = DataLoader(
                    merged_dataset,
                    shuffle = True,
                    batch_size = self.config['batch_size'],
                    drop_last = False,
                    num_workers = self.config['num_workers'],
                    pin_memory=False
                )

            class_boundaries = []
            start_cls = 0
            for t in range(task_idx + 1):
                n_cls = self.init_cls_num if t == 0 else self.inc_cls_num
                class_boundaries.append((start_cls, start_cls + n_cls))
                start_cls += n_cls

            correct_by_task = np.zeros(task_idx + 1, dtype=int)
            count_by_task = np.zeros(task_idx + 1, dtype=int)

            # 4. 推理
            with torch.no_grad():
                for b, batch in tqdm(enumerate(merged_loader), total=len(merged_loader), desc=f"Testing merged tasks <= {task_idx}", disable=self.rank != 0):

                    if self.config['setting'] == 'task-aware':
                        print('Mostly methods dont support this, set testing_per_task to False')
                        raise NotImplementedError
                        output, acc = model.inference(batch, task_id=None)
                    elif self.config['setting'] == 'task-agnostic':
                        output, acc = model.inference(batch)
                    preds = output.cpu().numpy()

                    labels = batch['label'].cpu().numpy()
                    correct_all += np.sum(preds == labels)

                    count_all += len(labels)

                    # 统计每个 task 的正确率
                    for t, (start, end) in enumerate(class_boundaries):
                        mask = (labels >= start) & (labels < end)
                        if np.any(mask):
                            correct_by_task[t] += np.sum(preds[mask] == labels[mask])
                            count_by_task[t] += np.sum(mask)

            per_task_acc = [round(c * 100 / n, 2) if n > 0 else 0 for c, n in zip(correct_by_task, count_by_task)]

        avg_acc = round(correct_all * 100 / count_all, 2)

        return {
            "avg_acc": avg_acc,
            "per_task_acc": per_task_acc
        }

    def _run_seen_agnostic_diagnosis(self, task_idx):
        """ConDU-only optional diagnosis for agnostic outputs.

        This helper exists only for reproduction-time output analysis. It is not
        required by the original LibContinual trainer path and can be removed
        without affecting generic training or evaluation.
        """
        model = self.model.module if self.distribute else self.model
        if not hasattr(model, 'diagnose_seen_agnostic'):
            return

        diag_cfg = self.config.get('classifier', {}).get('kwargs', {})
        if not diag_cfg.get('diagnose_seen_agnostic', False):
            return

        tasks_cfg = diag_cfg.get('diagnose_seen_tasks', None)
        max_batches = diag_cfg.get('diagnose_seen_max_batches', None)

        if isinstance(tasks_cfg, str):
            if tasks_cfg.lower() == 'all':
                task_ids = list(range(task_idx + 1))
            else:
                try:
                    task_ids = [int(tasks_cfg)]
                except ValueError:
                    task_ids = [0, task_idx] if task_idx > 0 else [0]
        elif isinstance(tasks_cfg, int):
            task_ids = [tasks_cfg]
        elif isinstance(tasks_cfg, (list, tuple)):
            task_ids = [int(t) for t in tasks_cfg]
        else:
            task_ids = [0, task_idx] if task_idx > 0 else [0]

        task_ids = sorted(set(t for t in task_ids if 0 <= t <= task_idx))
        if not task_ids:
            return

        all_loaders = get_all_test_loaders(self.test_loader)

        if self.rank == 0:
            print("================Seen-Task Agnostic Diagnosis================")

        def _fmt_top_items(values, percent=False, topn=4):
            pairs = list(enumerate(values))
            pairs.sort(key=lambda x: x[1], reverse=True)
            parts = []
            for idx, value in pairs[:topn]:
                shown = value * 100 if percent else value
                parts.append(f"T{idx}:{shown:.2f}" + ("%" if percent else ""))
            return "[" + ", ".join(parts) + "]"

        def _model_stats(diag, model_idx):
            return (
                f"max={diag['model_max_logit_mean'][model_idx]:.2f}, "
                f"correct={diag['model_correct_logit_mean'][model_idx]:.2f}, "
                f"margin={diag['model_margin_mean'][model_idx]:.2f}, "
                f"entropy={diag['model_entropy_mean'][model_idx]:.2f}, "
                f"wrong-max={diag['model_wrong_max_logit_mean'][model_idx]:.2f}"
            )

        def _fmt_offtask_experts(diag, own_task, topn=3):
            pairs = [
                (idx, diag['topk_expert_rates'][idx], diag['expert_accs'][idx])
                for idx in range(len(diag['expert_accs']))
                if idx != own_task
            ]
            pairs.sort(key=lambda x: (x[1], x[2]), reverse=True)
            parts = []
            for idx, topk_rate, acc in pairs[:topn]:
                parts.append(
                    f"T{idx}(topk={topk_rate * 100:.2f}%, "
                    f"acc={acc:.2f}, "
                    f"imgExp+txtPre={diag['expert_imgexp_textpre_accs'][idx]:.2f}, "
                    f"imgPre+txtExp={diag['expert_imgpre_textexp_accs'][idx]:.2f}, "
                    f"{_model_stats(diag, idx + 1)})"
                )
            return "[" + "; ".join(parts) + "]" if parts else "[]"

        def _weight_triplet(weights, own_task):
            pretrained = weights[0]
            own = weights[own_task + 1]
            offtask = max(0.0, 1.0 - pretrained - own)
            return pretrained, own, offtask

        def _keep_triplet(keep_rates, own_task):
            pretrained = keep_rates[0]
            own = keep_rates[own_task + 1]
            offtask = 0.0
            for idx, value in enumerate(keep_rates):
                if idx not in (0, own_task + 1):
                    offtask += value
            return pretrained, own, offtask

        def _fmt_weight_summary(diag, own_task):
            pretrained, own, offtask = _weight_triplet(diag['full_model_weight_mean'], own_task)
            fail_pre, fail_own, fail_off = _weight_triplet(diag['full_model_weight_mean_fail'], own_task)
            keep_pre, keep_own, keep_off = _keep_triplet(diag['full_model_kept_rate'], own_task)
            fail_keep_pre, fail_keep_own, fail_keep_off = _keep_triplet(diag['full_model_kept_rate_fail'], own_task)
            return (
                f"full(pre={pretrained * 100:.2f}%, own={own * 100:.2f}%, off={offtask * 100:.2f}%, "
                f"H={diag['full_weight_entropy_mean']:.2f}, kept={diag['full_kept_count_mean']:.2f}, "
                f"keep-pre={keep_pre * 100:.2f}%, keep-own={keep_own * 100:.2f}%, keep-off={keep_off * 100:.2f}%)"
                f", fail|own-correct(pre={fail_pre * 100:.2f}%, own={fail_own * 100:.2f}%, off={fail_off * 100:.2f}%, "
                f"H={diag['full_weight_entropy_mean_fail']:.2f}, kept={diag['full_kept_count_mean_fail']:.2f}, "
                f"keep-pre={fail_keep_pre * 100:.2f}%, keep-own={fail_keep_own * 100:.2f}%, keep-off={fail_keep_off * 100:.2f}%, "
                f"n={diag['own_correct_agnostic_wrong_count']})"
            )

        def _fmt_expert_only_weight_summary(diag, own_task):
            def _fmt_optional(value):
                return "n/a" if value is None else f"{value:.2f}"

            weights = diag.get('experts_only_weight_mean', None)
            if weights is None:
                return "experts-only(n/a)"
            own = weights[own_task]
            offtask = max(0.0, 1.0 - own)
            fail_weights = diag.get('experts_only_weight_mean_fail', None)
            keep_rates = diag.get('experts_only_model_kept_rate', None)
            fail_keep_rates = diag.get('experts_only_model_kept_rate_fail', None)
            if fail_weights is not None:
                fail_own = fail_weights[own_task]
                fail_off = max(0.0, 1.0 - fail_own)
            else:
                fail_own = 0.0
                fail_off = 0.0
            if keep_rates is not None:
                keep_own = keep_rates[own_task]
                keep_off = sum(
                    keep_rates[idx] for idx in range(len(keep_rates)) if idx != own_task
                )
            else:
                keep_own = 0.0
                keep_off = 0.0
            if fail_keep_rates is not None:
                fail_keep_own = fail_keep_rates[own_task]
                fail_keep_off = sum(
                    fail_keep_rates[idx] for idx in range(len(fail_keep_rates)) if idx != own_task
                )
            else:
                fail_keep_own = 0.0
                fail_keep_off = 0.0
            return (
                f"experts-only(own={own * 100:.2f}%, off={offtask * 100:.2f}%, "
                f"H={_fmt_optional(diag['experts_only_weight_entropy_mean'])}, kept={_fmt_optional(diag['experts_only_kept_count_mean'])}, "
                f"keep-own={keep_own * 100:.2f}%, keep-off={keep_off * 100:.2f}%)"
                f", topk-fail|own-correct(own={fail_own * 100:.2f}%, off={fail_off * 100:.2f}%, "
                f"H={_fmt_optional(diag['experts_only_weight_entropy_mean_fail'])}, kept={_fmt_optional(diag['experts_only_kept_count_mean_fail'])}, "
                f"keep-own={fail_keep_own * 100:.2f}%, keep-off={fail_keep_off * 100:.2f}%, "
                f"n={diag['own_correct_topk_wrong_count']})"
            )

        def _fmt_weighted_offtask_experts(diag, own_task, topn=3):
            pairs = []
            full_weights = diag['full_model_weight_mean']
            fail_weights = diag['full_model_weight_mean_fail']
            full_kept = diag['full_model_kept_rate']
            fail_kept = diag['full_model_kept_rate_fail']
            expert_only_weights = diag.get('experts_only_weight_mean', None)
            expert_only_fail_weights = diag.get('experts_only_weight_mean_fail', None)
            expert_only_kept = diag.get('experts_only_model_kept_rate', None)
            expert_only_fail_kept = diag.get('experts_only_model_kept_rate_fail', None)
            for idx in range(len(diag['expert_accs'])):
                if idx == own_task:
                    continue
                model_idx = idx + 1
                pairs.append((
                    idx,
                    fail_weights[model_idx],
                    full_weights[model_idx],
                    diag['expert_accs'][idx],
                ))
            pairs.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)
            parts = []
            for idx, fail_w, full_w, acc in pairs[:topn]:
                extra = ""
                if expert_only_weights is not None:
                    extra += f", ew={expert_only_weights[idx] * 100:.2f}%"
                if expert_only_fail_weights is not None:
                    extra += f", ew-fail={expert_only_fail_weights[idx] * 100:.2f}%"
                if expert_only_kept is not None:
                    extra += f", ek={expert_only_kept[idx] * 100:.2f}%"
                if expert_only_fail_kept is not None:
                    extra += f", ek-fail={expert_only_fail_kept[idx] * 100:.2f}%"
                parts.append(
                    f"T{idx}(w={full_w * 100:.2f}%, fail-w={fail_w * 100:.2f}%, "
                    f"k={full_kept[model_idx] * 100:.2f}%, k-fail={fail_kept[model_idx] * 100:.2f}%{extra}, "
                    f"acc={acc:.2f}, { _model_stats(diag, idx + 1)})"
                )
            return "[" + "; ".join(parts) + "]" if parts else "[]"

        for t in task_ids:
            try:
                diag = model.diagnose_seen_agnostic(
                    all_loaders[t],
                    target_task=t,
                    max_batches=max_batches,
                )
            except Exception as exc:
                if self.rank == 0:
                    print(f" * Task {t}: diagnosis failed with error: {exc}")
                continue

            if self.rank == 0:
                print(f" * Task {t}: own-rank-1={diag['own_expert_rank1_rate'] * 100:.2f}%"
                      f", own-topk={diag['own_expert_topk_rate'] * 100:.2f}%"
                      f", agg={diag['agnostic_aggregation']}"
                      f", pretrained={diag['pretrained_only_acc']:.2f}"
                      f", own-expert={diag['own_expert_only_acc']:.2f}"
                      f", rank1-expert={diag['rank1_selected_expert_acc']:.2f}"
                      f", topk-experts={diag['topk_experts_only_acc'] if diag['topk_experts_only_acc'] is not None else float('nan'):.2f}"
                      f", agnostic={diag['agnostic_current_acc']:.2f}"
                      f", best-fixed-expert={diag['best_fixed_expert_acc']:.2f}")
                if diag['agnostic_aggregation'] != 'mean':
                    extra = ""
                    if diag['agnostic_pretrained_score'] is not None:
                        extra = f", pretrained-score={diag['agnostic_pretrained_score']:.3f}"
                    if diag.get('agnostic_dynamic_topk', False):
                        extra += (
                            f", dynamic-topk=true"
                            f", keep-mass={diag['agnostic_keep_mass']:.3f}"
                            f", keep-src={diag.get('agnostic_keep_mass_source', 'default')}"
                            f", min-keep={diag['agnostic_min_keep']}"
                            f", min-src={diag.get('agnostic_min_keep_source', 'default')}"
                        )
                    if diag.get('agnostic_own_weight_floor', 0.0) > 0.0:
                        extra += (
                            f", own-floor={diag['agnostic_own_weight_floor']:.3f}"
                            f", own-src={diag.get('agnostic_own_weight_floor_source', 'default')}"
                        )
                    if diag.get('agnostic_preserve_own_expert', False):
                        extra += ", preserve-own=true"
                    print(f"   agg-config: temperature={diag['agnostic_weight_temperature']:.3f}{extra}")
                print(f"   rank1-dist={_fmt_top_items(diag['rank1_expert_rates'], percent=True)}"
                      f", topk-dist={_fmt_top_items(diag['topk_expert_rates'], percent=True)}")
                print(f"   expert-accs={_fmt_top_items(diag['expert_accs'], percent=False)}"
                      f", drops(own->topk={diag['own_to_topk_drop']:.2f}, topk->agnostic={diag['topk_to_agnostic_drop']:.2f}, own->agnostic={diag['own_to_agnostic_drop']:.2f})")
                print(f"   weights: {_fmt_weight_summary(diag, t)}")
                print(f"   weights-experts: {_fmt_expert_only_weight_summary(diag, t)}")
                print(f"   when-own-correct: pretrained-wrong={diag['pretrained_wrong_when_own_correct_rate'] * 100:.2f}%"
                      f", rank1-wrong={diag['rank1_wrong_when_own_correct_rate'] * 100:.2f}%"
                      f", topk-wrong={diag['topk_wrong_when_own_correct_rate'] * 100:.2f}%"
                      f", agnostic-wrong={diag['agnostic_wrong_when_own_correct_rate'] * 100:.2f}%"
                      f", agnostic-fixes-own-wrong={diag['agnostic_correct_when_own_wrong_rate'] * 100:.2f}%")
                print(f"   confidence: pretrained({_model_stats(diag, 0)})"
                      f", own({_model_stats(diag, t + 1)})")
                print(f"   own-split: imgExp+txtPre={diag['expert_imgexp_textpre_accs'][t]:.2f}, "
                      f"imgPre+txtExp={diag['expert_imgpre_textexp_accs'][t]:.2f}")
                print(f"   top-offtask={_fmt_offtask_experts(diag, t)}")
                print(f"   weight-offtask={_fmt_weighted_offtask_experts(diag, t)}")

    def _run_reconstruction_diagnosis(self, task_idx):
        """ConDU-only optional diagnosis for expert reconstruction.

        This helper exists only for reproduction-time output analysis. It is not
        required by the original LibContinual trainer path and can be removed
        without affecting generic training or evaluation.
        """
        model = self.model.module if self.distribute else self.model
        if not hasattr(model, 'diagnose_reconstruction'):
            return

        diag_cfg = self.config.get('classifier', {}).get('kwargs', {})
        if not diag_cfg.get('diagnose_reconstruction', False):
            return

        tasks_cfg = diag_cfg.get('diagnose_reconstruction_tasks', None)
        max_batches = diag_cfg.get('diagnose_reconstruction_max_batches', None)

        if isinstance(tasks_cfg, str):
            if tasks_cfg.lower() == 'all':
                compare_tasks = list(range(task_idx + 1))
            else:
                try:
                    compare_tasks = [int(tasks_cfg)]
                except ValueError:
                    compare_tasks = [0, task_idx] if task_idx > 0 else [0]
        elif isinstance(tasks_cfg, int):
            compare_tasks = [tasks_cfg]
        elif isinstance(tasks_cfg, (list, tuple)):
            compare_tasks = [int(t) for t in tasks_cfg]
        else:
            compare_tasks = [0, task_idx] if task_idx > 0 else [0]

        compare_tasks = sorted(set(t for t in compare_tasks if 0 <= t <= task_idx))
        if not compare_tasks:
            return

        all_loaders = get_all_test_loaders(self.test_loader)
        try:
            diag = model.diagnose_reconstruction(
                task_idx,
                all_loaders,
                compare_tasks=compare_tasks,
                max_batches=max_batches,
            )
        except Exception as exc:
            if self.rank == 0:
                print("================Reconstruction Diagnosis================")
                print(f" * Task {task_idx}: reconstruction diagnosis failed with error: {exc}")
            return

        if self.rank == 0:
            print("================Reconstruction Diagnosis================")
            print(f" * Task {task_idx}: raw-avg={diag['raw_avg_acc']:.2f}, reconstructed-avg={diag['reconstructed_avg_acc']:.2f}, avg-drop={diag['avg_drop']:.2f}")
            print(f"   params: rel-l2={diag['param_rel_l2_diff']:.6f}, max-abs={diag['param_max_abs_diff']:.6f}")
            for report in diag['task_reports']:
                print(f"   task {report['task']}: raw={report['raw_finetuned_acc']:.2f}, reconstructed={report['reconstructed_acc']:.2f}, drop={report['drop']:.2f}")

    def _validate_all_tasks(self, task_idx, eval_mode=None):
        """ConDU-only evaluation on ALL tasks (seen + unseen).

        This path exists to reproduce ConDU's multi-dataset evaluation protocol.
        It is not required by the original LibContinual trainer.

        Supports two evaluation modes:
        - "mixed" (default, eval_MTIL_FT.sh):
            Tasks 0..task_idx → task-aware; task_idx+1..N-1 → task-agnostic
        - "agnostic" (eval_agnostic_MTIL_FT.sh):
            ALL tasks → task-agnostic

        The trainer may call this twice on the same checkpoint when
        ``classifier.kwargs.eval_mode == "both"``.

        Returns:
            dict with 'avg_acc' (over all tasks) and 'per_task_acc' (length = task_num)
        """
        all_loaders = get_all_test_loaders(self.test_loader)
        model = self.model.module if self.distribute else self.model
        if not self._uses_condu_full_eval(model):
            raise RuntimeError("_validate_all_tasks is reserved for the explicit ConDU full-evaluation path.")
        model.eval()

        if eval_mode is None:
            eval_mode = self.config.get('classifier', {}).get('kwargs', {}).get('eval_mode', 'mixed')
        if eval_mode not in ('mixed', 'agnostic'):
            raise ValueError(f"Unsupported eval_mode for full evaluation: {eval_mode}")

        per_task_acc = []
        count_all, correct_all = 0, 0

        with torch.no_grad():
            for t, dataloader in enumerate(all_loaders):
                correct_task, count_task = 0, 0

                use_task_aware = (eval_mode == 'mixed' and t <= task_idx and task_idx > 0)
                use_pretrained_only = (
                    eval_mode == 'mixed'
                    and task_idx == 0
                    and t == 0
                    and hasattr(model, 'inference_pretrained_only')
                )
                if use_task_aware:
                    mode_str = "task-aware"
                elif use_pretrained_only:
                    mode_str = "pretrained-only"
                else:
                    mode_str = "task-agnostic"
                for b, batch in tqdm(enumerate(dataloader), total=len(dataloader),
                                     desc=f"Testing Task {t} ({mode_str})",
                                     disable=self.rank != 0):
                    if use_task_aware:
                        output, acc = model.inference(batch, task_id=t)
                    elif use_pretrained_only:
                        output, acc = model.inference_pretrained_only(batch, target_task=t)
                    else:
                        output, acc = model.inference(batch, target_task=t)

                    correct_task += int(acc * batch['label'].shape[0])
                    count_task += batch['label'].shape[0]

                correct_all += correct_task
                count_all += count_task
                per_task_acc.append(round(correct_task * 100 / count_task, 2))

        avg_acc = round(correct_all * 100 / count_all, 2)

        return {
            "avg_acc": avg_acc,
            "per_task_acc": per_task_acc
        }
