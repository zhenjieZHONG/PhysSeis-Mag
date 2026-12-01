import torch

from config import Config
from models import create_model, load_checkpoint
from utils import *
from .preprocess import SeismicDataset
from .validate import validate


def test_worker(args, device) -> float:
    logger.set_logger("test")

    model_inputs, model_labels, model_tasks = Config.get_model_config_(
        args.model_name, "inputs", "labels", "eval"
    )
    in_channels = Config.get_num_inchannels(model_name=args.model_name)
    test_dataset = SeismicDataset(
        args=args,
        input_names=model_inputs,
        label_names=model_labels,
        task_names=model_tasks,
        mode="test",
    )

    test_sampler = (
        torch.utils.data.DistributedSampler(test_dataset, shuffle=False)
        if is_dist_avail_and_initialized()
        else None
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=args.pin_memory,
        num_workers=args.workers,
        sampler=test_sampler,
    )

    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, device=device)
        logger.info(f"Model loaded: {args.checkpoint}")
    else:
        raise ValueError("`checkpoint` must be provided for test mode.")

    loss_fn = Config.get_loss(model_name=args.model_name).to(device)

    # Skip intermediate Stage-1/Stage-2 weight loading when evaluating a full checkpoint directly
    model_kwargs = {
        "in_channels": in_channels,
        "in_samples": args.in_samples,
    }
    if "mfc_care_ft" in args.model_name:
        model_kwargs["stage1_ckpt_path"] = None
    if "morse_ft" in args.model_name:
        model_kwargs["stage2_ckpt_path"] = None

    model = create_model(model_name=args.model_name, **model_kwargs)
    if checkpoint is not None and "model_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_dict"])
        logger.info("Loaded model state_dict from checkpoint.")

    if is_main_process():
        logger.info(f"Model parameters: {count_parameters(model)}")

    model = model.to(device)

    if is_dist_avail_and_initialized():
        local_rank = get_local_rank()
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            find_unused_parameters=args.find_unused_parameters,
        )
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    test_loss, test_metrics_dict = validate(
        args, model_tasks, model, loss_fn, test_loader, 0, device, testing=True
    )

    if is_main_process():
        test_metrics_str = "* "
        for task in model_tasks:
            test_metrics_str += f"[{task.upper()}]{test_metrics_dict[task]} "
        logger.info(test_metrics_str)

    return test_loss