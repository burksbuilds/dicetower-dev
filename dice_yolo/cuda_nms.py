"""Work around a CPU-only torchvision install during CUDA YOLO runs."""

from __future__ import annotations


def cuda_nms_available() -> bool:
    import torch
    import torchvision

    if not torch.cuda.is_available():
        return False
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device="cuda")
    scores = torch.tensor([0.9, 0.8], device="cuda")
    try:
        torchvision.ops.nms(boxes, scores, 0.5)
    except NotImplementedError:
        return False
    return True


def enable_cuda_nms_fallback() -> bool:
    """Use Ultralytics NMS when torchvision has no CUDA kernel.

    Returns True when the fallback was installed.
    """
    import torch

    if not torch.cuda.is_available() or cuda_nms_available():
        return False

    import torchvision
    from ultralytics.utils.nms import TorchNMS

    def nms(boxes, scores, iou_threshold):
        return TorchNMS.nms(boxes, scores, iou_threshold)

    torchvision.ops.nms = nms
    print(
        "torchvision CUDA NMS is missing. Using the Ultralytics NMS fallback. "
        "For the matching CUDA build, reinstall torch and torchvision from the same wheel index.",
        flush=True,
    )
    return True
