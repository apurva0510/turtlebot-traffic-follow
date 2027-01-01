"""Bound CPU parallelism when lane and sign models share a workstation."""


def limit_inference_threads(model, threads=1):
    """Reapply the limit after Ultralytics selects its inference device.

    CPU backend setup resets torch's thread count, so setting environment
    variables or calling set_num_threads only before predict is insufficient.
    """
    import cv2
    import torch

    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError('inference_cpu_threads must be a positive integer')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(threads)

    def apply_limit(predictor):
        torch.set_num_threads(threads)

    model.add_callback('on_predict_start', apply_limit)
