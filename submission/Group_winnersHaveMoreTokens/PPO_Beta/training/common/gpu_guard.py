"""Pick a device: wait until enough GPU memory is free, otherwise use the CPU. Useful on a shared GPU.
"""
import subprocess
import time


def free_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=10,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception as e:
        print(f"[gpu_guard] nvidia-smi check failed ({e}); assuming GPU unavailable, treat as 0 MiB free")
        return 0


def wait_for_vram(min_free_mib: int = 2560, poll_seconds: int = 30, max_wait_seconds: int = 3600,
                   on_wait=None) -> bool:
    """Block until at least `min_free_mib` is free; return False after `max_wait_seconds`."""
    waited = 0
    while True:
        free = free_vram_mib()
        if free >= min_free_mib:
            return True
        if on_wait:
            on_wait(free, waited)
        else:
            print(f"[gpu_guard] only {free} MiB free (<{min_free_mib}); waiting {poll_seconds}s and retrying "
                  f"(waited {waited}s so far)")
        if waited >= max_wait_seconds:
            print(f"[gpu_guard] gave up after {waited}s; proceeding without the GPU-free guarantee")
            return False
        time.sleep(poll_seconds)
        waited += poll_seconds


def pick_device(min_free_mib: int = 2560, max_wait_seconds: int = 1800):
    """Returns 'cuda' if VRAM is free (waiting/retrying up to max_wait_seconds),
    else 'cpu'. Never raises."""
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    ok = wait_for_vram(min_free_mib, max_wait_seconds=max_wait_seconds)
    return "cuda" if ok else "cpu"
