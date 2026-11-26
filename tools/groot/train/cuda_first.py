"""Initialise the CUDA context before GR00T loads the model on the host. On the GB10 unified-memory Spark a fresh
CUDA context fails with cudaErrorMemoryAllocation once ~10 GB of host memory is already allocated by the process
(reproduced 2026-11-26 04:27 with a plain torch probe), so the context must exist first. Then run the unmodified
GR00T launch_finetune.py as __main__ with the same argv."""
import runpy, sys, torch
torch.cuda.set_device(0)
torch.zeros(1, device="cuda")
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
