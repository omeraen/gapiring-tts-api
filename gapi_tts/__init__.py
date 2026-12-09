import os

# FP32 is part of the model contract, including cuBLAS/cuDNN internals.
# Set this before creating any CUDA session, in addition to use_tf32=0.
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
