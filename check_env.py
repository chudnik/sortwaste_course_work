import platform
import sys
import torch
import ultralytics

print('OS:', platform.platform())
print('Python:', sys.version)
print('PyTorch:', torch.__version__)
print('Ultralytics:', ultralytics.__version__)
print('CUDA:', torch.cuda.is_available())
print('CUDA build:', torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit('CUDA недоступна. Проверьте драйвер NVIDIA и сборку PyTorch.')
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
print('GPU test:', (torch.ones(2, device='cuda') + 1).tolist())
