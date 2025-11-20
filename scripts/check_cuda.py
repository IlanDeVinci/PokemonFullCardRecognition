
import torch, sys
print("python:", sys.version.splitlines()[0])
print("torch:", getattr(torch, "__version__", None))
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())
print("torch.version.cuda:", getattr(torch.version, "cuda", None))
if torch.cuda.is_available():
    try:
        print("device name:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("get_device_name error:", e)
