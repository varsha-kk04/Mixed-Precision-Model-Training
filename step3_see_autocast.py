import torch

print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(4, 4, device="cuda")

print("\nWithout autocast:")
with torch.autocast(device_type="cuda", enabled=False):
    y = x @ x
    print("Input dtype :", x.dtype)
    print("Output dtype:", y.dtype)

print("\nWith autocast:")
with torch.autocast(device_type="cuda", dtype=torch.float16):
    y = x @ x
    print("Input dtype :", x.dtype)
    print("Output dtype:", y.dtype)