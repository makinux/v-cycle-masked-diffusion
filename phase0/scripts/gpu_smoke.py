"""dev187 (gfx1151) GPU smoke test: staged, unbuffered, records throughput."""
import resource
import time

import torch

print("memlock (soft, hard):", resource.getrlimit(resource.RLIMIT_MEMLOCK), flush=True)
print("step1 count:", torch.cuda.device_count(), flush=True)
print("step2 name:", torch.cuda.get_device_name(0), flush=True)
x = torch.randn(64, 64, device="cuda")
print("step3 alloc OK", flush=True)
print("step4 fp32 matmul:", (x @ x).sum().item(), flush=True)
a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
b = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()
dt = (time.time() - t0) / 10
print(f"step5 bf16 4096^2 matmul: {dt * 1000:.1f} ms -> {2 * 4096**3 / dt / 1e12:.1f} TFLOPS", flush=True)
s = torch.softmax(c.float(), dim=-1)
print("step6 fp32 softmax rowsum:", float(s[0].sum()), flush=True)
print("ALL OK", flush=True)
