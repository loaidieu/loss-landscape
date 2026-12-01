"""Check whether matmul RuntimeWarnings on this machine are real or spurious.

NumPy wheels for macOS 14+ on Apple Silicon use Apple's Accelerate BLAS, which can
raise floating-point flags (divide by zero / overflow / invalid value) in matmul
even when every result is correct. This script multiplies matrices of the same
shapes as the MLP's first layer and checks the result against a float64 reference.

  python scripts/check_env.py
"""
import platform
import warnings

import numpy as np

print(f"numpy {np.__version__} | python {platform.python_version()} | {platform.system()} "
      f"{platform.mac_ver()[0] or platform.release()} | {platform.machine()}")
try:
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    print(f"BLAS: {blas.get('name')} {blas.get('version', '')}")
except Exception:  # older NumPy without mode="dicts"
    pass

rng = np.random.default_rng(0)
A = rng.standard_normal((5000, 784)).astype(np.float32)
B = (rng.standard_normal((784, 128)) * np.sqrt(2 / 784)).astype(np.float32)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    C = A @ B
ref = A.astype(np.float64) @ B.astype(np.float64)
finite = bool(np.isfinite(C).all())
rel_err = float(np.abs(C - ref).max() / np.abs(ref).max())
msgs = sorted({str(w.message) for w in caught})
print(f"warnings raised: {msgs or 'none'}")
print(f"result finite: {finite}; max relative error vs float64: {rel_err:.1e}; max |C| = {np.abs(C).max():.1f}")
if msgs and finite and rel_err < 1e-5:
    print("=> The warnings are SPURIOUS: the product is finite and correct. This is the known "
          "Accelerate issue; it is harmless. Upgrading NumPy may remove it.")
elif not msgs:
    print("=> No warnings from matmul here. If you still see them during training, check the "
          "printed losses: NaN/inf means the run diverged (the training scripts now stop on that).")
else:
    print("=> The product is NOT correct on this machine. Please report the output above.")
