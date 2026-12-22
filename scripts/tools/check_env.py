"""Are the matmul RuntimeWarnings on this Mac real?

On Apple Silicon, NumPy uses Apple's Accelerate BLAS, which can raise "divide by zero" /
"overflow" / "invalid value" warnings in matmul even when the result is fine. This
multiplies matrices with the shapes of the MLP's first layer and compares the result
with a float64 reference.

    python3 -m scripts.tools.check_env
"""
import platform
import warnings

import numpy as np

print(f"numpy {np.__version__} | python {platform.python_version()} | {platform.system()} "
      f"{platform.mac_ver()[0] or platform.release()} | {platform.machine()}")
try:
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    print(f"BLAS: {blas.get('name')} {blas.get('version', '')}")
except Exception:  # older numpy doesn't have mode="dicts"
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
messages = sorted({str(w.message) for w in caught})
print(f"warnings: {messages or 'none'}")
print(f"result finite: {finite}, max relative error vs float64: {rel_err:.1e}, max |C| = {np.abs(C).max():.1f}")
if messages and finite and rel_err < 1e-5:
    print("=> The warnings are harmless: the product is finite and correct (known Accelerate issue).")
elif not messages:
    print("=> No matmul warnings here. If you still see them during training, look at the losses: "
          "NaN/inf means the run really diverged (the training scripts stop then).")
else:
    print("=> The product is NOT correct on this machine, something is wrong.")
