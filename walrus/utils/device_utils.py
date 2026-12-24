import math
from typing import Optional

import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    pass


_MUSA_DFT_MAX_AXIS_SIZE = 512
_MUSA_DFT_MATRIX_CACHE = {}


def _get_dft_cos_sin(n: int, device: torch.device, dtype: torch.dtype, inverse: bool = False):
    key = (n, str(device), dtype, inverse)
    cached = _MUSA_DFT_MATRIX_CACHE.get(key)
    if cached is not None:
        return cached
    k = torch.arange(n, device=device, dtype=dtype)
    sign = 2.0 if inverse else -2.0
    angle = (sign * math.pi / n) * (k[:, None] * k[None, :])
    pair = (torch.cos(angle), torch.sin(angle))
    _MUSA_DFT_MATRIX_CACHE[key] = pair
    return pair


def musa_fftn_gemm(
    x: torch.Tensor,
    s=None,
    dim=None,
    norm: Optional[str] = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Compute N-D DFT/IDFT on MUSA via muBLAS GEMM to avoid muFFT teardown SIGSEGV."""
    if dim is None:
        dims = tuple(range(x.ndim))
    elif isinstance(dim, int):
        dims = (dim,)
    else:
        dims = tuple(dim)
    dims = tuple(d % x.ndim for d in dims)

    if s is not None:
        for d, target_n in zip(dims, s):
            cur_n = x.shape[d]
            if target_n < cur_n:
                x = x.narrow(d, 0, target_n)
            elif target_n > cur_n:
                pad_shape = list(x.shape)
                pad_shape[d] = target_n - cur_n
                x = torch.cat(
                    [x, torch.zeros(pad_shape, device=x.device, dtype=x.dtype)], dim=d
                )

    if x.is_complex():
        real = x.real
        imag = x.imag
    else:
        real = x.to(torch.float32) if x.dtype not in (torch.float32, torch.float64) else x
        imag = torch.zeros_like(real)

    dtype = real.dtype
    device = real.device
    total_n = 1
    for d in dims:
        n = real.shape[d]
        total_n *= n
        if n == 1:
            continue
        cos_m, sin_m = _get_dft_cos_sin(n, device=device, dtype=dtype, inverse=inverse)
        r = real.movedim(d, -1)
        im = imag.movedim(d, -1)
        new_r = torch.matmul(r, cos_m) - torch.matmul(im, sin_m)
        new_im = torch.matmul(r, sin_m) + torch.matmul(im, cos_m)
        real = new_r.movedim(-1, d)
        imag = new_im.movedim(-1, d)

    if norm == "ortho":
        scale = 1.0 / math.sqrt(total_n)
        real = real * scale
        imag = imag * scale
    elif (not inverse and norm == "forward") or (inverse and norm in (None, "backward")):
        scale = 1.0 / total_n
        real = real * scale
        imag = imag * scale

    return torch.complex(real, imag)


def patch_the_well_spectral_for_musa() -> None:
    """Patch the_well's spectral fftn/ifftn on MUSA to use muBLAS GEMM DFT for small/medium axes."""
    if not has_musa():
        return
    try:
        import the_well.benchmark.metrics.spectral as _well_spectral
    except ImportError:
        return
    if getattr(_well_spectral, "_musa_compat_patched", False):
        return

    _orig_fftn = _well_spectral.fftn
    _orig_ifftn = _well_spectral.ifftn

    def _musa_safe_fftn(x: torch.Tensor, meta) -> torch.Tensor:
        if x.device.type == "musa":
            spatial_dims = tuple(range(-meta.n_spatial_dims - 1, -1))
            if all(x.shape[d] <= _MUSA_DFT_MAX_AXIS_SIZE for d in spatial_dims):
                return musa_fftn_gemm(x, dim=spatial_dims, inverse=False)
        return _orig_fftn(x, meta)

    def _musa_safe_ifftn(x: torch.Tensor, meta) -> torch.Tensor:
        if x.device.type == "musa":
            spatial_dims = tuple(range(-meta.n_spatial_dims - 1, -1))
            if all(x.shape[d] <= _MUSA_DFT_MAX_AXIS_SIZE for d in spatial_dims):
                return musa_fftn_gemm(x, dim=spatial_dims, inverse=True)
        return _orig_ifftn(x, meta)

    _well_spectral.fftn = _musa_safe_fftn
    _well_spectral.ifftn = _musa_safe_ifftn
    _well_spectral._musa_compat_patched = True


def has_musa() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


def get_device_type() -> str:
    if has_musa():
        return "musa"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_default_device(local_rank: Optional[int] = None) -> torch.device:
    dev_type = get_device_type()
    if dev_type == "cpu":
        return torch.device("cpu")
    if local_rank is not None:
        return torch.device(f"{dev_type}:{int(local_rank)}")
    return torch.device(dev_type)


def set_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.set_device(device)
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)


def max_memory_allocated(device: Optional[torch.device] = None) -> int:
    dev_type = device.type if device is not None else get_device_type()
    if dev_type == "musa" and has_musa():
        return torch.musa.max_memory_allocated()
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    return 0


def reset_peak_memory_stats(device: Optional[torch.device] = None) -> None:
    dev_type = device.type if device is not None else get_device_type()
    if dev_type == "musa" and has_musa():
        torch.musa.reset_peak_memory_stats()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def empty_cache(device: Optional[torch.device] = None) -> None:
    dev_type = device.type if device is not None else get_device_type()
    if dev_type == "musa" and has_musa():
        torch.musa.empty_cache()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
