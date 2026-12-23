"""The NVFP4 decoder with numpy, bit-exact with nvfp4effma: packed codes (two E2M1 values per byte), one E4M3 or UE5M3 scale per block of 16 and one amax per tensor.
The bundle of a model (training/imgbundle.py) stores weights this way and decodes them on loading, so it needs neither mlops nor a GPU."""
import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _e4m3_table():
    table = np.empty(256, np.float32)
    for b in range(256):
        sign, e, m = -1. if b & 128 else 1., (b >> 3) & 15, b & 7
        table[b] = np.nan if e == 15 and m == 7 else sign * (m / 8 * 2. ** -6 if e == 0 else (1 + m / 8) * 2. ** (e - 7))
    return table


E4M3 = _e4m3_table()


def scale_table(fmt, amax):
    """lut[scale byte] = (block scale * amax) / (6 * scale_max), the factor of a 16-block (float32)."""
    ue5m3, scale_max = int(fmt[0]), int(fmt[1]) or (114688 if fmt[0] else 448)
    bytes_ = np.arange(256, dtype=np.uint32)
    sb = ((bytes_ << 20).view(np.float32) * np.float32(2. ** 112)) if ue5m3 else E4M3
    return (sb * np.float32(amax)) * (np.float32(1) / np.float32(6 * scale_max))


def dequantize_nvfp4(data, scales, amax, fmt, cols):
    """Decode packed NVFP4 like nvfp4effma. data uint8 [rows, cols/2] (column 2c in the low
    nibble), scales uint8 [rows, >= cols/16], amax float32 [1], fmt = [ue5m3, scale_max]."""
    rows = data.shape[0]
    codes = np.stack([data & 15, data >> 4], -1).reshape(rows, -1)[:, :cols]
    values = E2M1[codes].reshape(rows, cols // 16, 16)
    block = scale_table(fmt, np.asarray(amax, np.float32).reshape(-1)[0])[scales[:rows, :cols // 16]]
    return (values * block[:, :, None]).reshape(rows, cols).astype(np.float32)
