"""Two-stage reduction of active prefixes in integer rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def tile_partials(X, LENGTHS, PARTIALS, N: tl.constexpr, C: tl.constexpr,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    length = tl.load(LENGTHS + row)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    active = (columns < N) & (columns < length)
    values = tl.load(X + row * N + columns, mask=active, other=0).to(tl.int64)
    partial = tl.sum(values, axis=0)
    tl.store(PARTIALS + row * C + tile, partial, mask=tile * BLOCK < length)


@triton.jit
def finish_rows(PARTIALS, LENGTHS, OUT, C: tl.constexpr,
                 REDUCE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tiles = tl.arange(0, REDUCE)
    length = tl.load(LENGTHS + row)
    count = tl.cdiv(length, BLOCK)
    partials = tl.load(PARTIALS + row * C + tiles, mask=tiles < C, other=0)
    active_partials = tl.where(tiles < count, partials, 0)
    result = tl.sum(active_partials, axis=0)
    tl.store(OUT + row, result)


def validate_inputs(values, lengths, require_cuda=True):
    def require(condition, message):
        if not condition:
            raise ValueError(message)
        else:
            pass
    require(not torch.is_inference_mode_enabled(), "ordinary execution mode required")
    for value in (values, lengths):
        require(type(value) is torch.Tensor, "ordinary torch.Tensor inputs required")
        require(value.layout == torch.strided and value.is_contiguous(),
                "contiguous strided inputs required")
        require(not value.requires_grad and not value.is_inference(),
                "ordinary non-gradient inputs required")
        require(not value.is_neg() and not value.is_conj(),
                "logical view flags are outside this domain")
        require(not require_cuda or value.is_cuda, "CUDA inputs required by run")
    require(values.ndim == 2, "values must have shape [B,N]")
    batch, width = values.shape
    require(1 <= batch <= 16 and 1 <= width <= 8192,
            "B in [1,16] and N in [1,8192] required")
    require(tuple(lengths.shape) == (batch,), "lengths must have shape [B]")
    require(values.dtype == torch.int16 and lengths.dtype == torch.int32,
            "values int16 and lengths int32 required")
    require(values.device == lengths.device, "inputs must share a device")
    require(bool(((lengths >= 0) & (lengths <= width)).all().item()),
            "each length must be between zero and N")
    return {"batch": batch, "length": width, "valid": True}


def run(values, lengths):
    validate_inputs(values, lengths)
    batch, width = values.shape
    block = 128
    tiles = triton.cdiv(width, block)
    with torch.cuda.device(values.device):
        partials = torch.empty((batch, tiles), device=values.device, dtype=torch.int64)
        output = torch.empty((batch,), device=values.device, dtype=torch.int64)
        tile_partials[(batch, tiles)](values, lengths, partials, N=width,
                                      C=tiles, BLOCK=block, num_warps=4)
        finish_rows[(batch,)](partials, lengths, output, C=tiles,
                              REDUCE=triton.next_power_of_2(tiles),
                              BLOCK=block, num_warps=4)
    return output


def reference(values, lengths):
    """Direct sum over the active prefix; no scratch or tile-summary helpers."""
    validate_inputs(values, lengths, require_cuda=False)
    columns = torch.arange(values.shape[1], device=values.device)
    active = columns[None, :] < lengths[:, None]
    return torch.where(active, values.to(torch.int64), 0).sum(dim=1)


def make_inputs(device="cuda", batch=7, length=513, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randint(-32768, 32768, (batch, length),
                           generator=generator, dtype=torch.int16)
    lengths = torch.randint(0, length + 1, (batch,),
                            generator=generator, dtype=torch.int32)
    return values.to(device), lengths.to(device)
