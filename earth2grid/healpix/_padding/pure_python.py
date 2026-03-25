# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import sys
from functools import lru_cache
from pathlib import Path

import torch
from typing import Literal

from earth2grid.healpix import core

# most routines in this module use the standard origin=S convention
PIXEL_ORDER = core.XY()

PaddingMode = Literal["karlbauer", "isolat"]


def _xy_with_filled_tile(nside, x1, y1, f1):
    """Handles an points with missing tile information following the HPXPAD strategy

    Missing tiles are defined for face >= 12. 12-16 are the N missing tiles, and
    16-20 the south missing tiles (from W to east).

    Since there is an ambiguity return both x and y.
    """

    # handle missing tiles
    # for N tiles
    # f(x, y) is filled by shuffling from the left
    # case x > y: (x, y) -> (y, )
    # examples  (for nside = 4)
    #   (3, 1)-> (0, 1)
    #   (3, 2) -> (1, 2)
    #   (3, 3) -> (2, 3)
    # generalize
    #   (i, j)-> (i + j, j)  in the missing face
    #   (i' - j, j) -> (i', j)

    is_missing_n_pole_tile = (f1 >= 12) & (f1 < 16)
    west_face = torch.where(is_missing_n_pole_tile, f1 - 13, 0) % 4
    east_face = (west_face + 1) % 4

    # two sets of indices
    def _pad_from_west(x1, y1, west_face):
        f_west = torch.where(is_missing_n_pole_tile & (x1 <= y1), west_face, f1)
        x_west = torch.where(is_missing_n_pole_tile & (x1 < y1), (x1 - y1) % nside, x1)
        x_west = torch.where(is_missing_n_pole_tile & (x1 == y1), nside - 1, x_west)
        y_west = y1
        return x_west, y_west, f_west

    x_west, y_west, f_west = _pad_from_west(x1, y1, west_face)
    y_east, x_east, f_east = _pad_from_west(y1, x1, east_face)

    # S pole
    is_missing_s_pole_tile = (f1 >= 16) & (f1 < 20)
    east_face = (f1 - 16) % 4 + 8
    west_face = (east_face - 9) % 4 + 8

    # two sets of indices
    def _pad_from_east(x1, y1, east_face, f1):
        """Test cases

        (1, 0) -> (0, 0)
        (3, 2) -> (0, 2)
        """
        f_west = torch.where(is_missing_s_pole_tile & (x1 >= y1), east_face, f1)
        # x_west = torch.where(is_missing_s_pole_tile & (x1 > y1), 1(x1-y1) %nside, x1)
        x_west = torch.where(is_missing_s_pole_tile & (x1 > y1), (x1 - y1 - 1) % nside, x1)
        x_west = torch.where(is_missing_s_pole_tile & (x1 == y1), 0, x_west)
        y_west = y1
        return x_west, y_west, f_west

    x_west, y_west, f_west = _pad_from_east(x_west, y_west, east_face, f_west)
    y_east, x_east, f_east = _pad_from_east(y_east, x_east, west_face, f_east)
    return (x_west, y_west, f_west), (x_east, y_east, f_east)


def _get_indices(device, nside, padding, pixel_order=core.XY()):
    """
    Returns flat indices (xy_west, xy_east) for padding a healpix grid.
    """
    pad = padding

    # setup padded grid
    i = torch.arange(-pad, nside + pad, device=device)
    j = torch.arange(-pad, nside + pad, device=device)
    f = torch.arange(12, device=device)
    f, j, i = torch.meshgrid(f, j, i, indexing="ij")

    # convert these ponints to origin=S, clockwise=False order
    # (this is the order expected by local2xy and _xy_with_filled_tile)
    i, j = core.local2local(nside, pixel_order, PIXEL_ORDER, i, j)

    # get indices in source data for target points
    i1, j1, f1 = core.local2xy(nside, i, j, f)

    (i1, j1, f1), (i2, j2, f2) = _xy_with_filled_tile(nside, i1, j1, f1)
    # convert these back to ``pixel_order`` since we will be grabbing
    # data from ``x`` in this order
    i1, j1 = core.local2local(nside, PIXEL_ORDER, pixel_order, i1, j1)
    i2, j2 = core.local2local(nside, PIXEL_ORDER, pixel_order, i2, j2)

    # prepare final flat indexes
    f1 = f1.where(f1 < 12, -1)
    f2 = f2.where(f2 < 12, -1)
    xy_west = torch.flatten(f1 * (nside * nside) + j1 * nside + i1)
    xy_east = torch.flatten(f2 * (nside * nside) + j2 * nside + i2)
    index = torch.stack([xy_west, xy_east], dim=0)
    return index


@lru_cache(maxsize=None)
def _get_indices_isolat_cpu(nside: int, padding: int) -> torch.Tensor:
    """Build isolat index mapping via a modulus oracle (cached on CPU).

    The runtime fast path still uses indexing+gather; this helper only runs
    when we first need indices for a given (nside, padding).
    """
    # Import modulus lazily to avoid hard dependency when earth2grid is used standalone.
    try:
        from physicsnemo.models.dlwp_healpix_layers.healpix_paddings import (
            HEALPixPaddingIsolatitudeReference,
        )
    except Exception:
        # Attempt to load `modulus-uw` from the local uw-research workspace.
        uw_research_root = Path(__file__).resolve().parents[5]
        modulus_root = uw_research_root / "modulus-uw"
        if modulus_root.exists():
            sys.path.insert(0, str(modulus_root))
        from physicsnemo.models.dlwp_healpix_layers.healpix_paddings import (
            HEALPixPaddingIsolatitudeReference,
        )  # type: ignore

    # Modulus HEALPixPaddingIsolatitudeReference expects folded input: [B*F, C, H, W].
    B = 1
    C = 2  # channel0=id, channel1=id^2
    H = nside
    out_m = nside + 2 * padding

    # id layout: face-major, then y, then x (matches earth2grid's flat indexing).
    ids = torch.arange(12 * nside * nside, dtype=torch.float64).reshape(12, nside, nside)
    ch0 = ids
    ch1 = ids * ids

    x_faces = torch.stack((ch0, ch1), dim=1).unsqueeze(0)  # [B, F, C, H, W]
    x_folded = x_faces.reshape(B * 12, C, H, H)

    pad_mod = HEALPixPaddingIsolatitudeReference(padding=padding)
    with torch.no_grad():
        y_folded = pad_mod(x_folded)

    y = y_folded.reshape(B, 12, C, out_m, out_m)
    y0 = y[:, :, 0]  # [B, F, Hpad, Wpad]
    y1 = y[:, :, 1]

    # For corner averages we have:
    #   y0 = (a + b) / 2
    #   y1 = (a^2 + b^2) / 2
    # so we can recover a,b from (a+b) and (a^2+b^2).
    s = 2.0 * y0
    ss = 2.0 * y1
    ab = (s * s - ss) / 2.0
    disc = (s * s - 4.0 * ab).clamp_min(0.0)  # (a-b)^2
    root = disc.sqrt()

    a = ((s + root) / 2.0).round().to(torch.int64)
    b = ((s - root) / 2.0).round().to(torch.int64)

    # Flatten order must match `_get_indices`: face-major, then y, then x.
    a_flat = a[0].reshape(-1).contiguous()
    b_flat = b[0].reshape(-1).contiguous()
    return torch.stack((a_flat, b_flat), dim=0)


def _get_indices_isolat(device, nside, padding, pixel_order=core.XY()):
    """Return isolat index mapping (xy_west, xy_east) for indexing-based pad."""
    if pixel_order != core.HEALPIX_PAD_XY:
        raise NotImplementedError(
            "isolat padding is currently implemented only for earth2grid's HEALPIX_PAD_XY input ordering."
        )

    # Cache per device to avoid repeated CPU->GPU transfers during benchmarks.
    global _INDICES_ISOLAT_DEVICE_CACHE  # type: ignore[var-annotated]
    try:
        _INDICES_ISOLAT_DEVICE_CACHE
    except NameError:  # pragma: no cover
        _INDICES_ISOLAT_DEVICE_CACHE = {}

    key = (device.type, device.index if device.type == "cuda" else -1, nside, padding)
    if key in _INDICES_ISOLAT_DEVICE_CACHE:
        return _INDICES_ISOLAT_DEVICE_CACHE[key]

    idx_cpu = _get_indices_isolat_cpu(nside, padding)
    idx = idx_cpu if device.type == "cpu" else idx_cpu.to(device)
    _INDICES_ISOLAT_DEVICE_CACHE[key] = idx
    return idx


def pad_with_dim(
    x,
    padding: int,
    dim: int = 1,
    pixel_order=core.XY(),
    padding_mode: PaddingMode = "karlbauer",
):
    """Pad a HEALPix grid along a spatial dimension.

    x[dim] is the spatial dim (size 12 * nside**2).

    Implementation notes:
        The core operation is two index_select gathers weighted by a validity
        mask, averaged where both sources are valid (ambiguous corner pixels).

        Alternatives that were benchmarked and rejected:
        - Sparse matmul (W @ x): ~4x slower uncompiled; cuSPARSE is optimized
          for dense sparsity patterns, not 2-nonzeros-per-row matrices.
        - Precomputed nn.Module (Pad): same speed uncompiled, slower compiled.
          torch.compile constant-folds _get_indices (indices depend only on
          nside/padding), so recomputing each call is free when compiled and
          avoids loading index buffers from GPU memory.
        - torch.where with zero-fill: replaced by index_select * weight, which
          avoids materializing zero-filled intermediates and gives the compiler
          a cleaner fuse target (~40% faster compiled).
    """
    dim = dim % x.ndim
    nside = core.npix2nside(x.shape[dim])
    if padding_mode == "karlbauer":
        index = _get_indices(x.device, nside, padding, pixel_order=pixel_order)
    elif padding_mode == "isolat":
        index = _get_indices_isolat(x.device, nside, padding, pixel_order=pixel_order)
    else:
        raise ValueError(f"Invalid padding_mode={padding_mode!r}, expected 'karlbauer' or 'isolat'.")

    shape = [1] * x.ndim
    shape[dim] = index.shape[1]

    valid = index >= 0  # [2, N]
    index = index.clamp_min(0)
    out = x.index_select(dim, index[0]) * valid[0].reshape(shape)
    out = out + x.index_select(dim, index[1]) * valid[1].reshape(shape)
    denom = (valid[0].int() + valid[1].int()).to(x.dtype).reshape(shape)
    return out / denom


def pad(x, padding: int, padding_mode: PaddingMode = "karlbauer"):
    """A padding function compatible with healpixpad inputs

    Args:
        x: (n, f, x, y) or (n, f, c, h, w)
        padding: int
    """
    ndim = 5
    if x.ndim == 4:
        x = x.unsqueeze(2)
        ndim = 4

    # x - (n, f, c, x, y) in origin=N hpx pad order
    n, f, c, nside, _ = x.shape
    x = torch.movedim(x, 1, 2).reshape(n, c, f * nside**2)
    x = pad_with_dim(
        x, padding, dim=-1, pixel_order=core.HEALPIX_PAD_XY, padding_mode=padding_mode
    )
    x = x.reshape(n, c, f, nside + 2 * padding, nside + 2 * padding).movedim(2, 1)

    if ndim == 4:
        x = x.squeeze(2)

    return x
