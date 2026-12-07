"""Synthetic unit tests for v3.export.trace."""

from __future__ import annotations

import numpy as np

from v3.export.trace import _nearest_ref_patches, _pca3_rgb


def test_pca3_rgb_and_nearest_ref_patches() -> None:
    """Verify PCA(3) RGB image dimensions and nearest-ref patch correspondence."""
    rng = np.random.default_rng(0)
    refs = [rng.normal(0.0, 1.0, size=(4, 4, 16)).astype(np.float32) for _ in range(4)]
    query = refs[2].copy()  # exact match to ref #2

    img = _pca3_rgb(refs, query)
    assert img.size == (4, 4)
    assert img.mode == "RGB"

    nn = _nearest_ref_patches(query, refs)
    assert len(nn) == 16
    for cell_idx, (ref_i, ref_cell, dist) in enumerate(nn):
        assert ref_i == 2
        assert ref_cell == cell_idx
        assert dist < 1e-4
