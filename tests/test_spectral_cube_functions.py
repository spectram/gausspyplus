"""The same physical cube stored with an ascending and a descending velocity axis must give the same results
(issues #18 and #21)."""

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

from gausspyplus.processing.moment_masking import MomentMask
from gausspyplus.processing.spectral_cube_functions import moment_map, spectral_smoothing

VELOCITIES = np.arange(-20.0, 21.0)  # km/s
NY, NX = 8, 8


def make_cube(descending, noise=0.0):
    """One Gaussian line in every pixel, its amplitude varying over the field; optional Gaussian noise."""
    spectrum = 2.0 * np.exp(-0.5 * ((VELOCITIES - 5.0) / 3.0) ** 2)
    amplitudes = np.linspace(0.5, 1.5, NY * NX).reshape(NY, NX)
    data = spectrum[:, None, None] * amplitudes[None, :, :]
    data += np.random.default_rng(0).normal(0, noise, data.shape)

    header = fits.Header()
    for axis, (ctype, cunit, crval, cdelt) in enumerate(
        [("GLON-CAR", "deg", 30.0, -0.01), ("GLAT-CAR", "deg", 0.0, 0.01), ("VELO-LSR", "km/s", VELOCITIES[0], 1.0)],
        start=1,
    ):
        header[f"CTYPE{axis}"], header[f"CUNIT{axis}"] = ctype, cunit
        header[f"CRVAL{axis}"], header[f"CDELT{axis}"], header[f"CRPIX{axis}"] = crval, cdelt, 1.0
    header["BUNIT"] = "K"
    if descending:
        data = data[::-1]
        header["CRVAL3"], header["CDELT3"] = VELOCITIES[-1], -1.0
    return data.copy(), header


@pytest.mark.parametrize("order", [0, 1, 2])
def test_moment_map_is_independent_of_axis_direction(order):
    #  moments 1 and 2 are only meaningful without noise
    ascending, descending = [
        moment_map(hdu=fits.PrimaryHDU(*make_cube(flip)), order=order).data for flip in (False, True)
    ]
    np.testing.assert_allclose(descending, ascending)
    if order == 0:
        assert np.all(ascending > 0)


def test_spectral_smoothing_is_independent_of_axis_direction():
    smoothed = []
    for flip in (False, True):
        data, _ = spectral_smoothing(
            *make_cube(flip), current_resolution=1 * u.km / u.s, target_resolution=4 * u.km / u.s
        )
        smoothed.append(data[::-1] if flip else data)
    np.testing.assert_allclose(smoothed[1], smoothed[0])


def test_moment_masking_is_independent_of_axis_direction(tmp_path):
    masked = []
    for flip in (False, True):
        path = tmp_path / f"cube_{'descending' if flip else 'ascending'}.fits"
        fits.writeto(path, *make_cube(flip, noise=0.05))
        moment_mask = MomentMask()
        moment_mask.path_to_file = str(path)
        moment_mask.use_ncpus, moment_mask.verbose = 1, False
        moment_mask.moment_masking()
        masked.append(moment_mask.data[::-1] if flip else moment_mask.data)
    #  the mask must keep some of the cube and remove some, otherwise the comparison says nothing
    assert 0 < np.count_nonzero(masked[0]) < masked[0].size
    np.testing.assert_allclose(masked[1], masked[0])
