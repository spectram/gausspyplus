"""Turn a decomposition pickle into per-pixel component arrays in velocity units, e.g. for maps."""
import pickle
from pathlib import Path
from typing import Dict, Union

import numpy as np
from astropy import units as u
from astropy.wcs import WCS

from gausspyplus.decomposition.gaussian_functions import CONVERSION_STD_TO_FWHM
from gausspyplus.processing.spectral_cube_functions import correct_header


def components_to_arrays(
    path_to_decomp_file: Union[str, Path],
    path_to_pickle_file: Union[str, Path],
    vel_unit: u.UnitBase = u.km / u.s,
) -> Dict[str, np.ndarray]:
    """Collect the fitted Gaussian components of every pixel in arrays.

    Parameters
    ----------
    path_to_decomp_file : Decomposition pickle of any stage (decompose, or spatial fitting phase 1, 2 or 3).
    path_to_pickle_file : Prepared pickle (from GaussPyPrepare) that the decomposition was run on.
    vel_unit : Unit of the returned velocities and velocity dispersions.

    Returns
    -------
    Dictionary with
        'n_components' : (ny, nx) integer array; 0 for pixels without a fit.
        'amplitude' : (ncomps_max, ny, nx) array, in the intensity unit of the cube.
        'velocity' : (ncomps_max, ny, nx) array of centroids, on the velocity axis (and frame) of the cube.
        'velocity_dispersion' : (ncomps_max, ny, nx) array of standard deviations (positive, also for cubes whose
            velocity axis is descending).
    Components are sorted by decreasing amplitude, so index 0 is the brightest one; unused entries are NaN.

    """
    with open(path_to_pickle_file, "rb") as file:
        prepared = pickle.load(file, encoding="latin1")
    with open(path_to_decomp_file, "rb") as file:
        decomposition = pickle.load(file, encoding="latin1")

    header = correct_header(prepared["header"])
    wcs = WCS(header)
    to_unit = wcs.wcs.cunit[2].to(vel_unit)
    channel_width = abs(wcs.wcs.cdelt[2]) * to_unit

    shape = (header["NAXIS2"], header["NAXIS1"])
    n_components = np.zeros(shape, dtype=int)
    for (yi, xi), ncomps in zip(prepared["location"], decomposition["N_components"]):
        n_components[yi, xi] = ncomps or 0

    arrays = {
        key: np.full((n_components.max(),) + shape, np.nan)
        for key in ["amplitude", "velocity", "velocity_dispersion"]
    }
    for idx, (yi, xi) in enumerate(prepared["location"]):
        ncomps = n_components[yi, xi]
        if ncomps == 0:
            continue
        amps = np.array(decomposition["amplitudes_fit"][idx])
        order = np.argsort(-amps, kind="stable")
        means = np.array(decomposition["means_fit"][idx])[order]
        fwhms = np.array(decomposition["fwhms_fit"][idx])[order]
        arrays["amplitude"][:ncomps, yi, xi] = amps[order]
        arrays["velocity"][:ncomps, yi, xi] = wcs.wcs_pix2world(xi, yi, means, 0)[2] * to_unit
        arrays["velocity_dispersion"][:ncomps, yi, xi] = fwhms / CONVERSION_STD_TO_FWHM * channel_width

    return {"n_components": n_components, **arrays}
