from scipy.interpolate import interp1d
from numpy import zeros, arange, array
from .io_lbg import wave, absorber_IGM


def process_preds(preds, lines):
    """
    Convert network predictions to c_lines, z_lines and z_best

    Arguments:
    preds: float, array
        model predictions, output of model.predict

    lines: string, array
        list of line names

    lines_bal: string, array
        list of BAL line names

    Returns:
    c_line: float, array
        line confidences, shape: (nlines, nspec)
    z_line: float, array
        line redshifts, shape: (nlines, nspec)
    zbest: float, array
        redshift of highest confidence line, shape: (nspec)
    """
    assert len(lines) == len(preds)

    nspec, nboxes = preds[0].shape
    nboxes //= 2
    print("INFO: nspec = {}, nboxes={}".format(nspec, nboxes))
    nlines = len(lines)
    c_line = zeros((nlines, nspec))
    z_line = zeros((nlines, nspec))
    i_to_wave = interp1d(
        arange(len(wave)), wave, bounds_error=False, fill_value="extrapolate"
    )

    for il in range(len(lines)):
        l = absorber_IGM[lines[il]]
        j = preds[il][:, :nboxes].argmax(axis=1)
        offset = preds[il][arange(nspec, dtype=int), nboxes + j]
        c_line[il] = preds[il][:, :nboxes].max(axis=1)
        z_line[il] = i_to_wave((j + offset) * len(wave) / nboxes) / l - 1

    zbest = z_line[c_line.argmax(axis=0), arange(nspec)]
    zbest = array(zbest)

    return c_line, z_line, zbest
