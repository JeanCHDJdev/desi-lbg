from scipy.interpolate import interp1d
from numpy import zeros, arange, array
from .io_lbg import wave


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


absorber_IGM = {
    "Halpha": 6562.8,
    "OIII(5007)": 5006.843,  # change value compared to QuasarNet
    "OIII(4959)": 4958.911,  # change value compared to QuasarNet
    "Hbeta": 4862.68,
    "OII(doublet)": 3726.032,
    "MgI(2853)": 2852.96,
    "MgII(2804)": 2803.5324,
    "MgII(2796)": 2796.3511,
    "FeII(2600)": 2600.1724835,
    "FeII(2587)": 2586.6495659,
    "MnII(2577)": 2576.877,
    "FeII(2383)": 2382.7641781,
    "FeII(2374)": 2374.4603294,
    "FeII(2344)": 2344.2129601,
    "CIII(1909)": 1908.734,
    "AlIII(1863)": 1862.79113,
    "AlIII(1855)": 1854.71829,
    "AlII(1671)": 1670.7886,
    "FeII(1608)": 1608.4511,
    "CIV(1551)": 1550.77845,
    "CIV(eff)": 1549.06,
    "CIV(1548)": 1548.2049,
    "SiII(1527)": 1526.70698,
    "SiIV(1403)": 1402.77291,
    "SiIV(1394)": 1393.76018,
    "CII(1335)": 1334.5323,
    "SiII(1304)": 1304.3702,
    "OI(1302)": 1302.1685,
    "SiII(1260)": 1260.4221,
    "NV(1243)": 1242.804,
    "NV(1239)": 1238.821,
    "LYA(em)": 1217.5,  # LBG line partially absorbed
    "LYA": 1215.67,
    "SiIII(1207)": 1206.500,
    "NI(1200)": 1200.0,
    "SiII(1193)": 1193.2897,
    "SiII(1190)": 1190.4158,
    "CIII(1175)": 1175.0,  # to be updated with exact value....
    "OI(1039)": 1039.230,
    "OVI(1038)": 1037.613,
    "OVI(1032)": 1031.912,
    "LYB": 1025.72,
}
