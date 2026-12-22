from __future__ import annotations

import numpy as np
import pytest

from zlbg.diagnostics import eval_purity_efficiency_z

ELL_Z = 0.025

# 6 LBG-like + 4 contaminants; 5 LBG-like and 2 contaminants selected.
IS_LBG = np.array([True] * 6 + [False] * 4)
SELECTED = np.array([True, True, True, True, True, False, True, True, False, False])
Z_TRUE = np.array([2.0, 3.0, 3.0, 4.0, 2.5, 3.5, 1.0, 1.2, 3.0, 3.0])
# object 2: catastrophic; object 3: |dz| = 0.124, inside ell_z (1 + z_true) = 0.125
# but outside ell_z (1 + z_pred) = 0.1219, so it pins the z_true convention
Z_PRED = np.array([2.0, 3.0, 3.5, 3.876, 2.5, 3.5, 3.0, 3.0, 3.0, 3.0])


def test_tolerance_arguments_are_required() -> None:
    with pytest.raises(TypeError):
        eval_purity_efficiency_z(SELECTED, z_pred=Z_PRED, z_true=Z_TRUE, is_lbg=IS_LBG)
    with pytest.raises(TypeError):
        eval_purity_efficiency_z(SELECTED, z_pred=Z_PRED, z_true=Z_TRUE, is_lbg=IS_LBG, width=ELL_Z)


def test_redshift_purity_is_defined_on_selected_lbg_like() -> None:
    m = eval_purity_efficiency_z(
        SELECTED, z_pred=Z_PRED, z_true=Z_TRUE, is_lbg=IS_LBG, width=ELL_Z, scale_z_by_1pz=True
    )
    assert (m["k"], m["n_selected"], m["n_lbg_selected"], m["n_total"]) == (4, 7, 5, 6)
    np.testing.assert_allclose(m["efficiency"], 100.0 * 4 / 6)
    np.testing.assert_allclose(m["purity"], 100.0 * 4 / 5)  # contaminants excluded
    np.testing.assert_allclose(m["sample_purity"], 100.0 * 4 / 7)
    # sample purity = classification purity x redshift purity
    np.testing.assert_allclose(m["sample_purity"], m["n_lbg_selected"] / m["n_selected"] * m["purity"])


def test_tolerance_scales_with_true_redshift() -> None:
    scaled = eval_purity_efficiency_z(
        SELECTED, z_pred=Z_PRED, z_true=Z_TRUE, is_lbg=IS_LBG, width=ELL_Z, scale_z_by_1pz=True
    )
    flat = eval_purity_efficiency_z(
        SELECTED, z_pred=Z_PRED, z_true=Z_TRUE, is_lbg=IS_LBG, width=0.1, scale_z_by_1pz=False
    )
    assert scaled["k"] == 4
    assert flat["k"] == 3  # |dz| = 0.124 > 0.1
