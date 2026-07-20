# DESI LBG spectra — provenance / origin catalogue

Generated: 2026-07-08 07:11:59

This catalogue traces every spectrum used in the DESI Lyman-Break-Galaxy (LBG)
classification/redshift analysis for zlbg and lbgnet back to its public DESI source.
Each row points to a `(TARGETID, coadd file)` pair together with the metadata needed to retrieve
the spectrum from the DESI spectroscopic reductions. A given object appears in
several coadd files (different depths and reductions), so it spans multiple rows;
the external test samples (`t26_SUPRIME`, `XMM`) have exactly one row per TARGETID because only
one spectral element was used in the test dataset.

## Files
- `spectra_provenance.parquet` — full catalogue (14971 rows).
- `spectra_provenance.csv` — identical, human-readable.
- `spectra_provenance_columns.json` — column dictionary.

## Samples / origins
- **VI** — visually-inspected LBGs on tile **80871** (deep-fuji SV1), at depths
  `max`, `120min`, `60min`.
- **ELG / QSO** — deep VI contaminant samples (tiles 80605–80608, SV), depths `4x`, `1x`.
- **t26_SUPRIME** — Tertiary 26 SUPRIME-selected LBGs (healpix, loa production).
- **XMM** — Tertiary 15 XMM-field LBGs (healpix, loa production).

## Reproducing the spectra
Each row gives `file_path`, the DESI `TARGETID`, the `coadd_grouping`
(cumulative tile or healpix), the `data_release`, and the observation metadata
(`mjd_*`, `nights`, `coadd_exptime`). The spectrum can be re-extracted from the
coadd file at `file_path` by selecting the matching `TARGETID` in its `FIBERMAP`,
using the public DESI data (see the DESI Data Release documentation).

## Notes
- `healpix` uses the DESI-standard NSIDE=64 nested scheme; for healpix coadds it
  is taken from the file header, otherwise recomputed from `(ra, dec)`.
- `split` records, with a single flag per object, which set each object belongs
  to for the `data_fiducial` configuration: `train` / `val` are the internal
  training / validation splits, `test` is the independent external sample
  (`t26_SUPRIME`, `XMM`), and `unused` marks ingested objects not assigned to any
  of these. 
