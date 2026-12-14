# Validation of the v2 result figures

Result: **PASS** (0 errors).

Run `python final_report_assets_v2/scripts/validate_figures.py` from the repository root (ml environment). It shares no code with the figure scripts and only reads files.

| check | count |
|---|---|
| plotted values (estimates and CI bounds) equal to their source cell × scale | 2305 |
| derived values recomputed (pattern share, Figure 5e) | 9 |
| table values traced to the original result exports | 1259 |
| table-row arithmetic (sum of separate, joint − sum) | 8 |
| panels with the expected number of values | 19 |
| selections re-derived (strongest heads, selected heads and order, GPT-2 heads, residual positions) | 10 |
| figure and panel files present (PNG 600 dpi, PDF with embedded fonts, no Type 3) | 44 |

Signed values are kept: 347 plotted values are negative; 4 normalized recoveries in Figure 2c are above 100%. No value is clipped or rescaled other than the stated ×100 conversions to percent.

Fonts embedded in the PDFs: NimbusRoman-Bold,NimbusRoman-Regular; NimbusRoman-Bold,NimbusRoman-Regular,STIXGeneral-Italic,STIXGeneral-Regular; NimbusRoman-Regular; NimbusRoman-Regular,STIXGeneral-Italic,STIXGeneral-Regular.
