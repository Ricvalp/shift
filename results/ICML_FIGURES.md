# ReCHUNK figures for ICML 2027

Read this before changing any plot or preparing a paper export. Checked 16 December 2026 against the [ICML 2027 author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) and the official [example paper](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf).

## Conference requirements

- **Omit titles inside the graphic.** Identify components, label both axes, and provide concise curve keys. Center the figure, use dark strokes at least 0.5 pt thick in print, and keep text off gray backgrounds. See [§2.6, Figures](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf#page=3).
- Let the LaTeX template number figures in sequence. Set the caption below the graphic in 9 pt, centered for one line and left aligned for multiple lines. Leave at least 0.1 in above and below the caption. Wide figures use `figure*` at the page top or bottom. See [§2.6, pp. 3–4](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf#page=3).
- The two columns together occupy 6.75 in, including a 0.25 in gap. Each column therefore measures 3.25 in. The manuscript uses 10 pt Times. See [§2.1, Dimensions](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf#page=2).
- Prefer vector PDF for plots and lossless PNG for sharp raster content. The submission PDF should contain only embedded Type 1 fonts. Inspect imported graphics and the compiled submission with `pdffonts`. See [§1.1, pp. 1–2](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf#page=1).

## Project defaults

Use `rechunk/figure_style.py`. These choices keep the arm figure's visual language and make small panels legible.

| At final print size | Project setting |
|---|---|
| Single column | 3.25 in (234 PDF points) |
| Double column | 6.75 in (486 PDF points) |
| Axis labels and panel keys | 10 pt |
| Tick and legend labels | 9–10 pt |
| Main curves | 1.8–2 pt |
| Axis and tick strokes | 0.65–0.9 pt |
| Markers | Distinct shapes with visible outlines |
| Background | White, with no prose or decorative shading |

Keep only compact panel letters, parameter values, units, essential status symbols and legends inside artwork. Put explanations, overlap, pilot status, fallback definitions, sample counts and uncertainty conventions in the manuscript caption where applicable. Keep meaningful missing data visible. Do not silently drop failed cases. Use line style or marker shape as well as color, and check a grayscale print at 100% size.

For the arm figure use orange squares for direct, blue circles for straight and green triangles for mean waypoint. Bent is solid and extended is dashed. The dotted lines in the lower panels are theoretical limits. Stagger markers where two curves coincide. Mention the centered coincidence in the caption. Keep the four-panel version at full text width. Use the separate `-centered` or `-biased` vertical layouts for one column. Avoid scaling a wide overview into a narrow column.

For planar reaching use the four-panel view across both columns. Keep the obstacle and all position axes at equal aspect. Use the same physical limits for unchanged and corrected trajectories. In the caption, distinguish physical steps from prefix interpolation, explain the 0.09 s velocity scale and dotted leader, and identify multiple centerline crossings as a route ambiguity. The two measured arrival velocities remain well defined. Keep the three-method comparison as a companion at the same print width.

## Export from saved results

The original `arm-v2` PDF is a useful reference for color, shape and line encodings. It is 570.16 pt wide and contains column headings, an explanatory sentence and embedded CID TrueType fonts. At one-column width its 9 pt labels would shrink to about 3.7 pt. Keep that file with its original receipt and use a new paper export for the manuscript.

The base Python environment supports previews. Run the following from the project root with the workstation environment active. Use a fresh output directory for each export.

```bash
python -m rechunk plot results/final/experiment-0/arm/run --out results/arm-preview
python -m rechunk plot results/final/experiment-1/planar/run --out results/planar-preview
```

For `--paper`, install a LaTeX distribution with Type 1 fonts, Helvetica, Times, Courier, amsmath, type1cm and dvipng, plus Poppler. On Ubuntu the relevant packages are `texlive-latex-base`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended`, `cm-super-minimal`, `dvipng` and `poppler-utils`.

```bash
python -m rechunk plot results/final/experiment-0/arm/run --paper --out results/arm-paper
for pdf in results/arm-paper/ReCHUNK-two-link-arm*.pdf; do
  pdfinfo "$pdf" | grep 'Page size'
  pdffonts "$pdf"
done
cat results/arm-paper/checks.txt
python -m rechunk plot results/final/experiment-1/planar/run --paper --out results/planar-paper
for pdf in results/planar-paper/ReCHUNK-planar*.pdf; do
  pdfinfo "$pdf" | grep 'Page size'
  pdffonts "$pdf"
done
```

The same flag works on `aggregate` for saved Push-T reports. The paper exporter rejects PDFs with missing font inventories, unembedded fonts or fonts other than Type 1. The default preview uses embedded TrueType. Check the compiled submission again, confirm there is no clipping, and inspect legend placement and line contrast at the intended size. Keep long study overviews for analysis and use the per-phase sheets for publication.

For the full arm graphic, use a caption along these lines after checking the diagnostics.

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{ReCHUNK-two-link-arm.pdf}
  \caption{Expected excess rollout deformation (EERD) for the two-link arm
  under centered ($\beta=0$) and biased ($\beta=1$) perturbations.
  The upper panels show measured EERD with fourth- and sixth-order slope
  guides. The lower panels compare bent-arm EERD divided by $\varepsilon^4$
  with the predicted limits. The two lifts coincide for centered perturbations.}
  \label{fig:two-link}
\end{figure*}
```

For one column use `figure` and `width=\columnwidth`, and describe only the condition shown. Keep private run manifests, local paths and author identifiers outside anonymous submission files.
