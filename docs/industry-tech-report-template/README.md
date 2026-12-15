# Industry-Style Preprint LaTeX Template

A clean, modern LaTeX template for technical reports and preprints — inspired by the style used by leading AI labs and tech companies (ByteDance, Meta AI, Google DeepMind, etc.).

## Preview

<p align="center">
  <img src="asset/example.jpg" width="600">
</p>

## Project Structure

```
preprint/
├── paper.tex          # Main document
├── style.cls          # Document class (formatting & macros)
├── custom.bib         # Bibliography
├── resources/
│   └── packages.tex   # Additional packages (optional)
└── figure/
    └── *.png          # Logos and figures
```

## Customization

### Colors

Edit `style.cls` to change the theme:

```latex
\definecolor{spabg}{HTML}{4A90D9}      % Light blue (backgrounds)
\definecolor{spatheme}{HTML}{1E3A5F}   % Dark blue (headings, links)
```

### Logos

Replace images in `preprint/figure/` or modify the header in `style.cls`:

```latex
\fancyhead[L]{\includegraphics[width=30mm]{figure/your-logo.png}}
```

### Remove Institutional Branding

Comment out the `\thispagestyle{firststyle}` line in `style.cls` to remove header logos.


## License

MIT License — feel free to use and modify for your research.
