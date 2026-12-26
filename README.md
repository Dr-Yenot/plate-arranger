# Plate Arranger

A fast and lightweight native Windows app for arranging STLs on build plates. Plate Arranger can open STL or 3MF files. Dozens of models can be loaded at once without experiencing a loss in smoothness. Models can be rotated, scaled, and neatly arranged before being exported as a 3MF. Plate Arranger doesn't slice models itself.

![Plate Arranger with 20 models in neat rows](docs/screenshot.png)

## Download

Get the zip from the [latest release](https://github.com/Dr-Yenot/plate-arranger/releases/latest), unzip it and run `PlateArranger.exe`. There is nothing to install.

The app isn't code-signed, so Windows may show "Windows protected your PC". Choose **More info**, then **Run anyway**.

## Features

- Opens and saves 3MF projects with several plates, and imports STL files by drag and drop
- Move, rotate, scale, lay on face, merge and split
- Neat rows with equal spacing, compact packing, align and even gaps
- Make copies or fill a plate with one click
- Snap to grid, and a warning when models touch
- Undo and redo, autosave and crash recovery
- 17 themes: click the theme button for the next one, right click to choose

## Controls

| Input | Action |
| --- | --- |
| Left drag | Orbit, or move a model |
| Right drag | Pan |
| Middle drag | Look around |
| Wheel | Zoom |
| Shift + W A S D Q E | Move the camera |
| Double-click a plate | Centre it |
| Ctrl + click, Shift + drag | Select several |
| M, R, S, F, A | Move, rotate, scale, lay on face, arrange |
| G | Snap to grid |
| Z | View all |
| Ctrl + C, X, V | Copy, cut, paste |
| Ctrl + Z, Ctrl + Y | Undo, redo |

## Good to know

- New projects use the Bambu Lab A1 mini plate (180 × 180 mm). For another printer, start from a 3MF saved for it.
- The first time you save over a file you opened, the original is kept next to it as `name - backup.3mf`.
- Importing, merging or splitting drops the cut tool's history from the project.
- Plate thumbnails are removed when plates are added or removed. Your slicer makes new ones.

## Build from source

Install [Rust](https://rustup.rs) and the Visual Studio C++ build tools, then run:

```
cargo test --release
cargo build --release
```

The app is written to `target/release/PlateArranger.exe`.

## Licence

[MIT](LICENSE). Libraries used are listed in [THIRD-PARTY-LICENSES.txt](THIRD-PARTY-LICENSES.txt).

This project isn't affiliated with or endorsed by Bambu Lab.
