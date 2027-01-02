# KiCad Flex Viewer

[![Tests](https://github.com/Aightech/flexviz/actions/workflows/tests.yml/badge.svg)](https://github.com/Aightech/flexviz/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

See your flex PCB folded in 3D, straight from the KiCad PCB Editor. KiCad's own 3D viewer only shows flex boards flat.

![A flex board with eight folds in the viewer](docs/images/viewer.png)

[Watch the demo on YouTube](https://youtu.be/HmH2Al12qMI)

## Features

- Mark a fold by selecting a line and entering the angle and bend radius
- Adjust every bend angle live in 3D, and save the angles to the board
- Show traces, pads, components, 3D models and stiffeners
- Get warnings for tight bends, and for stiffeners or components in a bend
- Export the folded board to STEP, OBJ or STL

## Install

| KiCad | Download | Notes |
|---|---|---|
| 7, 8, 9, 10 | [flexviz-1.2.0.zip](https://github.com/Aightech/flexviz/releases/tag/v1.2.0) | Needs PyOpenGL |
| 11 | [flexviz-1.3.0.zip](https://github.com/Aightech/flexviz/releases/tag/v1.3.0) | Preview, for KiCad 11 release candidates |

In KiCad, open **Plugin and Content Manager**, click **Install from File...**, select the ZIP, and restart KiCad.

On KiCad 7 to 10 you also need to install PyOpenGL and numpy once. The [installation guide](docs/INSTALLATION.md) has the command for each system.

## Use

1. Draw a line on `User.1` where the board should fold, and select it.
2. Click **Create Fold** and enter the angle and bend radius. A positive angle folds toward you.
3. Click **Open Fold Viewer**.

After editing the board in KiCad, click **Refresh** in the viewer. The [user guide](docs/USER_GUIDE.md) covers stiffeners, settings and export.

## Limitations

- Components keep their shape and do not bend with the board.
- Copper, pads and components are not part of the STEP board body. Component models can be included in the export.
- Folded sections are not checked for collisions.
- Copper zones and silkscreen are not shown.

## Develop

```bash
git clone https://github.com/Aightech/flexviz.git
cd flexviz
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
pytest tests
./install.sh   # links the plugin into KiCad (Linux)
```

[CONTRIBUTING.md](CONTRIBUTING.md) explains the tests and how releases are built, [CLAUDE.md](CLAUDE.md) describes the code structure, and [docs/math](docs/math/README.md) explains the geometry.

## License

[MIT](LICENSE)
