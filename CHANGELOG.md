# Changelog

All notable changes to KiCad Flex Viewer will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Named angles: change all folds that share a name, such as `ang1`, with one control. Formulas such as `2*ang1` follow too
- A slider for each fold
- **Save angles to board** writes the angles of the viewer to the fold markers in KiCad
- Settings for the design checks: the minimum bend radius, and whether components in a bend are reported
- The STEP export shows how much each 3D model adds to the file, so that you can find the heavy ones

### Changed
- New look for the viewer: show and hide from the top bar, folds and settings in tabs, all design problems listed, smoother edges, and the axes in the corner
- The view follows the angle control at once, also on large boards with 3D models. A board with 38 folds took 11 seconds for each change
- Boards open faster, and 3D models load in about a second instead of 15
- 3D models come from KiCad's own cache, in KiCad's colours. STEP models no longer need extra packages. Models that KiCad has not converted yet are converted with `kicad-cli`
- All 3D models of a component are shown, not only the first
- Components on a bend stay rigid instead of bending with the board
- The camera stays where it is when the board is refreshed
- The viewer needs numpy next to PyOpenGL
- STEP files hold the board as one exact solid instead of one block for each region, and component models keep their colours
- STEP files with component models are about half as large, because entries that a model repeats are stored once
- STEP export includes the component models unless you untick them, and lists those that are missing
- The viewer and the command line use the built-in STEP exporter also when `build123d` is installed. Use `--backend ocp` for the other one

### Fixed
- A fold created from a line on the marker layer got half of its bend radius in the viewer, because that line was taken for an edge of the bend. Boards that already have such folds are read correctly now
- Headings in the **Folds** tab were cut after refreshing or saving angles
- The design checks ignored angles changed in the viewer
- Leaving the field of an angle with more than two decimals rounded it
- A fold whose line stopped just before the board edge had no bend, which tore the board there, in the viewer and in STEP files
- A fold at exactly 0 degrees made everything beyond it disappear, in the viewer and in STEP files
- 3D models with an offset or a rotation were drawn mirrored or in the wrong place
- Component models were missing from STEP files: only one copy of each model appeared, in the wrong place
- 3D models with a path relative to their footprint library, as made by tools such as easyeda2kicad, were not found
- Round holes, slots and stiffeners were polygons in STEP files, and holes in a bend were missing
- STEP files were a mirror image of the board
- A STEP model with another origin than the WRL model of the footprint was exported in the wrong place
- Stiffeners on the top side were inside the board in STEP files, and a stiffener around a hole could be left out
- The OCP exporter works with `build123d` 0.13 and later

## [1.3.0] - 2027-01-01

Preview for KiCad 11, which no longer loads the earlier kind of plugin. Same features as 1.2.0.

### Added
- Plugin for KiCad's IPC API, tested with KiCad 11.0.0-rc1

## [1.2.0] - 2027-01-01

For KiCad 7 to 10.

### Added
- STEP export from the viewer, without installing anything
- KiCad 10 support
- Fold angles given by a text variable or expression
- 3D models are found on macOS and through `${KIPRJMOD}`, and in folders listed in `FLEXVIZ_3DMODEL_DIRS`
- Automatic tests on Linux, Windows and macOS with KiCad 9, 10 and 11

### Fixed
- The plugin did not load on macOS, which uses Python 3.9 ([#2](https://github.com/Aightech/flexviz/issues/2), thanks to @guigur)
- Board outlines drawn as rectangles, circles, polygons or curves, or inside footprints, were ignored
- Opening or refreshing the viewer saved over the board file
- Refresh ignored fold angles edited in KiCad
- Stiffeners disappeared after being hidden
- Create Fold always used `User.1`, rounded angles to whole degrees, and did not say when the layer was disabled
- Arcs in STEP files could bend the wrong way, and the OCP exporter could write a board that was not solid
- Controls in the viewer were cut off or covered each other

### Changed
- Changing an angle is faster, because only visible layers are updated

## 1.1.0

Not published. Its changes are part of 1.2.0.

## [1.0.0] - 2026-01-23

### Added

#### Core Features
- **3D Fold Visualization**: Interactive 3D viewer for bent flex PCBs
- **Fold Marker System**: Create fold markers using selection-based placement
- **Multi-fold Support**: Handle multiple sequential folds with proper transformation chaining
- **Real-time Preview**: Adjust bend angles interactively with spin controls

#### Display Options
- Board outline, copper traces, pads, component boxes
- 3D component models from footprint definitions (WRL/STEP)
- Stiffener region visualization
- Wireframe overlay mode

#### Validation
- Bend radius warnings based on PCB thickness
- Stiffener-fold conflict detection
- Component in bend zone warnings
- Color-coded status indicators (green/yellow/red)

#### Export Formats
- OBJ (Wavefront) for general 3D software
- STL for 3D printing
- STEP for CAD tools (via command-line)

#### Configuration
- Configurable marker layer (any User layer)
- Adjustable bend quality (subdivision count)
- Stiffener thickness and layer settings
- Per-PCB settings persistence

### Technical Details

#### Geometry Processing
- Region-based triangulation preventing artifacts at fold boundaries
- Dimension-first marker detection for reliable fold identification
- Axis normalization ensuring consistent fold directions
- Back-entry handling for complex fold configurations

#### 3D Model Support
- Native WRL/VRML parser (no external dependencies)
- KiCad environment variable expansion for model paths
- Automatic WRL fallback when STEP unavailable
- Proper component positioning and rotation

#### KiCad Integration
- Works with KiCad 7.x, 8.x, and 9.x
- Toolbar buttons for Create Fold and Open Viewer
- Hot-reload support for development

---

## Version Numbering

- **Major** (X.0.0): Breaking changes, major new features
- **Minor** (0.X.0): New features, backwards compatible
- **Patch** (0.0.X): Bug fixes, minor improvements

---

[1.3.0]: https://github.com/Aightech/flexviz/releases/tag/v1.3.0
[1.2.0]: https://github.com/Aightech/flexviz/releases/tag/v1.2.0
[1.0.0]: https://github.com/Aightech/flexviz/releases/tag/v1.0.0
