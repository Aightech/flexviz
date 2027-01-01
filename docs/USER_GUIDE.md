# User guide

See the [installation guide](INSTALLATION.md) first if the two toolbar buttons are not there yet.

## Mark a fold

1. Draw a graphic line on `User.1` where the board should fold. It should cross the whole board.
2. Select the line and click **Create Fold**. You can also select two pads or vias instead of a line.
3. Enter the angle and the bend radius. A positive angle folds toward you, a negative one away from you.

This adds two dotted lines and an arrow labelled with the angle:

```
      :       :
 =====:=======:=====   board edge
      :       :
      :  90°  :        angle
      :       :
 =====:=======:=====
      :       :
```

The board bends between the two dotted lines. Their distance sets the bend radius: `radius = distance / angle in radians`. For 90° and 5 mm that is 3.18 mm.

To change a fold, edit the label or move the lines in KiCad, then click **Refresh** in the viewer. To remove it, delete all three items.

The marker layer must be enabled in the board, under **File > Board Setup > Board Editor Layers**.

## View it

Click **Open Fold Viewer**. Unsaved changes in KiCad are included, and your board file is not modified.

| Action | Mouse |
|---|---|
| Rotate | Left drag |
| Move | Middle drag |
| Zoom | Scroll wheel |

**Fold Angles** lets you try other angles from -360° to 360°. The view follows while you turn the control. This does not change the board. **Refresh** keeps the angles you are trying out, except for folds whose angle you changed in KiCad. The dot beside each fold is green when it is fine, yellow for a warning and red for an error. Point at it to see why.

**Display Options** turns traces, pads, component boxes, stiffeners and 3D models on and off. 3D models load the first time you show them, and much faster the next time. Models that KiCad has never shown are converted with KiCad itself. Parts that sit on a bend are drawn rigid.

**Bend quality** is the number of flat strips used to draw each bend.

**Marker layer** selects where folds are read from, and where **Create Fold** draws them.

### 3D models that are not found

Models are looked up in KiCad's own library, in the project folder, and next to the board. If your library is somewhere else, list its folders in the environment variable `FLEXVIZ_3DMODEL_DIRS`, separated by `:` (`;` on Windows), and restart KiCad.

## Stiffeners

1. Draw closed shapes on a free layer, for example `User.2`.
2. In the viewer, set the **Thickness**, and choose that layer as **Top layer** or **Bottom layer**.

The viewer reports an error when a fold crosses a stiffener.

## Design checks

The **Validation** panel lists bends tighter than 6 times the board thickness, folds that cross a stiffener, and components inside a bend. Your manufacturer's limits take priority. To use another factor, save the settings and edit `min_bend_radius_factor` in the settings file.

## Export

| Button | For |
|---|---|
| **Export STEP** | CAD tools such as FreeCAD, Fusion and SolidWorks. See the [STEP guide](STEP_EXPORT.md) |
| **Export OBJ** | Blender and other 3D software |
| **Export STL** | 3D printing |

## Settings

**Save Settings** writes your choices to `<board name>.flex_config.json` next to the board. Changes to the PCB and stiffener settings are also saved right away. They are loaded the next time you open the viewer for that board.

## Problems

**"No fold markers found"**: check that **Marker layer** is the layer you drew on, and that each fold still has both dotted lines and its angle label.

**The viewer is slow**: turn off 3D models, or lower the bend quality. If it is still slow, [open an issue](https://github.com/Aightech/flexviz/issues) with the output of `python3 scripts/profile_viewer_load.py <your board>`.

**Something else**: [open an issue](https://github.com/Aightech/flexviz/issues), if possible with a small board that shows the problem.
