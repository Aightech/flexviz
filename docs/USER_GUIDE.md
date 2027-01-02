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

### Folds that share an angle

Instead of a number, a fold's label can be a name or a formula:

1. Change the label of each fold to a name, for example `ang1`, or to a formula such as `-ang1`, `2*ang1` or `ang1 + 10`.
2. Write the value as a separate text on the marker layer: `ang1=90`.

The viewer then shows one control for `ang1` that changes all these folds together. You can still change one fold on its own. It is marked with ≠ and follows its name again the next time you change that.

## View it

Click **Open Fold Viewer**. Unsaved changes in KiCad are included, and your board file is not modified.

| Action | Mouse |
|---|---|
| Rotate | Left drag |
| Move | Middle drag |
| Zoom | Scroll wheel |

The **Folds** tab lets you try other angles from -360° to 360°. Drag a slider, or type a number and press Enter. The up and down keys change it by 1°, or by 10° with Shift. The view follows at once. The board only changes when you click **Save angles to board**.

**Save angles to board** writes the changed angles to the fold markers of the board that is open in KiCad. It first shows what will change. Save the board in KiCad afterwards to keep the angles in its file, or undo the change there.

- A named angle is changed in its `ang1 = 90` text, so the folds keep following it. A name without such a text gets one.
- A fold that you changed on its own gets a number, and then no longer follows its name.
- The dotted lines stay where they are, so a larger angle gives a smaller bend radius.

**Named angles** changes several folds together. See [Folds that share an angle](#folds-that-share-an-angle).

**Refresh** keeps the angles you are trying out, except for folds whose angle you changed in KiCad. The dot beside each fold is green when it is fine, yellow for a warning and red for an error. Point at it to see why.

The checkboxes at the top show and hide traces, pads, component boxes, 3D models and stiffeners. 3D models load the first time you show them, and much faster the next time. Models that KiCad has never shown are converted with KiCad itself. Parts that sit on a bend are drawn rigid.

**Strips per bend**, in the **Settings** tab, is the number of flat strips used to draw each bend.

**Marker layer**, in the same tab, selects where folds are read from, and where **Create Fold** draws them.

### 3D models that are not found

Models are looked up in KiCad's own library, in the project folder, and next to the board. If your library is somewhere else, list its folders in the environment variable `FLEXVIZ_3DMODEL_DIRS`, separated by `:` (`;` on Windows), and restart KiCad.

## Stiffeners

1. Draw closed shapes on a free layer, for example `User.2`.
2. In the viewer's **Settings** tab, set the **Thickness**, and choose that layer as **Top layer** or **Bottom layer**.

The viewer reports an error when a fold crosses a stiffener.

## Design checks

**Design checks** lists bends tighter than 6 times the board thickness, folds that cross a stiffener, and components inside a bend. A bend tighter than half the minimum is an error, and otherwise a warning.

Set your manufacturer's limit in the **Settings** tab, under **Design checks**:

- **Minimum radius (× thickness)** is the tightest bend allowed, as a multiple of the board thickness. The same limit in mm is shown below it. 0 turns this check off.
- **Report components in bends** can be unticked when the parts in your bends are there on purpose.

## Export

Click **Export** and choose a format.

| Format | For |
|---|---|
| **STEP** | CAD tools such as FreeCAD, Fusion and SolidWorks. See the [STEP guide](STEP_EXPORT.md) |
| **OBJ** | Blender and other 3D software |
| **STL** | 3D printing |

## Settings

**Save settings** writes your choices to `<board name>.flex_config.json` next to the board. Changes to the board, stiffener and design check settings are also saved right away. They are loaded the next time you open the viewer for that board.

## Problems

**"No folds found"**: check that **Marker layer** is the layer you drew on, and that each fold still has both dotted lines and its angle label.

**The viewer is slow**: turn off 3D models, or lower the number of strips per bend. If it is still slow, [open an issue](https://github.com/Aightech/flexviz/issues) with the output of `python3 scripts/profile_viewer_load.py <your board>`.

**Something else**: [open an issue](https://github.com/Aightech/flexviz/issues), if possible with a small board that shows the problem.
