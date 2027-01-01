# How the viewer stays fast

Measured on a flex with 38 folds, 666 traces and 72 3D models, on a desktop with a fast graphics card. `python3 scripts/profile_viewer_load.py <board>` prints most of these numbers for your board.

| | Before | Now |
|---|---|---|
| Change an angle | 11 s | 5 ms |
| Board visible | 2 s | 0.35 s |
| Board, traces, pads and components visible | 14.5 s | 0.7 s |
| 3D models, first time | 15 s | 1.1 s |
| 3D models, next time | 14.5 s | 0.05 s |

Without a graphics card (Mesa's software renderer, 4 threads), an angle change takes 48 ms with everything shown.

## Ideas behind it

**A flat piece of the board moves as one.** Folding does not change its shape, so one 4x4 matrix describes where it is. Pieces moved by the same folds share a matrix: the example board has 342 pieces but 76 matrices. Corners are stored once, unfolded, and the graphics card applies the matrix.

**A bend is a flat strip that is curled.** In its own coordinates, the shape of a strip depends only on its curvature. Changing one angle therefore curls one strip again. All others keep their shape and only get a new matrix.

**KiCad has already converted the 3D models.** KiCad keeps every model it has shown as triangles in its cache (`~/.cache/kicad/<version>/3d` on Linux). Reading those takes milliseconds, where converting a STEP file takes seconds. For models that are not there, the viewer has `kicad-cli` draw a small temporary board that uses them. A model used 20 times is stored once.

**Slow work is never in the way.** Layers are built in a thread, the board first. The design checks wait until the angle control pauses.

## What was tried and not used

**Curling the strips on the graphics card**, with a shader that only receives the angles. One angle change took 3.2 ms instead of 5.0, and all 38 at once 3.2 ms instead of 8.8. Both are faster than a screen shows pictures. It would need a second way to draw for systems without shaders, so it is not worth it today. It becomes interesting for boards that are ten times larger, and the data is already in the right form.

**Copper as an image on the board**, like a texture. It could save at most 0.7 ms of a 3.5 ms picture, because the 3D models take most of that time. One side of the example board needs 155 MB at 157 pixels/mm, and the edges get blurry when zooming in. It is not useful for speed. It may still be a good way to show silkscreen and copper zones.

**Folding everything on the processor and sending it again** took 106 ms, nearly all of it for the 3D models.
