"""Reading the 3D models KiCad has already converted, and placing them like KiCad does."""

import os

import numpy as np
import pytest

import kicad_models
import model_layer
from flat_mesh import merged_mesh
from folding import Folding, split_board
from geometry import BoardGeometry, BoundingBox, ComponentGeometry, Model3DGeometry, Polygon
from kicad_models import cache_name, murmur3_128, read_3dc
from model_layer import ModelShapes, build_models_layer, model_matrix
from model_files import HEADER, add_model, appearance, shape, transform
from model_loader import expand_kicad_vars


def test_reads_shapes_colours_and_nested_transforms(tmp_path):
    inner = transform(2, move=(10, 0, 0), axis=(0, 0, 1), turn=np.pi / 2, scale=(2, 2, 2), shapes=[
        shape(1, appearance(1, (1, 0, 0))), shape(2, b"[APP_1]", own_look=False)])
    path = tmp_path / "a.3dc"
    path.write_bytes(HEADER + transform(1, move=(0, 0, 5), children=[inner]))
    points, normals, colors = read_3dc(str(path))
    assert points[:3] == pytest.approx(np.array([(10, 0, 5), (10, 2, 5), (8, 0, 5)]), abs=1e-6)
    assert normals == pytest.approx(np.tile([0, 0, 1], (6, 1)), abs=1e-6)
    assert colors.tolist() == [[255, 0, 0]] * 6


def test_shape_without_normals_gets_flat_ones(tmp_path):
    path = tmp_path / "a.3dc"
    path.write_bytes(HEADER + transform(1, shapes=[shape(1, appearance(1, (0, 1, 0)), normals=False)]))
    assert read_3dc(str(path))[1] == pytest.approx(np.tile([0, 0, 1], (3, 1)))


@pytest.mark.parametrize("data", [b"", b"nonsense", HEADER, HEADER + transform(1, shapes=[shape(1, b"[APP_9]", False)]),
                                  (HEADER + transform(1, shapes=[shape(1, appearance(1, (1, 1, 1)))]))[:-30]])
def test_damaged_file_is_ignored(tmp_path, data):
    path = tmp_path / "bad.3dc"
    path.write_bytes(data)
    assert read_3dc(str(path)) is None


def test_hash_matches_the_published_one():
    assert "%016x%016x" % murmur3_128(b"hello", 0) == "cbd8a7b341bd9b025b1e906a48ae1d19"


def test_cache_name_follows_kicads_block_reading():
    """KiCad hashes whole 4096-byte blocks: the end of the last one is left from the block before."""
    data = bytes(range(256)) * 16 + b"tail"
    padded = data + data[4:4096]
    assert cache_name(data) == "%016X%016X" % murmur3_128(padded, 0xA1B2C3D4)
    assert cache_name(b"abc") == "%016X%016X" % murmur3_128(b"abc" + bytes(4093), 0xA1B2C3D4)


@pytest.fixture
def kicad_cache(tmp_path, monkeypatch):
    """An empty KiCad cache and an empty FlexViz cache."""
    monkeypatch.setenv("KICAD_CACHE_HOME", str(tmp_path / "kicad"))
    monkeypatch.setenv("FLEXVIZ_CACHE_DIR", str(tmp_path / "flexviz"))
    folder = tmp_path / "kicad" / "kicad" / "10.0"
    (folder / "3d").mkdir(parents=True)
    (folder / "embed").mkdir()
    return folder


def test_step_model_is_found_in_kicads_cache(tmp_path, kicad_cache):
    path = add_model(tmp_path, kicad_cache)
    assert len(ModelShapes().get(path).points) == 3


def test_second_session_does_not_need_kicads_cache(tmp_path, kicad_cache, monkeypatch):
    path = add_model(tmp_path, kicad_cache)
    first = ModelShapes().get(path)
    monkeypatch.setattr(kicad_models, "murmur3_128", None)
    second = ModelShapes().get(path)
    assert (second.points == first.points).all() and (second.colors == first.colors).all()


def test_changed_model_is_read_again(tmp_path, kicad_cache):
    path = add_model(tmp_path, kicad_cache)
    assert ModelShapes().get(path).colors[0].tolist() == [255, 0, 0]
    with open(path, "ab") as f:
        f.write(b" v2")
    converted = HEADER + transform(1, shapes=[shape(1, appearance(1, (0, 0, 1)))])
    with open(path, "rb") as f:
        (kicad_cache / "3d" / (cache_name(f.read()) + ".3dc")).write_bytes(converted)
    assert ModelShapes().get(path).colors[0].tolist() == [0, 0, 255]


def test_damaged_own_cache_is_rebuilt(tmp_path, kicad_cache):
    path = add_model(tmp_path, kicad_cache)
    ModelShapes().get(path)
    for entry in (tmp_path / "flexviz").rglob("*.npz"):
        entry.write_bytes(b"broken")
    assert len(ModelShapes().get(path).points) == 3


def test_embedded_model_comes_from_kicads_cache(kicad_cache, monkeypatch):
    from kicad_parser import KiCadPCB
    import model_loader
    monkeypatch.setattr(model_loader, "_zstd_available", False)
    pcb = KiCadPCB.parse('(kicad_pcb (embedded_files (file (name "x.step") (type model) (data |AAAA|) (checksum "AB12"))))')
    unpacked = kicad_cache / "embed" / "kicad_embedded_AB12.step"
    unpacked.write_text("ISO")
    assert expand_kicad_vars("kicad-embed://x.step", None, pcb) == str(unpacked)


# -- placing ----------------------------------------------------------------------------

def part(path="", center=(20, 30), angle=0, layer="F.Cu", **model):
    return ComponentGeometry("U1", "", center, angle, BoundingBox(18, 28, 22, 32), [], layer,
                             models=[Model3DGeometry(path, **model)])


def placed(component, xyz):
    return (model_matrix(component, component.models[0], 1.6) @ [*xyz, 1])[:3]


@pytest.mark.parametrize("options,xyz,expected", [
    (dict(), (1, 2, 3), (21, 28, 3)),                                     # the model's Y points up the page
    (dict(offset=(1, 2, 3)), (0, 0, 0), (21, 28, 3)),
    (dict(angle=90), (1, 0, 0), (20, 29, 0)),                             # counter-clockwise on screen
    (dict(scale=(2, 3, 4)), (1, 1, 1), (22, 27, 4)),
    (dict(rotate=(90, 0, 0)), (0, 0, 1), (20, 29, 0)),
    (dict(layer="B.Cu"), (1, 2, 3), (21, 32, -4.6)),
])
def test_placement(options, xyz, expected):
    assert placed(part(**options), xyz) == pytest.approx(expected, abs=1e-9)


HEADER_MODEL = ("/usr/share/kicad/3dmodels/Connector_JST.3dshapes/"
                "JST_PH_S2B-PH-K_1x02_P2.00mm_Horizontal.step")
# Corners of this part in `kicad-cli pcb export stl`. Y is up, and the height includes copper and solder mask.
KICAD_POSITIONS = [
    ("F.Cu", 0, (0, 0, 0), (0, 0, 0), (18.05, -26.25, -1.785), (23.95, -18.65, 6.465)),
    ("F.Cu", 30, (3, 5, 1), (0, 0, 0), (67.734 - 50, -20.558, -0.785), (76.644 - 50, -11.026, 7.465)),
    ("F.Cu", 0, (0, 0, 0), (90, 0, 0), (93.05 - 75, -23.4, 0.265), (98.95 - 75, -15.15, 7.865)),
    ("F.Cu", 30, (2, 4, 1), (-90, 30, 60), (165.978 - 150, -22.966, -3.773), (175.401 - 150, -12.557, 5.759)),
    ("F.Cu", 0, (2, 4, 1), (20, 40, 70), (190.5 - 175, -19.843, 0.093), (199.696 - 175, -11.339, 10.247)),
    ("B.Cu", 30, (2, 4, 1), (-90, 30, 60), (168.882 - 150, -54.828 + 30, -4.229), (177.132 - 150, -45.918 + 30, 5.303)),
    ("B.Cu", 0, (2, 4, 1), (20, 40, 70), (190.5 - 175, -58.661 + 30, -8.717), (199.696 - 175, -50.157 + 30, 1.437)),
]


@pytest.mark.parametrize("layer,angle,offset,rotate,low,high", KICAD_POSITIONS)
def test_same_position_as_in_kicad(layer, angle, offset, rotate, low, high, kicad_cache):
    if not os.path.exists(HEADER_MODEL):
        pytest.skip("needs KiCad's 3D library")
    kicad_models.convert_with_kicad([HEADER_MODEL])
    shape = ModelShapes().get(HEADER_MODEL)
    if shape is None:
        pytest.skip("this KiCad cannot render boards")
    component = part(center=(20, 20), angle=angle, layer=layer, offset=offset, rotate=rotate)
    matrix = model_matrix(component, component.models[0], 1.6)
    points = shape.points @ matrix[:3, :3].T + matrix[:3, 3]
    points = points * [1, -1, 1] + [0, 0, 1.635 if layer == "F.Cu" else 1.515]
    assert points.min(axis=0) == pytest.approx(low, abs=0.06)
    assert points.max(axis=0) == pytest.approx(high, abs=0.06)


# -- the layer ------------------------------------------------------------------------------

@pytest.fixture
def board():
    return BoardGeometry(outline=Polygon([(0, 0), (60, 0), (60, 40), (0, 40)]), thickness=1.6)


def build(board, **kwargs):
    folding = Folding(split_board(board, []))
    layer = build_models_layer(board, folding, str(kwargs.pop("pcb_dir", ".")), **kwargs)
    folding.update()
    return layer, folding


def test_same_model_is_stored_once(tmp_path, kicad_cache, board):
    path = add_model(tmp_path, kicad_cache)
    board.components = [part(path, (10, 10)), part(path, (30, 10)), part(path, (30, 30), layer="B.Cu")]
    layer, folding = build(board)
    assert len(layer.shapes) == 1 and len(layer.placements) == 3
    assert layer.triangle_count == 3
    points, normals = layer.world(folding)
    assert np.array(sorted(map(tuple, points[:3]))) == pytest.approx(np.array([(10, 9, 0), (10, 10, 0), (11, 10, 0)]), abs=1e-5)
    assert normals[0] == pytest.approx((0, 0, 1)) and normals[-1] == pytest.approx((0, 0, -1))
    assert len(merged_mesh([(layer, folding)]).faces) == 3


def test_every_visible_model_of_a_part_is_drawn(tmp_path, kicad_cache, board):
    component = part(add_model(tmp_path, kicad_cache, "a.step"))
    component.models += [Model3DGeometry(add_model(tmp_path, kicad_cache, "b.step")),
                         Model3DGeometry(add_model(tmp_path, kicad_cache, "c.step"), hide=True)]
    board.components = [component]
    assert len(build(board)[0].placements) == 2


def test_progress_reports_missing_models(tmp_path, kicad_cache, board):
    board.components = [part(add_model(tmp_path, kicad_cache)), part(str(tmp_path / "gone.step"))]
    messages = []
    build(board, on_progress=messages.append)
    assert "1 of 2" in messages[-1]


def test_kicad_is_asked_to_convert_models_it_has_not_seen(tmp_path, kicad_cache, board, monkeypatch):
    path = add_model(tmp_path, kicad_cache)
    converted = next((kicad_cache / "3d").iterdir())
    data = converted.read_bytes()
    converted.unlink()
    asked = []

    def fake_kicad(model_files):
        asked.append(model_files)
        converted.write_bytes(data)
        return True
    monkeypatch.setattr(model_layer, "convert_with_kicad", fake_kicad)
    board.components = [part(path), part(path, (30, 10))]
    layer, _ = build(board)
    assert asked == [[path]]
    assert len(layer.placements) == 2


def test_no_waiting_for_kicad_when_all_models_are_known(tmp_path, kicad_cache, board, monkeypatch):
    monkeypatch.setattr(model_layer, "convert_with_kicad", lambda files: pytest.fail("not needed"))
    board.components = [part(add_model(tmp_path, kicad_cache)), part(str(tmp_path / "gone.step"))]
    assert len(build(board)[0].placements) == 1


@pytest.mark.skipif(not kicad_models.find_kicad_cli() or not os.path.exists(HEADER_MODEL),
                    reason="needs KiCad with its 3D library")
def test_real_kicad_converts_a_model(tmp_path, kicad_cache):
    """The whole chain, with an empty cache and a path that needs quoting."""
    path = tmp_path / 'a "b".step'
    path.write_bytes(open(HEADER_MODEL, "rb").read())
    if not kicad_models.convert_with_kicad([str(path)]):
        pytest.skip("this KiCad cannot render boards")
    assert ModelShapes().get(str(path)).triangle_count > 100
