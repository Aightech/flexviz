"""
The OpenCASCADE names used here, under one spelling for every build123d.

Which Python package holds OpenCASCADE depends on the build123d version:

- up to 0.12: ``OCP`` 7.x, where ``TopoDS`` is a class with ``Wire_s``
- 0.13 and 0.14: ``OCP`` 8, where ``TopoDS`` is a module with ``Wire``
- from 0.15: ``nanocct``, with the same names as OCP 8

Importing this module raises ImportError when none of them can be used.
"""

from importlib import import_module

from build123d import Vector

# Ask build123d, as both packages can be installed at the same time
KERNEL = type(Vector(0, 0, 0).wrapped).__module__.split(".")[0]


def kernel_module(name):
    """Import one OpenCASCADE module, e.g. ``kernel_module("BRepCheck")``."""
    return import_module(f"{KERNEL}.{name}")


def _point_array(dimensions):
    """The array class that OpenCASCADE takes for a list or a grid of points."""
    for module, name in (
        ("TColgp", f"TColgp_Array{dimensions}OfPnt"),                # OCP 7
        ("collections", f"Array{dimensions}_gp_Pnt"),                # OCP 8
        ("NCollection", f"NCollection_Array{dimensions}__gp_Pnt"),   # nanocct
    ):
        try:
            return getattr(kernel_module(module), name)
        except (ImportError, AttributeError):
            continue
    raise ImportError(f"no array of points in {KERNEL}")


def _downcast(kind):
    """The function that turns a general shape into a wire, a shell, ..."""
    topods = kernel_module("TopoDS")
    topods = getattr(topods, "TopoDS", topods)
    return getattr(topods, f"{kind}_s", None) or getattr(topods, kind)


try:
    Bnd_Box = kernel_module("Bnd").Bnd_Box
    BRep_Builder = kernel_module("BRep").BRep_Builder
    BRep_Tool = kernel_module("BRep").BRep_Tool
    BRepBndLib = kernel_module("BRepBndLib").BRepBndLib
    BRepBuilderAPI_MakeEdge = kernel_module("BRepBuilderAPI").BRepBuilderAPI_MakeEdge
    BRepBuilderAPI_MakeFace = kernel_module("BRepBuilderAPI").BRepBuilderAPI_MakeFace
    BRepBuilderAPI_MakeSolid = kernel_module("BRepBuilderAPI").BRepBuilderAPI_MakeSolid
    BRepBuilderAPI_MakeWire = kernel_module("BRepBuilderAPI").BRepBuilderAPI_MakeWire
    BRepBuilderAPI_Sewing = kernel_module("BRepBuilderAPI").BRepBuilderAPI_Sewing
    BRepBuilderAPI_Transform = kernel_module("BRepBuilderAPI").BRepBuilderAPI_Transform
    BRepGProp = kernel_module("BRepGProp").BRepGProp
    BRepOffsetAPI_ThruSections = kernel_module("BRepOffsetAPI").BRepOffsetAPI_ThruSections
    BRepPrimAPI_MakeBox = kernel_module("BRepPrimAPI").BRepPrimAPI_MakeBox
    BRepPrimAPI_MakePrism = kernel_module("BRepPrimAPI").BRepPrimAPI_MakePrism
    BRepPrimAPI_MakeRevol = kernel_module("BRepPrimAPI").BRepPrimAPI_MakeRevol
    GeomAbs_C2 = kernel_module("GeomAbs").GeomAbs_Shape.GeomAbs_C2
    GeomAPI_PointsToBSpline = kernel_module("GeomAPI").GeomAPI_PointsToBSpline
    GeomAPI_PointsToBSplineSurface = kernel_module("GeomAPI").GeomAPI_PointsToBSplineSurface
    gp_Ax1 = kernel_module("gp").gp_Ax1
    gp_Ax2 = kernel_module("gp").gp_Ax2
    gp_Dir = kernel_module("gp").gp_Dir
    gp_Pnt = kernel_module("gp").gp_Pnt
    gp_Trsf = kernel_module("gp").gp_Trsf
    gp_Vec = kernel_module("gp").gp_Vec
    GProp_GProps = kernel_module("GProp").GProp_GProps
    IFSelect_RetDone = kernel_module("IFSelect").IFSelect_ReturnStatus.IFSelect_RetDone
    Interface_Static = kernel_module("Interface").Interface_Static
    ShapeFix_Solid = kernel_module("ShapeFix").ShapeFix_Solid
    STEPCAFControl_Writer = kernel_module("STEPCAFControl").STEPCAFControl_Writer
    STEPControl_StepModelType = kernel_module("STEPControl").STEPControl_StepModelType
    TCollection_ExtendedString = kernel_module("TCollection").TCollection_ExtendedString
    TDataStd_Name = kernel_module("TDataStd").TDataStd_Name
    TDocStd_Document = kernel_module("TDocStd").TDocStd_Document
    TopAbs_FACE = kernel_module("TopAbs").TopAbs_ShapeEnum.TopAbs_FACE
    TopAbs_SHELL = kernel_module("TopAbs").TopAbs_ShapeEnum.TopAbs_SHELL
    TopAbs_SOLID = kernel_module("TopAbs").TopAbs_ShapeEnum.TopAbs_SOLID
    TopExp_Explorer = kernel_module("TopExp").TopExp_Explorer
    TopLoc_Location = kernel_module("TopLoc").TopLoc_Location
    TopoDS_Compound = kernel_module("TopoDS").TopoDS_Compound
    XCAFApp_Application = kernel_module("XCAFApp").XCAFApp_Application
    XCAFDoc_DocumentTool = kernel_module("XCAFDoc").XCAFDoc_DocumentTool

    PointArray1 = _point_array(1)
    PointArray2 = _point_array(2)
    as_shell = _downcast("Shell")
    as_wire = _downcast("Wire")
except AttributeError as error:
    # A newer kernel renamed something: the built-in exporter takes over
    raise ImportError(f"unsupported OpenCASCADE version: {error}") from error
