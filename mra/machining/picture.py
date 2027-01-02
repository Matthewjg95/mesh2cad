"""Draw the part from two sides with the findings in colour and numbered."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mra.machining.review import CANNOT, MachiningReview
from mra.machining.shape import Part

_GREY, _RED, _ORANGE = (200, 204, 208), (214, 48, 49), (240, 150, 40)


def draw(part: Part, review: MachiningReview, path: str | Path) -> None:
    """Write a PNG. Red cannot be made, orange costs extra."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    colour = np.tile(np.uint8(_GREY), (len(part.triangles), 1))
    for f in reversed(review.findings):
        colour[np.isin(part.face_of, f.faces)] = \
            _RED if f.level == CANNOT else _ORANGE
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(part.triangles.reshape(-1, 3), deep=True))
    n = len(part.triangles)
    cells = np.column_stack([np.full(n, 3), np.arange(3 * n).reshape(n, 3)])
    polys = vtk.vtkCellArray()
    polys.ImportLegacyFormat(numpy_to_vtkIdTypeArray(
        cells.ravel().astype(np.int64), deep=True))
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    data.SetPolys(polys)
    data.GetCellData().SetScalars(numpy_to_vtk(colour, deep=True))

    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(data)
    lines = vtk.vtkFeatureEdges()
    lines.SetInputConnection(clean.GetOutputPort())
    lines.SetFeatureAngle(20)
    lines.ColoringOff()

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(8)
    window.SetSize(1600, 800)
    middle = part.triangles.reshape(-1, 3).mean(axis=0)
    for side, eye in enumerate(((1, -1.3, 0.9), (-1, 1.3, -0.9))):
        scene = vtk.vtkRenderer()
        scene.SetViewport(side / 2, 0, (side + 1) / 2, 1)
        scene.SetBackground(1, 1, 1)
        for source, flat in ((data, False), (lines, True)):
            mapper = vtk.vtkPolyDataMapper()
            if flat:
                mapper.SetInputConnection(source.GetOutputPort())
                mapper.ScalarVisibilityOff()
            else:
                mapper.SetInputData(source)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            if flat:
                actor.GetProperty().SetColor(0.1, 0.1, 0.1)
                actor.GetProperty().SetLineWidth(1.6)
            else:
                actor.GetProperty().SetInterpolationToFlat()
                actor.GetProperty().SetAmbient(0.35)
            scene.AddActor(actor)
        for number, f in enumerate(review.findings, 1):
            if not f.faces:
                continue
            label = vtk.vtkBillboardTextActor3D()
            label.SetInput(str(number))
            label.SetPosition(*f.place)
            style = label.GetTextProperty()
            style.SetFontSize(26)
            style.BoldOn()
            style.SetColor(1, 1, 1)
            style.SetBackgroundColor(0.1, 0.1, 0.1)
            style.SetBackgroundOpacity(0.8)
            label.ForceOpaqueOn()
            label.SetDisplayOffset(0, 0)
            scene.AddActor(label)
        camera = scene.GetActiveCamera()
        camera.SetFocalPoint(*middle)
        camera.SetPosition(*(middle + np.array(eye)))
        camera.SetViewUp(0, 0, 1)
        scene.ResetCamera()
        camera.Zoom(1.05)
        window.AddRenderer(scene)
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
