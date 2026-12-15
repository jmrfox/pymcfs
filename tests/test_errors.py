"""Clear errors when the optional plotting libraries are missing."""
import sys
import warnings

import pytest
import trimesh as tm

from pymcfs.mesh import MeshManager
from pymcfs.skeleton import skeletonize


@pytest.fixture
def no_plotting(monkeypatch):
    """Make plotly and matplotlib look uninstalled."""
    for name in list(sys.modules):
        if name.split(".")[0] in ("plotly", "matplotlib", "mpl_toolkits"):
            monkeypatch.delitem(sys.modules, name)
    for name in (
        "plotly",
        "plotly.graph_objects",
        "plotly.subplots",
        "matplotlib",
        "matplotlib.pyplot",
        "mpl_toolkits",
        "mpl_toolkits.mplot3d.art3d",
    ):
        monkeypatch.setitem(sys.modules, name, None)


def _tiny_skeleton():
    return skeletonize(tm.creation.icosphere(subdivisions=1), max_iterations=3, medial_weight=0.0)


def test_plot_3d_without_plotly_says_how_to_install(no_plotting):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # stops early on purpose
        skel = _tiny_skeleton()
    with pytest.raises(ImportError, match=r"pymcfs\[viz\]"):
        skel.plot_3d(autoshow=False)


@pytest.mark.parametrize("backend", ["auto", "plotly", "matplotlib"])
def test_mesh_plots_without_libraries_raise(no_plotting, backend):
    mm = MeshManager(tm.creation.icosphere(subdivisions=1))
    with pytest.raises(ImportError, match=r"pymcfs\[viz\]"):
        mm.visualize_mesh_3d(backend=backend)


@pytest.mark.parametrize(
    "method", ["visualize_mesh_slice_interactive", "visualize_mesh_slice_grid"]
)
def test_mesh_slice_plots_without_plotly_raise(no_plotting, method):
    mm = MeshManager(tm.creation.icosphere(subdivisions=1))
    with pytest.raises(ImportError, match=r"pymcfs\[viz\]"):
        getattr(mm, method)()
