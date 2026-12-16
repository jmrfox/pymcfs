"""The ``pymcfs`` command-line interface."""
import pytest
import trimesh as tm

from pymcfs import __version__
from pymcfs.cg_io import read_cg
from pymcfs.cli import main
from pymcfs.mesh import example_mesh


@pytest.fixture
def mesh_files(tmp_path):
    good = tmp_path / "cyl.obj"
    example_mesh("cylinder", sections=16).export(good)
    coarse = tmp_path / "box.obj"
    tm.creation.box().export(coarse)
    open_mesh = tmp_path / "open.obj"
    tm.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]]).export(open_mesh)
    return good, coarse, open_mesh


def test_version(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_skeletonize_writes_cg_next_to_input(mesh_files, capsys):
    good, _, _ = mesh_files
    assert main(["skeletonize", str(good)]) == 0
    out = good.with_name("cyl_skeleton.cg")
    nodes, edges = read_cg(out)
    assert len(nodes) >= 2 and len(edges) >= 1
    assert "converged" in capsys.readouterr().out


def test_skeletonize_output_file_and_format(mesh_files, tmp_path):
    good, _, _ = mesh_files
    out = tmp_path / "result.txt"
    assert main(["skeletonize", str(good), "-o", str(out), "-q", "--resample", "compress"]) == 0
    lines = out.read_text().splitlines()
    assert lines and all(int(line.split()[0]) >= 2 for line in lines)


def test_skeletonize_several_inputs_to_dir(mesh_files, tmp_path):
    good, coarse, _ = mesh_files
    out_dir = tmp_path / "out"
    assert main(["skeletonize", str(good), str(coarse), "--output-dir", str(out_dir), "-q"]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["box_skeleton.cg", "cyl_skeleton.cg"]


def test_skeletonize_reports_failures_and_keeps_going(mesh_files, tmp_path, capsys):
    good, _, open_mesh = mesh_files
    code = main(["skeletonize", str(open_mesh), str(good), "--output-dir", str(tmp_path / "o")])
    assert code == 1
    err = capsys.readouterr().err
    assert "open.obj: failed" in err and "not closed" in err
    assert (tmp_path / "o" / "cyl_skeleton.cg").exists()


def test_skeletonize_rejects_output_with_several_inputs(mesh_files):
    good, coarse, _ = mesh_files
    with pytest.raises(SystemExit):
        main(["skeletonize", str(good), str(coarse), "-o", "x.cg"])


def test_skeletonize_rejects_unknown_extension(mesh_files):
    good, _, _ = mesh_files
    with pytest.raises(SystemExit, match="output format"):
        main(["skeletonize", str(good), "-o", "x.swc"])


def test_check_reports_each_mesh(mesh_files, capsys):
    good, coarse, open_mesh = mesh_files
    assert main(["check", str(good), str(coarse)]) == 0
    captured = capsys.readouterr()
    assert "cyl.obj: OK" in captured.out
    assert "box.obj: usable with warnings" in captured.out
    # Problems go to the error stream, as in ``skeletonize``.
    assert "box.obj: warning:" in captured.err and "coarsely sampled" in captured.err

    assert main(["check", str(open_mesh)]) == 1
    captured = capsys.readouterr()
    assert "open.obj: not usable" in captured.err and "not closed" in captured.err
    assert "--repair" in captured.err


def test_check_reports_an_inside_out_mesh(tmp_path, capsys):
    cyl = example_mesh("cylinder", sections=16)
    inside_out = tmp_path / "inv.obj"
    tm.Trimesh(cyl.vertices, cyl.faces[:, ::-1], process=False).export(inside_out)
    assert main(["check", str(inside_out)]) == 0
    captured = capsys.readouterr()
    assert "inv.obj: usable with warnings" in captured.out and "inward" in captured.err


@pytest.mark.parametrize("command", ["check", "skeletonize"])
def test_unreadable_files_get_plain_messages(tmp_path, capsys, command):
    empty = tmp_path / "empty.obj"
    empty.write_text("")
    garbage = tmp_path / "garbage.obj"
    garbage.write_text("this is not a mesh\n")
    missing = tmp_path / "missing.obj"

    assert main([command, str(missing), str(empty), str(garbage)]) == 1
    err = capsys.readouterr().err
    assert "missing.obj: cannot read: file not found" in err
    assert "empty.obj: cannot read: no triangles found" in err
    assert "garbage.obj: cannot read: no triangles found" in err
    # The shape advice is irrelevant when the file could not be read at all.
    assert "watertight" not in err and "--repair" not in err
    assert "zero-size array" not in err


def test_write_failure_is_reported_and_the_batch_continues(mesh_files, tmp_path, capsys):
    good, coarse, _ = mesh_files
    out_dir = tmp_path / "out"
    (out_dir / "cyl_skeleton.cg").mkdir(parents=True)  # a folder where the file should go
    code = main(["skeletonize", str(good), str(coarse), "--output-dir", str(out_dir), "-q"])
    assert code == 1
    assert "cyl.obj: failed: cannot write" in capsys.readouterr().err
    assert (out_dir / "box_skeleton.cg").is_file()


def test_unexpected_error_is_reported_and_the_batch_continues(
    mesh_files, tmp_path, capsys, monkeypatch
):
    import pymcfs.skeleton

    real = pymcfs.skeleton.skeletonize
    calls = []

    def flaky(mesh, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("solver blew up")
        return real(mesh, **kw)

    monkeypatch.setattr(pymcfs.skeleton, "skeletonize", flaky)
    good, coarse, _ = mesh_files
    out_dir = tmp_path / "out"
    code = main(["skeletonize", str(good), str(coarse), "--output-dir", str(out_dir), "-q"])
    assert code == 1
    assert "cyl.obj: failed: RuntimeError: solver blew up" in capsys.readouterr().err
    assert (out_dir / "box_skeleton.cg").is_file()


@pytest.mark.parametrize("value", ["0", "-5"])
def test_rejects_non_positive_max_iterations(mesh_files, capsys, value):
    good, _, _ = mesh_files
    with pytest.raises(SystemExit) as info:
        main(["skeletonize", str(good), "--max-iterations", value])
    assert info.value.code == 2
    assert "--max-iterations" in capsys.readouterr().err
    assert not good.with_name("cyl_skeleton.cg").exists()


def test_status_line_says_when_a_fallback_was_used(mesh_files, capsys, monkeypatch):
    import pymcfs.mcfs as mcfs

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(mcfs, "compute_voronoi_poles", boom)
    good, _, _ = mesh_files
    assert main(["skeletonize", str(good)]) == 0
    assert "converged with a fallback" in capsys.readouterr().out
