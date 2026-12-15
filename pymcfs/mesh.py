"""Mesh loading, repair, and visualization helpers (``MeshManager``)."""

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import trimesh

from .viz import require_matplotlib_pyplot, require_plotly

# Module-level logger
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())



def _merge_identical_vertices(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Join vertices whose coordinates are exactly identical, if that is safe.

    Unlike ``trimesh.Trimesh.merge_vertices``, which also joins vertices that
    are merely close, this only joins bit-for-bit identical positions. It
    reconnects triangle soups such as STL files. The merged mesh is returned
    only if no edge ends up shared by more than two triangles (which would mean
    two separate parts touching along an edge or face had been glued);
    otherwise ``mesh`` is returned unchanged.

    Parameters
    ----------
    mesh :
        Mesh to merge. Not modified.

    Returns
    -------
    trimesh.Trimesh
        A new merged mesh, or ``mesh`` itself when nothing was merged or the
        merge was unsafe.
    """
    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=np.int64)
    _, first, inverse = np.unique(V, axis=0, return_index=True, return_inverse=True)
    if first.shape[0] == V.shape[0]:
        return mesh
    # Number merged vertices in order of first appearance, keeping file order.
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.shape[0])
    unique = V[first[order]]
    F2 = rank[inverse.reshape(-1)][F]
    if np.any((F2[:, 0] == F2[:, 1]) | (F2[:, 1] == F2[:, 2]) | (F2[:, 2] == F2[:, 0])):
        return mesh
    edges = np.sort(F2[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if counts.max(initial=0) > 2:
        return mesh
    logger.info(
        "_merge_identical_vertices: joined %d -> %d vertices",
        V.shape[0],
        unique.shape[0],
    )
    return trimesh.Trimesh(vertices=unique, faces=F2, process=False)


def example_mesh(
    kind: str = "cylinder",
    *,
    # Cylinder params
    radius: float = 0.5,
    height: float = 2.0,
    sections: int | None = 32,
    height_sections: int | None = 16,
    # Torus params
    major_radius: float = 1.0,
    minor_radius: float = 0.3,
    major_sections: int | None = 64,
    minor_sections: int | None = 32,
    # Common
    transform: np.ndarray | None = None,
    **kwargs,
) -> trimesh.Trimesh:
    """Create a simple demo mesh suitable for MCFS experiments.

    The default cylinder is a closed (capped) tube with axial sampling so
    mean-curvature contraction has enough resolution along the shaft.
    ``trimesh.creation.cylinder`` alone only samples the end rings, which is
    too coarse for skeletonization.

    Parameters
    ----------
    kind : {"cylinder", "torus"}
        Type of primitive to generate. Default "cylinder".
    radius : float
        Cylinder radius (when kind="cylinder"). Default 0.5.
    height : float
        Cylinder height (when kind="cylinder"). Default 2.0.
    sections : int or None
        Cylinder radial resolution (pie wedges). Default 32.
    height_sections : int or None
        Number of rings along the cylinder axis (including ends). Default 16.
    major_radius : float
        Torus major radius (center of hole to centerline of tube). Default 1.0.
    minor_radius : float
        Torus minor radius (tube radius). Default 0.3.
    major_sections : int or None
        Torus resolution around major circle. Default 64.
    minor_sections : int or None
        Torus resolution around tube section. Default 32.
    transform : (4,4) float array, optional
        Transform applied after creation.
    **kwargs : dict
        Passed through to the Trimesh constructor (e.g., process=False).

    Returns
    -------
    trimesh.Trimesh
        Generated primitive mesh.

    Examples
    --------
    >>> m = example_mesh("cylinder", radius=0.4, height=1.5)
    >>> t = example_mesh("torus", major_radius=1.0, minor_radius=0.25)
    """
    k = (kind or "cylinder").lower()
    if k == "cylinder":
        mesh = _closed_cylinder(
            radius=float(radius),
            height=float(height),
            radial_sections=32 if sections is None else int(sections),
            height_sections=16 if height_sections is None else int(height_sections),
            **kwargs,
        )
        if transform is not None:
            mesh.apply_transform(np.asarray(transform, dtype=float))
        return mesh
    elif k == "torus":
        return trimesh.creation.torus(
            major_radius=float(major_radius),
            minor_radius=float(minor_radius),
            major_sections=None if major_sections is None else int(major_sections),
            minor_sections=None if minor_sections is None else int(minor_sections),
            transform=transform,
            **kwargs,
        )
    else:
        raise ValueError("example_mesh kind must be 'cylinder' or 'torus'")


def _closed_cylinder(
    radius: float = 0.5,
    height: float = 2.0,
    *,
    radial_sections: int = 32,
    height_sections: int = 16,
    **kwargs,
) -> trimesh.Trimesh:
    """Watertight cylinder with caps and multiple rings along the axis."""
    rs = int(radial_sections)
    hs = int(height_sections)
    if rs < 3:
        raise ValueError("radial_sections must be >= 3")
    if hs < 2:
        raise ValueError("height_sections must be >= 2")

    angles = np.linspace(0.0, 2.0 * np.pi, rs, endpoint=False)
    zs = np.linspace(-0.5 * height, 0.5 * height, hs)
    ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    verts: list[list[float]] = []
    for z in zs:
        for x, y in ring:
            verts.append([float(x), float(y), float(z)])
    top_c = len(verts)
    verts.append([0.0, 0.0, 0.5 * height])
    bot_c = len(verts)
    verts.append([0.0, 0.0, -0.5 * height])
    V = np.asarray(verts, dtype=float)

    faces: list[list[int]] = []
    for i in range(hs - 1):
        for j in range(rs):
            j2 = (j + 1) % rs
            a = i * rs + j
            b = i * rs + j2
            c = (i + 1) * rs + j2
            d = (i + 1) * rs + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    base_top = (hs - 1) * rs
    for j in range(rs):
        j2 = (j + 1) % rs
        faces.append([base_top + j, base_top + j2, top_c])
    for j in range(rs):
        j2 = (j + 1) % rs
        faces.append([j2, j, bot_c])

    process = kwargs.pop("process", True)
    mesh = trimesh.Trimesh(
        vertices=V, faces=np.asarray(faces, dtype=int), process=process, **kwargs
    )
    if not mesh.is_watertight:
        mesh.fix_normals()
    return mesh


class MeshManager:
    """Optional mesh I/O / repair / viz utilities around a ``trimesh.Trimesh``.

    Not required for :func:`pymcfs.skeletonize`; useful for loading, repair,
    transforms, and Plotly/Matplotlib previews (``pymcfs[viz]``).
    """

    @dataclass
    class Transform:
        name: str
        M: np.ndarray  # 4x4 homogeneous
        params: Optional[Dict[str, Any]]
        timestamp: datetime
        is_uniform_scale: bool = False
        uniform_scale: Optional[float] = None

    def __init__(self, mesh: Optional[trimesh.Trimesh] = None, verbose: bool = False):
        # Core mesh attributes
        self.mesh = mesh
        self.original_mesh = mesh
        self.bounds = self._compute_bounds()

        # Attributes
        self.verbose = verbose
        self.stats = {
            "processed": 0,
            "successful": 0,
            "failed": 0,
            "volume_fixed": 0,
            "watertight_fixed": 0,
            "degenerate_removed": 0,
        }

        # Transformation tracking
        self.transform_stack: list[MeshManager.Transform] = []
        self.M_world_from_local: np.ndarray = np.eye(4, dtype=float)
        self.M_local_from_world: np.ndarray = np.eye(4, dtype=float)

    def log(self, message: str, level: str = "INFO"):
        """Compatibility shim: delegate to module logger respecting self.verbose.

        Levels: INFO, WARNING, ERROR (unknown levels map to INFO).
        """
        if not self.verbose:
            return
        lvl = level.upper()
        if lvl == "INFO":
            logger.info(message)
        elif lvl == "WARNING":
            logger.warning(message)
        elif lvl == "ERROR":
            logger.error(message)
        else:
            logger.info(message)

    # =================================================================
    # MESH LOADING AND BASIC OPERATIONS
    # =================================================================

    def load_mesh(
        self, filepath: str, file_format: Optional[str] = None, *, validate_mcfs: bool = True
    ) -> trimesh.Trimesh:
        """Load a mesh from file.

        Parameters
        ----------
        filepath :
            Path to mesh file.
        file_format :
            Optional format specification (auto-detected if None).
        validate_mcfs :
            If True (default), require a single-component closed watertight
            triangle mesh (MCFS input precondition). Set False when loading
            meshes intended for repair.

        Returns
        -------
        trimesh.Trimesh
            The loaded mesh also stored on ``self.mesh``.

        Notes
        -----
        Loads with ``force=\"mesh\"`` and ``process=False``. Trimesh's default
        ``process=True`` merges duplicate vertices and can introduce non-manifold
        edges that flip ``is_watertight`` to False even when the on-disk mesh is
        closed — which is why an inventory pass with ``process=False`` can look
        fine while a processed load fails validation.

        Some formats, STL above all, store every triangle with its own copy of
        its corners, so nothing is connected on load. When the loaded mesh is
        not closed, corners with exactly identical coordinates are joined (see
        ``_merge_identical_vertices``). That is kept only if it creates no
        edge shared by more than two triangles, so separate parts that merely
        touch are not glued together.
        """
        if not os.path.isfile(filepath):
            raise ValueError(f"Failed to load mesh from {filepath}: file not found")
        try:
            load_kwargs: Dict[str, Any] = {"force": "mesh", "process": False}
            if file_format:
                load_kwargs["file_type"] = file_format
            mesh = trimesh.load(filepath, **load_kwargs)

            no_triangles = (
                "no triangles found; the file is empty or not in a mesh "
                "format trimesh can read"
            )
            # Older trimesh returns an empty list or scene when nothing parses.
            if isinstance(mesh, (list, tuple)) and len(mesh) == 0:
                raise ValueError(no_triangles)
            # Ensure we have a single mesh
            if isinstance(mesh, trimesh.Scene):
                # If it's a scene, try to get the first geometry
                geometries = list(mesh.geometry.values())
                if geometries:
                    mesh = geometries[0]
                else:
                    raise ValueError(no_triangles)

            if not isinstance(mesh, trimesh.Trimesh):
                raise ValueError(f"Loaded object is not a mesh: {type(mesh)}")
            if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
                raise ValueError(no_triangles)
            if not mesh.is_watertight:
                mesh = _merge_identical_vertices(mesh)

            if validate_mcfs:
                from .validate import validate_mcfs_mesh

                validate_mcfs_mesh(mesh)

            self.mesh = mesh
            self.original_mesh = mesh.copy()
            self.bounds = self._compute_bounds()

            # Reset transformation tracking on new load
            self.transform_stack.clear()
            self.M_world_from_local = np.eye(4, dtype=float)
            self.M_local_from_world = np.eye(4, dtype=float)

            if self.verbose:
                logger.info(
                    "Loaded mesh: %d vertices, %d faces",
                    len(mesh.vertices),
                    len(mesh.faces),
                )
                logger.debug("Bounds: %s", self.bounds)

            return mesh

        except Exception as e:
            raise ValueError(f"Failed to load mesh from {filepath}: {str(e)}") from e

    def save(self, filepath, file_format="obj"):
        """Export ``self.mesh`` to ``filepath`` via trimesh."""
        self.mesh.export(filepath, file_type=file_format)

    def copy(self):
        """Return a new ``MeshManager`` with a copied trimesh."""
        return MeshManager(self.mesh.copy(), verbose=self.verbose)

    def to_trimesh(self):
        """Return the underlying ``trimesh.Trimesh`` (same object)."""
        return self.mesh

    # =================================================================
    # TRANSFORM MANAGEMENT
    # =================================================================

    def _apply_and_record_transform(
        self,
        name: str,
        M: np.ndarray,
        *,
        params: Optional[Dict[str, Any]] = None,
        is_uniform_scale: bool = False,
        uniform_scale: Optional[float] = None,
    ) -> None:
        """Apply a 4x4 transform to the mesh and record it on the stack.

        This updates both the mesh vertices and the cumulative matrices.
        """
        if self.mesh is None:
            raise ValueError("No mesh loaded")
        M = np.asarray(M, dtype=float)
        if M.shape != (4, 4):
            raise ValueError("Transform matrix must be 4x4")

        # Apply to mesh using trimesh's built-in method
        try:
            self.mesh.apply_transform(M)
        except Exception:
            # Fallback manual apply
            v = np.asarray(self.mesh.vertices, dtype=float)
            ones = np.ones((v.shape[0], 1), dtype=float)
            vh = np.hstack([v, ones])
            v2 = (M @ vh.T).T[:, :3]
            self.mesh.vertices = v2

        # Update bounds
        self.bounds = self._compute_bounds()

        # Update composite matrices
        self.M_world_from_local = M @ self.M_world_from_local
        try:
            self.M_local_from_world = np.linalg.inv(self.M_world_from_local)
        except Exception:
            # Maintain previous inverse if singular; still record transform
            pass

        # Record
        self.transform_stack.append(
            MeshManager.Transform(
                name=name,
                M=M.copy(),
                params=None if params is None else dict(params),
                timestamp=datetime.now(),
                is_uniform_scale=bool(is_uniform_scale),
                uniform_scale=float(uniform_scale) if uniform_scale is not None else None,
            )
        )

    def apply_transform(self, M: np.ndarray, *, name: str = "custom", params: Optional[Dict[str, Any]] = None) -> trimesh.Trimesh:
        """Public method to apply and record an arbitrary 4x4 transform."""
        self._apply_and_record_transform(name, M, params=params)
        return self.mesh  # type: ignore[return-value]

    def get_composite_matrix(self) -> np.ndarray:
        """Return the cumulative 4x4 matrix mapping local->world (applied order)."""
        return self.M_world_from_local.copy()

    def get_inverse_matrix(self) -> np.ndarray:
        """Return the inverse composite 4x4 matrix (world->local)."""
        return self.M_local_from_world.copy()

    def _compute_bounds(self) -> Optional[Dict[str, Tuple[float, float]]]:
        """Compute mesh bounding box."""
        if self.mesh is None:
            return None

        min_coords = self.mesh.vertices.min(axis=0)
        max_coords = self.mesh.vertices.max(axis=0)

        return {
            "x": (min_coords[0], max_coords[0]),
            "y": (min_coords[1], max_coords[1]),
            "z": (min_coords[2], max_coords[2]),
        }

    def get_z_range(self) -> Tuple[float, float]:
        """Get the z-axis range of the mesh."""
        if self.bounds is None:
            raise ValueError("No mesh loaded")
        return self.bounds["z"]

    def center_mesh(self, center_on: str = "centroid") -> trimesh.Trimesh:
        """Center the mesh in place.

        Parameters
        ----------
        center_on :
            ``\"centroid\"``, ``\"bounds_center\"``, or ``\"origin\"``.

        Returns
        -------
        trimesh.Trimesh
            Centered mesh (also stored on ``self.mesh``).
        """
        if self.mesh is None:
            raise ValueError("No mesh loaded")

        if center_on == "centroid":
            center = self.mesh.centroid
        elif center_on == "bounds_center":
            center = self.mesh.bounds.mean(axis=0)
        elif center_on == "origin":
            center = np.array([0, 0, 0])
        else:
            raise ValueError(f"Unknown center_on option: {center_on}")

        # Build translation to move selected center to origin
        T = np.eye(4, dtype=float)
        T[:3, 3] = -np.asarray(center, dtype=float)
        self._apply_and_record_transform(
            "center",
            T,
            params={"center_on": center_on, "center": np.asarray(center, dtype=float).tolist()},
        )
        return self.mesh

    def scale_mesh(self, scale_factor: float) -> trimesh.Trimesh:
        """Scale the mesh uniformly in place.

        Parameters
        ----------
        scale_factor :
            Uniform scaling factor.

        Returns
        -------
        trimesh.Trimesh
            Scaled mesh (also stored on ``self.mesh``).
        """
        if self.mesh is None:
            raise ValueError("No mesh loaded")

        S = np.eye(4, dtype=float)
        sf = float(scale_factor)
        S[0, 0] = sf
        S[1, 1] = sf
        S[2, 2] = sf
        self._apply_and_record_transform(
            "normalize_scale",
            S,
            params={"scale_factor": sf},
            is_uniform_scale=True,
            uniform_scale=sf,
        )
        return self.mesh

    def align_with_z_axis(
        self, target_axis: Optional[np.ndarray] = None
    ) -> trimesh.Trimesh:
        """Align the mesh's principal axis with the z-axis.

        Parameters
        ----------
        target_axis :
            Target direction (default ``[0, 0, 1]``).

        Returns
        -------
        trimesh.Trimesh
            Aligned mesh (also stored on ``self.mesh``).
        """
        if self.mesh is None:
            raise ValueError("No mesh loaded")

        if target_axis is None:
            target_axis = np.array([0, 0, 1])

        # Compute principal axis using PCA
        vertices_centered = self.mesh.vertices - self.mesh.centroid
        covariance = np.cov(vertices_centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        # Principal axis is the eigenvector with largest eigenvalue
        principal_axis = eigenvectors[:, np.argmax(eigenvalues)]

        # Compute rotation to align principal axis with target
        rotation_matrix = self._rotation_matrix_between_vectors(
            principal_axis, target_axis
        )

        # Apply rotation about centroid to preserve position
        centroid = self.mesh.centroid
        R3 = rotation_matrix
        T1 = np.eye(4, dtype=float)
        T2 = np.eye(4, dtype=float)
        T1[:3, 3] = -centroid
        T2[:3, 3] = centroid
        R4 = np.eye(4, dtype=float)
        R4[:3, :3] = R3
        M = T2 @ R4 @ T1
        self._apply_and_record_transform(
            "rotate_to_z_principal_axis",
            M,
            params={
                "method": "PCA",
                "target_axis": np.asarray(target_axis, dtype=float).tolist()
                if target_axis is not None
                else [0.0, 0.0, 1.0],
                "centroid": centroid.tolist(),
            },
        )

        return self.mesh

    def _rotation_matrix_between_vectors(
        self, vec1: np.ndarray, vec2: np.ndarray
    ) -> np.ndarray:
        """Compute rotation matrix to rotate vec1 to vec2."""
        # Normalize vectors
        vec1 = vec1 / np.linalg.norm(vec1)
        vec2 = vec2 / np.linalg.norm(vec2)

        # Check if vectors are already aligned
        if np.allclose(vec1, vec2):
            return np.eye(3)
        if np.allclose(vec1, -vec2):
            # 180-degree rotation - find perpendicular axis
            perp = np.array([1, 0, 0]) if abs(vec1[0]) < 0.9 else np.array([0, 1, 0])
            axis = np.cross(vec1, perp)
            axis = axis / np.linalg.norm(axis)
            return self._rodrigues_rotation(axis, np.pi)

        # General case using Rodrigues' formula
        axis = np.cross(vec1, vec2)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(np.clip(np.dot(vec1, vec2), -1, 1))

        return self._rodrigues_rotation(axis, angle)

    def _rodrigues_rotation(self, axis: np.ndarray, angle: float) -> np.ndarray:
        """Rodrigues' rotation formula."""
        K = np.array(
            [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
        )
        return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K

    def _furthest_pair(self, points: np.ndarray) -> Tuple[int, int, np.ndarray]:
        """Return indices (i,j) of a furthest-apart pair and the vector points[j]-points[i]."""
        best_i = 0
        best_j = 1 if points.shape[0] > 1 else 0
        best_d2 = -1.0
        n = points.shape[0]
        for i in range(n - 1):
            diffs = points[i + 1 :] - points[i]
            if diffs.size == 0:
                continue
            d2 = np.einsum("ij,ij->i", diffs, diffs)
            if d2.size == 0:
                continue
            j_rel = int(np.argmax(d2))
            if d2[j_rel] > best_d2:
                best_d2 = float(d2[j_rel])
                best_i = i
                best_j = i + 1 + j_rel
        v = points[best_j] - points[best_i]
        return best_i, best_j, v

    def align_furthest_points_with_z(
        self,
        *,
        prefer_positive_z: bool = True,
        use_convex_hull: bool = True,
    ) -> trimesh.Trimesh:
        """Orient the mesh so the diameter between furthest points aligns with +Z.

        Computes a diameter of the point set (by default over convex-hull
        vertices), then rotates about the centroid so that vector aligns with
        the positive z-axis.

        Parameters
        ----------
        prefer_positive_z :
            If True, align the diameter to +Z; otherwise the sign is arbitrary.
        use_convex_hull :
            If True (default), compute the diameter over convex-hull vertices.

        Returns
        -------
        trimesh.Trimesh
            The rotated mesh (also stored on ``self.mesh``).
        """
        if self.mesh is None:
            raise ValueError("No mesh loaded")

        # Select candidate points
        try:
            points = (
                self.mesh.convex_hull.vertices
                if use_convex_hull and hasattr(self.mesh, "convex_hull")
                else self.mesh.vertices
            )
        except Exception:
            points = self.mesh.vertices

        points = np.asarray(points, dtype=float)
        if points.shape[0] < 2:
            # Nothing to do
            return self.mesh

        # Find furthest pair using a vectorized per-anchor pass (O(n^2) time, O(n) mem)
        best_i = 0
        best_j = 1
        best_d2 = -1.0
        n = points.shape[0]
        for i in range(n - 1):
            diffs = points[i + 1 :] - points[i]
            if diffs.size == 0:
                continue
            d2 = np.einsum("ij,ij->i", diffs, diffs)
            j_rel = int(np.argmax(d2))
            if d2[j_rel] > best_d2:
                best_d2 = float(d2[j_rel])
                best_i = i
                best_j = i + 1 + j_rel

        p1 = points[best_i]
        p2 = points[best_j]
        v = p2 - p1
        norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm <= 1e-12:
            # Degenerate case; nothing to rotate
            return self.mesh

        if prefer_positive_z and v[2] < 0:
            v = -v

        # Compute rotation from v to +Z
        target = np.array([0.0, 0.0, 1.0], dtype=float)
        R = self._rotation_matrix_between_vectors(v, target)

        # Rotate about centroid to preserve position via 4x4
        centroid = self.mesh.centroid
        T1 = np.eye(4, dtype=float)
        T2 = np.eye(4, dtype=float)
        T1[:3, 3] = -centroid
        T2[:3, 3] = centroid
        R4 = np.eye(4, dtype=float)
        R4[:3, :3] = R
        M = T2 @ R4 @ T1
        self._apply_and_record_transform(
            "align_furthest_points_with_z",
            M,
            params={
                "prefer_positive_z": bool(prefer_positive_z),
                "use_convex_hull": bool(use_convex_hull),
                "centroid": centroid.tolist(),
            },
        )

        # Post-rotation correction: compute the furthest pair on the rotated
        # vertices and ensure that vector is aligned with +Z as well. This
        # guards against cases where the exact furthest pair differs slightly
        # from the one chosen for the initial rotation.
        try:
            all_pts = np.asarray(self.mesh.vertices, dtype=float)
            if all_pts.shape[0] >= 2:
                _, _, v2 = self._furthest_pair(all_pts)
                if prefer_positive_z and v2[2] < 0:
                    v2 = -v2
                v2n = v2 / (np.linalg.norm(v2) + 1e-12)
                if v2n[2] < 0.999:
                    R2 = self._rotation_matrix_between_vectors(v2, target)
                    T1b = np.eye(4, dtype=float)
                    T2b = np.eye(4, dtype=float)
                    T1b[:3, 3] = -centroid
                    T2b[:3, 3] = centroid
                    R4b = np.eye(4, dtype=float)
                    R4b[:3, :3] = R2
                    M2 = T2b @ R4b @ T1b
                    self._apply_and_record_transform(
                        "align_furthest_points_with_z_correction",
                        M2,
                        params={"centroid": centroid.tolist()},
                    )
        except Exception:
            # If anything goes wrong, we keep the initial rotation which already
            # aligns the chosen diameter to +Z.
            pass

        # Final enforcement of +Z direction if requested: if the furthest-pair
        # vector still points to -Z due to numerical or selection ambiguities,
        # rotate 180 degrees about the X-axis around the centroid.
        try:
            if prefer_positive_z:
                Vfinal = np.asarray(self.mesh.vertices, dtype=float)
                if Vfinal.shape[0] >= 2:
                    _, _, vf = self._furthest_pair(Vfinal)
                    if vf[2] < 0:
                        # 180-degree rotation about X-axis
                        Rx = np.eye(4, dtype=float)
                        Rx[1, 1] = -1.0
                        Rx[2, 2] = -1.0
                        T1c = np.eye(4, dtype=float)
                        T2c = np.eye(4, dtype=float)
                        T1c[:3, 3] = -centroid
                        T2c[:3, 3] = centroid
                        Mfix = T2c @ Rx @ T1c
                        self._apply_and_record_transform(
                            "align_furthest_points_with_z_sign_fix",
                            Mfix,
                            params={"centroid": centroid.tolist()},
                        )
        except Exception:
            pass

        return self.mesh

    # combining the functions from utils into this class

    def analyze_mesh(self) -> dict:
        """
        Analyze and return mesh properties for diagnostic purposes.
        This function performs pure analysis without modifying the input mesh.

        Returns:
            Dictionary of mesh properties including volume, watertightness, winding consistency,
            face count, vertex count, bounds, and potential issues.
        """

        mesh = self.to_trimesh()
        # Initialize results dictionary
        results = {
            "face_count": len(mesh.faces),
            "vertex_count": len(mesh.vertices),
            "bounds": mesh.bounds.tolist() if hasattr(mesh, "bounds") else None,
            "is_watertight": mesh.is_watertight,
            "is_winding_consistent": mesh.is_winding_consistent,
            "issues": [],
        }

        # Calculate volume (report actual value, even if negative)
        try:
            results["volume"] = mesh.volume
            if mesh.volume < 0:
                results["issues"].append(
                    "Negative volume detected - face normals may be inverted"
                )
        except Exception as e:
            results["volume"] = None
            results["issues"].append(f"Volume calculation failed: {str(e)}")

        # Check for non-manifold edges
        try:
            if hasattr(mesh, "is_manifold"):
                results["is_manifold"] = mesh.is_manifold
                if not mesh.is_manifold:
                    results["issues"].append("Non-manifold edges detected")
        except Exception:
            results["is_manifold"] = None

        # Calculate topological properties using trimesh's built-in methods
        try:
            # Use trimesh's built-in euler_number property for correct topology calculation
            # For a sphere: euler_number = 2
            # For a torus: euler_number = 0
            # For a double torus: euler_number = -2
            # Genus = (2 - euler_number) / 2

            results["euler_characteristic"] = mesh.euler_number

            # Only calculate genus for closed (watertight) meshes
            if mesh.is_watertight:
                # For a closed orientable surface: genus = (2 - euler_number) / 2
                results["genus"] = int((2 - mesh.euler_number) / 2)

                # Sanity check - genus should be non-negative for simple shapes
                if results["genus"] < 0:
                    results["genus"] = (
                        0  # Default to 0 for simple shapes like spheres, cylinders
                    )
                    results["issues"].append(
                        "Calculated negative genus, defaulting to 0"
                    )
            else:
                # For non-watertight meshes, genus is not well-defined
                results["genus"] = None
                results["issues"].append("Genus undefined for non-watertight mesh")
        except Exception as e:
            results["genus"] = None
            results["euler_characteristic"] = None
            results["issues"].append(f"Topology calculation failed: {str(e)}")

        # Analyze face normals
        try:
            if hasattr(mesh, "face_normals") and mesh.face_normals is not None:
                # Get statistics on face normal directions
                results["normal_stats"] = {
                    "mean": mesh.face_normals.mean(axis=0).tolist(),
                    "std": mesh.face_normals.std(axis=0).tolist(),
                    "sum": mesh.face_normals.sum(axis=0).tolist(),
                }

                # Check if normals are predominantly pointing inward (negative volume)
                if results.get("volume", 0) < 0:
                    results["normal_direction"] = "inward"
                else:
                    results["normal_direction"] = "outward"
        except Exception as e:
            results["normal_stats"] = None
            results["issues"].append(f"Normal analysis failed: {str(e)}")

        # Check for duplicate vertices and faces
        try:
            unique_verts = np.unique(mesh.vertices, axis=0)
            results["duplicate_vertices"] = len(mesh.vertices) - len(unique_verts)
            if results["duplicate_vertices"] > 0:
                results["issues"].append(
                    f"Found {results['duplicate_vertices']} duplicate vertices"
                )
        except Exception:
            results["duplicate_vertices"] = None

        # Check for degenerate faces (zero area)
        try:
            if hasattr(mesh, "area_faces"):
                degenerate_count = np.sum(mesh.area_faces < 1e-8)
                results["degenerate_faces"] = int(degenerate_count)
                if degenerate_count > 0:
                    results["issues"].append(
                        f"Found {degenerate_count} degenerate faces"
                    )
        except Exception:
            results["degenerate_faces"] = None

        # Check for connected components
        try:
            components = mesh.split(only_watertight=False)
            results["component_count"] = len(components)
            if len(components) > 1:
                results["issues"].append(
                    f"Mesh has {len(components)} disconnected components"
                )
        except Exception:
            results["component_count"] = None

        return results

    def log_mesh_analysis(self, verbose: bool = False) -> None:
        """Analyze a mesh and log a formatted report of its properties.

        Parameters
        ----------
        verbose :
            Log additional detail when True.
        """
        analysis = self.analyze_mesh()

        logger.info("Mesh Analysis Report")
        logger.info("====================")

        # Basic properties
        logger.info("\nGeometry:")
        logger.info("  * Vertices: %s", analysis['vertex_count'])
        logger.info("  * Faces: %s", analysis['face_count'])
        if analysis.get("component_count") is not None:
            logger.info("  * Components: %s", analysis['component_count'])
        if analysis.get("volume") is not None:
            logger.info("  * Volume: %.2f", analysis['volume'])
        if analysis.get("bounds") is not None:
            min_bound, max_bound = analysis["bounds"]
            logger.info(
                "  * Bounds: [%.1f, %.1f, %.1f] to [%.1f, %.1f, %.1f]",
                min_bound[0],
                min_bound[1],
                min_bound[2],
                max_bound[0],
                max_bound[1],
                max_bound[2],
            )

        # Mesh quality
        logger.info("\nMesh Quality:")
        logger.info("  * Watertight: %s", analysis['is_watertight'])
        logger.info("  * Winding Consistent: %s", analysis['is_winding_consistent'])
        if analysis.get("is_manifold") is not None:
            logger.info("  * Manifold: %s", analysis['is_manifold'])
        if analysis.get("normal_direction") is not None:
            logger.info("  * Normal Direction: %s", analysis['normal_direction'])
        if analysis.get("duplicate_vertices") is not None:
            logger.info("  * Duplicate Vertices: %s", analysis['duplicate_vertices'])
        if analysis.get("degenerate_faces") is not None:
            logger.info("  * Degenerate Faces: %s", analysis['degenerate_faces'])

        # Topology
        if (
            analysis.get("genus") is not None
            or analysis.get("euler_characteristic") is not None
        ):
            logger.info("\nTopology:")
            if analysis.get("genus") is not None:
                logger.info("  * Genus: %s", analysis['genus'])
            if analysis.get("euler_characteristic") is not None:
                logger.info("  * Euler Characteristic: %s", analysis['euler_characteristic'])

        # Issues
        if analysis["issues"]:
            logger.info("\nIssues Detected (%d):", len(analysis['issues']))
            for i, issue in enumerate(analysis["issues"]):
                logger.info("  %d. %s", i + 1, issue)
        else:
            logger.info("\nNo issues detected")

        # Detailed stats
        if verbose and analysis.get("normal_stats") is not None:
            logger.info("\nNormal Statistics:")
            mean = analysis["normal_stats"]["mean"]
            sum_val = analysis["normal_stats"]["sum"]
            logger.info("  * Mean: [%.4f, %.4f, %.4f]", mean[0], mean[1], mean[2])
            logger.info("  * Sum: [%.4f, %.4f, %.4f]", sum_val[0], sum_val[1], sum_val[2])

        logger.info("\nRecommendation:")
        if analysis["issues"]:
            logger.info("  Consider using repair_mesh() to fix the detected issues.")
        else:
            logger.info("  Mesh appears to be in good condition.")
        logger.info("====================")

    def repair_mesh(
        self,
        fix_holes: bool = True,
        remove_duplicates: bool = True,
        fix_normals: bool = True,
        remove_degenerate: bool = True,
        fix_negative_volume: bool = True,
        keep_largest_component: bool = False,
        verbose: bool = True,
    ) -> trimesh.Trimesh:
        """Attempt to repair common mesh issues to improve watertightness and quality.

        Operates on ``self.mesh`` via :meth:`to_trimesh` (same object when a mesh
        is already loaded). Updates ``self.mesh`` in place and returns it.

        Already-watertight meshes skip face dedupe / hole fill / component
        isolation. Proximity vertex welding (``Trimesh.process`` /
        ``merge_vertices``) is never applied: it can turn a closed manifold
        into a non-manifold mesh when coincident-but-distinct vertices are
        welded at pinch or contact seams.

        Parameters
        ----------
        fix_holes :
            Attempt to fill holes (only if the mesh is not already watertight).
        remove_duplicates :
            Remove duplicate faces (skipped when already watertight).
        fix_normals :
            Fix face normal consistency.
        remove_degenerate :
            Remove degenerate faces (skipped when already watertight).
        fix_negative_volume :
            Invert faces if the mesh volume is negative.
        keep_largest_component :
            Keep only the largest connected component (skipped when already
            watertight).
        verbose :
            Print a repair summary when True.

        Returns
        -------
        trimesh.Trimesh
            The repaired mesh stored on ``self.mesh`` (not an independent copy of
            the pre-repair geometry).
        """

        mesh = self.to_trimesh()

        repair_log = []
        n0 = int(len(mesh.vertices))
        already_watertight = bool(mesh.is_watertight)

        # Fix negative volume by inverting faces if needed
        if fix_negative_volume:
            try:
                # Check if the mesh has a negative volume
                if hasattr(mesh, "volume") and mesh.volume < 0:
                    initial_volume = mesh.volume
                    mesh.invert()
                    repair_log.append(
                        f"Inverted faces to fix negative volume: {initial_volume:.2f} → {mesh.volume:.2f}"
                    )
            except Exception as e:
                repair_log.append(f"Failed to fix negative volume: {e}")

        # Fix winding consistency (safe: does not merge vertices)
        if fix_normals:
            try:
                if not mesh.is_winding_consistent:
                    mesh.fix_normals()
                    if mesh.is_winding_consistent:
                        repair_log.append("Fixed face normal winding consistency")
                    else:
                        repair_log.append(
                            "Attempted to fix normals but still inconsistent"
                        )
            except Exception as e:
                repair_log.append(f"Failed to fix normals: {e}")

        # Closed manifold meshes may still have spatially coincident but
        # topologically distinct vertices (pinch / contact / export seams).
        # Trimesh process()/merge_vertices() welds those and creates
        # non-manifold edges, flipping is_watertight to False. Do not run
        # merge-prone steps on an already-watertight input.
        if already_watertight and bool(mesh.is_watertight):
            repair_log.append(
                "Mesh already watertight; skipped merge/dedupe/process "
                "(proximity welding can create non-manifold edges)"
            )
        else:
            # Remove duplicate and degenerate faces
            if remove_duplicates:
                try:
                    initial_faces = len(mesh.faces)
                    mesh.remove_duplicate_faces()
                    removed_faces = initial_faces - len(mesh.faces)
                    if removed_faces > 0:
                        repair_log.append(f"Removed {removed_faces} duplicate faces")
                except Exception as e:
                    repair_log.append(f"Failed to remove duplicate faces: {e}")

            if remove_degenerate:
                try:
                    initial_faces = len(mesh.faces)
                    mesh.remove_degenerate_faces()
                    removed_faces = initial_faces - len(mesh.faces)
                    if removed_faces > 0:
                        repair_log.append(f"Removed {removed_faces} degenerate faces")
                except Exception as e:
                    repair_log.append(f"Failed to remove degenerate faces: {e}")

            # Attempt to fill holes
            if fix_holes:
                try:
                    if not mesh.is_watertight:
                        mesh.fill_holes()
                        if mesh.is_watertight:
                            repair_log.append(
                                "Successfully filled holes - mesh is now watertight"
                            )
                        else:
                            repair_log.append(
                                "Attempted to fill holes but mesh still not watertight"
                            )
                except Exception as e:
                    repair_log.append(f"Failed to fill holes: {e}")

            # Keep only the largest component if requested
            if keep_largest_component:
                try:
                    components = mesh.split(only_watertight=False)
                    if len(components) > 1:
                        # Keep the largest component by volume or face count
                        volumes = [
                            abs(c.volume) if hasattr(c, "volume") else len(c.faces)
                            for c in components
                        ]
                        largest_idx = np.argmax(volumes)
                        mesh = components[largest_idx]
                        repair_log.append(
                            f"Kept largest of {len(components)} components "
                            f"(volume: {volumes[largest_idx]:.2f})"
                        )
                except Exception as e:
                    repair_log.append(f"Failed to isolate largest component: {e}")

            # Intentionally no mesh.process()/merge_vertices(): welding
            # near-coincident vertices often destroys manifold topology.

        if int(len(mesh.vertices)) != n0 and already_watertight:
            repair_log.append(
                f"WARNING: vertex count changed on watertight input "
                f"({n0} → {len(mesh.vertices)})"
            )

        # Store repair log as mesh metadata
        if not hasattr(mesh, "metadata"):
            mesh.metadata = {}
        mesh.metadata["repair_log"] = repair_log

        # Log repair summary
        if verbose:
            if repair_log:
                logger.info("Mesh Repair Summary:")
                for log_entry in repair_log:
                    logger.info("  • %s", log_entry)

                # Final mesh status
                logger.info("\nFinal Mesh Status:")
                logger.info(
                    "  • Volume: %s",
                    mesh.volume if hasattr(mesh, "volume") else "N/A",
                )
                logger.info("  • Watertight: %s", mesh.is_watertight)
                logger.info("  • Winding consistent: %s", mesh.is_winding_consistent)
                logger.info("  • Faces: %d", len(mesh.faces))
                logger.info("  • Vertices: %d", len(mesh.vertices))
            else:
                logger.info("No repairs needed - mesh is in good condition")

        self.mesh = mesh
        return mesh


    def visualize_mesh_3d(
        self,
        title: str = "3D Mesh Visualization",
        color: str = "lightblue",
        backend: str = "auto",
        show_axes: bool = True,
        show_wireframe: bool = False,
        width: int = 800,
        height: int = 600,
    ) -> Optional[object]:
        """Create a 3D visualization of a mesh.

        Parameters
        ----------
        title :
            Plot title.
        color :
            Mesh color (named color or RGB).
        backend :
            ``\"auto\"`` (prefer Plotly, then Matplotlib), ``\"plotly\"``, or
            ``\"matplotlib\"``. Requires ``pymcfs[viz]``.
        show_axes :
            Whether to show coordinate axes.
        show_wireframe :
            Whether to show a wireframe overlay.
        width, height :
            Figure size in pixels (Plotly).

        Returns
        -------
        figure
            Backend-dependent figure.

        Raises
        ------
        ImportError
            If the plotting library is not installed (``pymcfs[viz]``).
        """
        if backend == "auto":
            # Prefer plotly, then matplotlib; if neither is installed the plotly
            # path raises an ImportError explaining how to install them.
            from importlib.util import find_spec

            if find_spec("plotly") is None and find_spec("matplotlib") is not None:
                backend = "matplotlib"
            else:
                backend = "plotly"

        if backend == "plotly":
            return self._visualize_mesh_plotly(
                title, color, show_axes, show_wireframe, width, height
            )
        elif backend == "matplotlib":
            return self._visualize_mesh_matplotlib(
                title, color, show_axes, show_wireframe
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _visualize_mesh_plotly(
        self, title, color, show_axes, show_wireframe, width=800, height=600
    ):
        """Plotly-based mesh visualization."""
        go = require_plotly()

        vertices = self.mesh.vertices
        faces = self.mesh.faces

        # Create mesh trace
        mesh_trace = go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            opacity=0.8,
            color=color,
            name="Mesh",
        )

        fig = go.Figure(data=[mesh_trace])

        # Add wireframe if requested
        if show_wireframe:
            # Create wireframe edges
            edge_trace = []
            for face in faces:
                for i in range(3):
                    v1, v2 = face[i], face[(i + 1) % 3]
                    edge_trace.extend(
                        [
                            vertices[v1][0],
                            vertices[v2][0],
                            None,
                            vertices[v1][1],
                            vertices[v2][1],
                            None,
                            vertices[v1][2],
                            vertices[v2][2],
                            None,
                        ]
                    )

            if edge_trace:
                fig.add_trace(
                    go.Scatter3d(
                        x=edge_trace[::3],
                        y=edge_trace[1::3],
                        z=edge_trace[2::3],
                        mode="lines",
                        line=dict(color="black", width=1),
                        name="Wireframe",
                    )
                )

        # Configure layout
        fig.update_layout(
            title=title,
            autosize=False,
            width=width,
            height=height,
            scene=dict(
                aspectmode="data",
                xaxis=dict(visible=show_axes),
                yaxis=dict(visible=show_axes),
                zaxis=dict(visible=show_axes),
            ),
        )

        return fig

    def _visualize_mesh_matplotlib(self, title, color, show_axes, show_wireframe):
        """Matplotlib-based mesh visualization."""
        plt = require_matplotlib_pyplot()
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        vertices = self.mesh.vertices
        faces = self.mesh.faces

        # Create mesh surface
        poly3d = Poly3DCollection(
            vertices[faces],
            alpha=0.7,
            facecolor=color,
            edgecolor="black" if show_wireframe else None,
        )
        ax.add_collection3d(poly3d)

        ax.set_xlim(vertices[:, 0].min(), vertices[:, 0].max())
        ax.set_ylim(vertices[:, 1].min(), vertices[:, 1].max())
        ax.set_zlim(vertices[:, 2].min(), vertices[:, 2].max())

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)

        if not show_axes:
            ax.set_axis_off()

        plt.tight_layout()
        return fig

    def visualize_mesh_slice_interactive(
        self,
        title: str = "Interactive Mesh Slice",
        z_range: Optional[Tuple[float, float]] = None,
        num_slices: int = 50,
        slice_color: str = "red",
        mesh_color: str = "lightblue",
        mesh_opacity: float = 0.3,
    ) -> object:
        """Interactive 3D mesh view with a controllable z-slice plane (Plotly).

        Parameters
        ----------
        title :
            Plot title.
        z_range :
            ``(min_z, max_z)`` for the slice slider; auto-detected if None.
        num_slices :
            Number of slider positions.
        slice_color :
            Color for the intersection polyline.
        mesh_color :
            Color for the 3D mesh.
        mesh_opacity :
            Mesh opacity in ``[0, 1]``.

        Returns
        -------
        plotly.graph_objects.Figure
            Figure with slider.

        Raises
        ------
        ImportError
            If Plotly is not installed (``pymcfs[viz]``).
        """
        go = require_plotly()

        mesh = self.mesh

        # Determine z-range if not provided
        if z_range is None:
            z_min, z_max = mesh.vertices[:, 2].min(), mesh.vertices[:, 2].max()
            # Add small padding
            padding = (z_max - z_min) * 0.05
            z_min -= padding
            z_max += padding
        else:
            z_min, z_max = z_range

        # Create the base figure with the mesh
        fig = go.Figure()

        # Add the mesh to the figure
        fig.add_trace(
            go.Mesh3d(
                x=mesh.vertices[:, 0],
                y=mesh.vertices[:, 1],
                z=mesh.vertices[:, 2],
                i=mesh.faces[:, 0],
                j=mesh.faces[:, 1],
                k=mesh.faces[:, 2],
                opacity=mesh_opacity,
                color=mesh_color,
                name="Mesh",
            )
        )

        # Function to create a slice at a given z-value
        def create_slice_trace(z_value):
            # Calculate intersection with plane at z_value
            section = mesh.section(plane_origin=[0, 0, z_value], plane_normal=[0, 0, 1])

            # If no intersection, return None
            if (
                section is None
                or not hasattr(section, "entities")
                or len(section.entities) == 0
            ):
                return None

            # Process all entities in the section to get 3D coordinates
            all_points = []

            for entity in section.entities:
                if hasattr(entity, "points") and len(entity.points) > 0:
                    # Get the actual 2D coordinates
                    points_2d = section.vertices[entity.points]

                    # Convert to 3D by adding z_value
                    points_3d = np.column_stack(
                        [points_2d, np.full(len(points_2d), z_value)]
                    )

                    # Add closing point if needed (to complete the loop)
                    if len(points_2d) > 2 and not np.array_equal(
                        points_2d[0], points_2d[-1]
                    ):
                        closing_point = np.array(
                            [points_2d[0][0], points_2d[0][1], z_value]
                        )
                        points_3d = np.vstack([points_3d, closing_point])

                    # Add to all points list
                    all_points.extend(points_3d.tolist())

                    # Add None to create a break between separate entities
                    all_points.append([None, None, None])

            # If we have points, create a scatter trace
            if all_points:
                x_coords = [p[0] if p is not None else None for p in all_points]
                y_coords = [p[1] if p is not None else None for p in all_points]
                z_coords = [p[2] if p is not None else None for p in all_points]

                return go.Scatter3d(
                    x=x_coords,
                    y=y_coords,
                    z=z_coords,
                    mode="lines",
                    line=dict(color=slice_color, width=5),
                    name=f"Slice at z={z_value:.2f}",
                )

            return None

        # Create initial slice
        initial_z = (z_min + z_max) / 2
        initial_slice = create_slice_trace(initial_z)

        # Add initial slice to figure if it exists
        if initial_slice:
            fig.add_trace(initial_slice)

        # Create frames for animation
        frames = []
        for i, z_val in enumerate(np.linspace(z_min, z_max, num_slices)):
            # Create a slice at this z-value
            slice_trace = create_slice_trace(z_val)

            # If we have a valid slice, add it to frames
            if slice_trace:
                frame_data = [fig.data[0], slice_trace]  # Mesh and slice
            else:
                frame_data = [fig.data[0]]  # Just the mesh

            frames.append(
                go.Frame(
                    data=frame_data,
                    name=f"frame_{i}",
                    traces=[0, 1],  # Update both traces
                )
            )

        # Create slider steps
        steps = []
        for i, z_val in enumerate(np.linspace(z_min, z_max, num_slices)):
            step = dict(
                args=[
                    [f"frame_{i}"],
                    {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                ],
                label=f"{z_val:.2f}",
                method="animate",
            )
            steps.append(step)

        # Configure the slider
        sliders = [
            dict(
                active=num_slices // 2,  # Start in the middle
                currentvalue={
                    "prefix": "Z-value: ",
                    "visible": True,
                    "xanchor": "right",
                },
                pad={"t": 50, "b": 10},
                len=0.9,
                x=0.1,
                y=0,
                steps=steps,
            )
        ]

        # Configure the figure layout
        fig.update_layout(
            title=title,
            scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))),
            height=800,  # Taller to make room for slider
            margin=dict(l=50, r=50, b=100, t=100),  # Add margin at bottom for slider
            sliders=sliders,
            # Add animation controls
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    y=0,
                    x=0,
                    xanchor="left",
                    yanchor="top",
                    pad=dict(t=60, r=10),
                    buttons=[
                        dict(
                            label="Play",
                            method="animate",
                            args=[
                                None,
                                {
                                    "frame": {"duration": 200, "redraw": True},
                                    "fromcurrent": True,
                                },
                            ],
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[
                                [None],
                                {
                                    "frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate",
                                },
                            ],
                        ),
                        dict(
                            label="Reset View",
                            method="relayout",
                            args=[{"scene.camera.eye": dict(x=1.5, y=1.5, z=1.5)}],
                        ),
                    ],
                )
            ],
        )

        # Set frames
        fig.frames = frames

        return fig

    def visualize_mesh_slice_grid(
        self,
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        title: str = "Mesh Slice Grid",
        num_slices: int = 9,
        z_range: Optional[Tuple[float, float]] = None,
    ) -> Optional[object]:
        """Grid of cross-sections through the mesh (Plotly subplots).

        Parameters
        ----------
        vertices, faces :
            Optional overrides; default to ``self.mesh``.
        title :
            Plot title.
        num_slices :
            Number of slices (ideally a perfect square for the grid layout).
        z_range :
            ``(min_z, max_z)``; auto-detected if None.

        Returns
        -------
        plotly.graph_objects.Figure
            Subplot grid.

        Raises
        ------
        ImportError
            If Plotly is not installed (``pymcfs[viz]``).
        """
        import math

        go = require_plotly()
        from plotly.subplots import make_subplots

        mesh = self.mesh

        # Determine grid size
        grid_size = int(math.sqrt(num_slices))
        if grid_size * grid_size != num_slices:
            grid_size = int(math.ceil(math.sqrt(num_slices)))
            num_slices = grid_size * grid_size

        # Determine Z range
        if z_range is None:
            z_min, z_max = mesh.vertices[:, 2].min(), mesh.vertices[:, 2].max()
        else:
            z_min, z_max = z_range

        # Create Z levels
        z_levels = np.linspace(z_min, z_max, num_slices)

        # Create subplots
        fig = make_subplots(
            rows=grid_size,
            cols=grid_size,
            subplot_titles=[f"Z = {z:.2f}" for z in z_levels],
            specs=[[{"type": "xy"}] * grid_size for _ in range(grid_size)],
        )

        # Generate slices and add to subplots
        for i, z_level in enumerate(z_levels):
            row = i // grid_size + 1
            col = i % grid_size + 1

            try:
                # Get 2D cross-section
                slice_2d = mesh.section(
                    plane_origin=[0, 0, z_level], plane_normal=[0, 0, 1]
                )

                if (
                    slice_2d is not None
                    and hasattr(slice_2d, "entities")
                    and len(slice_2d.entities) > 0
                ):
                    # Plot each entity in the slice
                    for entity in slice_2d.entities:
                        if hasattr(entity, "points"):
                            points = slice_2d.vertices[entity.points]
                            # Close the loop
                            points_closed = np.vstack([points, points[0]])

                            fig.add_trace(
                                go.Scatter(
                                    x=points_closed[:, 0],
                                    y=points_closed[:, 1],
                                    mode="lines",
                                    line=dict(color="red", width=2),
                                    showlegend=False,
                                ),
                                row=row,
                                col=col,
                            )

                # Set equal aspect ratio for each subplot
                fig.update_xaxes(scaleanchor="y", scaleratio=1, row=row, col=col)
                fig.update_xaxes(title_text="X", row=row, col=col)
                fig.update_yaxes(title_text="Y", row=row, col=col)

            except Exception:
                # If slicing fails, just leave subplot empty
                pass

        fig.update_layout(
            title=title,
            height=150 * grid_size,
            showlegend=False,
        )

        return fig

