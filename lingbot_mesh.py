"""Reconstruct a colored surface from LingBot's RGB, depth, and camera poses."""

from contextlib import ExitStack
import shutil
import tempfile

import numpy as np


VERTEX = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
FACE = np.dtype([("size", "u1"), ("indices", "<i4", (3,))])
MESH_STRIDE = 2
DEPTH_JUMP = .05
MAX_FUSED_FACES = 240000


def mesh_header(vertices, faces):
    return (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {vertices}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {faces}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")


def vertex_records(points, colors):
    record = np.empty(len(points), dtype=VERTEX)
    record["xyz"], record["rgb"] = points, colors
    return record


def face_records(indices):
    record = np.empty(len(indices), dtype=FACE)
    record["size"], record["indices"] = 3, indices
    return record


def reliable(depth, confidence, threshold, mask):
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence >= threshold)
    if mask is not None:
        valid &= mask
    return valid


def tessellate(depth, confidence, rgb, pose, intrinsics, threshold, mask=None):
    depth_grid = depth[::MESH_STRIDE, ::MESH_STRIDE]
    valid = reliable(depth, confidence, threshold, mask)[::MESH_STRIDE, ::MESH_STRIDE]
    ids = np.arange(depth_grid.size, dtype=np.int32).reshape(depth_grid.shape)
    top_left, top_right = ids[:-1, :-1], ids[:-1, 1:]
    bottom_left, bottom_right = ids[1:, :-1], ids[1:, 1:]
    depths = np.where(valid, depth_grid, 0).ravel()
    use_alternate = (
        np.abs(depths[top_right] - depths[bottom_left])
        < np.abs(depths[top_left] - depths[bottom_right])
    )
    favored = np.stack((top_left, bottom_left, bottom_right, top_left, bottom_right, top_right), axis=-1)
    alternate = np.stack((top_left, bottom_left, top_right, bottom_left, bottom_right, top_right), axis=-1)
    candidates = np.where(use_alternate[..., None], alternate, favored).reshape(-1, 3)
    candidates = candidates[valid.ravel()[candidates].all(axis=1)]
    triangle_depth = depths[candidates]
    nearest = triangle_depth.min(axis=1)
    faces = candidates[(triangle_depth.max(axis=1) - nearest) <= DEPTH_JUMP * nearest]
    used, remapped = np.unique(faces.ravel(), return_inverse=True)
    z = depths[used]
    y, x = np.divmod(used, depth_grid.shape[1])
    x, y = x * MESH_STRIDE, y * MESH_STRIDE
    camera = np.column_stack(((x - intrinsics[0, 2]) * z / intrinsics[0, 0],
                              (y - intrinsics[1, 2]) * z / intrinsics[1, 1], z))
    world = camera @ pose[:, :3].T + pose[:, 3]
    return world, rgb[y, x], remapped.reshape(-1, 3)


class GridMesh:
    def __init__(self, resources):
        self.vert = resources.enter_context(tempfile.TemporaryFile())
        self.face = resources.enter_context(tempfile.TemporaryFile())
        self.vertices = self.faces = 0

    def add(self, *args):
        points, colors, faces = tessellate(*args)
        if self.vertices + len(points) > np.iinfo(np.int32).max:
            raise ValueError("The mesh exceeds the PLY format limit")
        self.vert.write(vertex_records(points, colors).tobytes())
        self.face.write(face_records(faces + self.vertices).tobytes())
        self.vertices += len(points)
        self.faces += len(faces)

    def write(self, destination):
        if self.faces:
            with destination.open("wb") as file:
                file.write(mesh_header(self.vertices, self.faces))
                for source in (self.vert, self.face):
                    source.seek(0)
                    shutil.copyfileobj(source, file)
        return {"method": "depth_grid", "vertices": self.vertices, "triangles": self.faces}


class FusedMesh:
    def __init__(self, resources):
        import open3d as o3d

        self.o3d = o3d
        self.volume = None
        self.voxel = None
        self.preview = GridMesh(resources)

    def add(self, depth, confidence, rgb, pose, intrinsics, threshold, mask):
        valid = reliable(depth, confidence, threshold, mask)
        if not valid.any():
            return
        self.preview.add(depth, confidence, rgb, pose, intrinsics, threshold, mask)
        o3d = self.o3d
        depths = depth[valid]
        if self.volume is None:
            # Depth is in scene units. Derive voxel size from the observed image footprint.
            f = float(min(intrinsics[0, 0], intrinsics[1, 1]))
            self.voxel = max(float(np.median(depths)) * max(1.5 / f, .0025), 1e-6)
            self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=self.voxel, sdf_trunc=4 * self.voxel,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                depth_sampling_stride=2,
            )
        limit = float(np.quantile(depths, .99)) * 1.02
        frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb, dtype=np.uint8)),
            o3d.geometry.Image(np.ascontiguousarray(np.where(valid, depth, 0), dtype=np.float32)),
            depth_scale=1.0, depth_trunc=limit, convert_rgb_to_intensity=False,
        )
        height, width = depth.shape
        k = o3d.camera.PinholeCameraIntrinsic(width, height, intrinsics[0, 0], intrinsics[1, 1],
                                              intrinsics[0, 2], intrinsics[1, 2])
        world_from_camera = np.eye(4)
        world_from_camera[:3] = pose
        self.volume.integrate(frame, k, np.linalg.inv(world_from_camera))

    def write(self, destination):
        if self.volume is not None:
            mesh = self.volume.extract_triangle_mesh()
            mesh.remove_degenerate_triangles()
            mesh.remove_unreferenced_vertices()
            if len(mesh.triangles) > MAX_FUSED_FACES:
                mesh = mesh.simplify_quadric_decimation(MAX_FUSED_FACES)
            faces = np.asarray(mesh.triangles)
            if len(faces):
                points = np.asarray(mesh.vertices)
                colors = np.rint(np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8)
                with destination.open("wb") as file:
                    file.write(mesh_header(len(points), len(faces)))
                    file.write(vertex_records(points, colors).tobytes())
                    file.write(face_records(faces).tobytes())
                return {"method": "tsdf", "vertices": len(points), "triangles": len(faces), "voxel": self.voxel}
        return {**self.preview.write(destination), "requested": "tsdf"}
