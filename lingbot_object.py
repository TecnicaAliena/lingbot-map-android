"""Use a selected image region to isolate a consistent volume in world coordinates."""

def parse_region(value):
    try:
        x0, y0, x1, y1 = map(float, value.split(","))
    except ValueError as error:
        raise ValueError("The box requires four normalized coordinates") from error
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and x1 - x0 >= .02 and y1 - y0 >= .02):
        raise ValueError("The object box is too small or outside the image")
    return x0, y0, x1, y1


class ObjectVolume:
    def __init__(self, region):
        self.region = region
        self.origin = None

    def mask(self, depth, confidence, transform, intrinsics, threshold):
        import numpy as np

        yy, xx = np.indices(depth.shape, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence >= threshold)
        z = np.where(valid, depth, 0)
        x = (xx - intrinsics[0, 2]) * z / intrinsics[0, 0]
        y = (yy - intrinsics[1, 2]) * z / intrinsics[1, 1]
        points = np.stack((x, y, z), axis=-1)
        if self.origin is None:
            selected = self._initialize(points, valid, xx, yy, transform)
            return selected
        # Test in the first camera's coordinates. The volume follows the scene,
        # so background is not admitted when the object moves across the image.
        pose = self.inverse_rotation @ transform[:, :3]
        offset = self.inverse_rotation @ (transform[:, 3] - self.origin)
        local = points @ pose.T + offset
        return valid & ((np.abs(local - self.center) <= self.extent).all(axis=-1))

    def _initialize(self, points, valid, xx, yy, transform):
        import numpy as np

        height, width = valid.shape
        x0, y0, x1, y1 = self.region
        border = valid & (xx >= x0 * width) & (xx < x1 * width) & (yy >= y0 * height) & (yy < y1 * height)
        center = border & (np.abs(xx / width - (x0 + x1) / 2) <= (x1 - x0) * .25)
        center &= np.abs(yy / height - (y0 + y1) / 2) <= (y1 - y0) * .25
        if np.count_nonzero(center) < 8:
            raise ValueError("Not enough points at the center of the object box")
        center_depth = points[..., 2][center]
        depth = float(np.median(center_depth))
        dispersion = float(np.median(np.abs(center_depth - depth)))
        tolerance = max(.035 * depth, min(.22 * depth, 3 * dispersion))
        foreground = border & (np.abs(points[..., 2] - depth) <= tolerance)
        if np.count_nonzero(foreground) < 8:
            raise ValueError("The object box does not identify a consistent surface")
        low, high = np.quantile(points[foreground], [.025, .975], axis=0)
        self.center = (low + high) / 2
        half = np.maximum((high - low) / 2, depth * .008)
        # Allow the hidden depth of the object to become visible as the camera orbits.
        self.extent = np.array([half[0] * 1.15, half[1] * 1.15, max(half[2] * 1.2, max(half[:2]) * .60)])
        self.inverse_rotation = np.linalg.inv(transform[:, :3])
        self.origin = transform[:, 3].copy()
        return foreground
