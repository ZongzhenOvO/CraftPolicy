import numpy as np
import mmcv
from mmcv.datasets.builder import PIPELINES


@PIPELINES.register_module()
class B2DLoadPointsFromFile(object):

    def _load_points(self, pts_filename):
        import laspy
        with laspy.open(pts_filename) as file:
            point_cloud = file.read()

        points = np.array(point_cloud.xyz, dtype=np.float32)
        points[:, 1] = - points[:, 1]  # left-hand 2 right-hand

        return points

    def __call__(self, results):
        """Call function to load points data from file.
        """
        pts_filename = results["pts_filename"]
        points = self._load_points(pts_filename)
        results["points"] = points
        return results
