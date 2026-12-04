"""Approximate (hand-read) positions of the 5 tissue landmarks T1..T5 in each
tabletop photo. They are snapped to blob centroids by landmarks.refine_blob.
None = landmark hidden (the can is standing on it)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DATA  # noqa: E402
D = os.path.join(DATA, "PICS for AI") + os.sep
MAP = D + "Table-Satellite.jpeg"
APPROX = {
    "map": (MAP, {"T1": (587, 561), "T2": (1076, 928), "T3": (194, 1066), "T4": (469, 1652), "T5": (1030, 1703)}),
    # oblique "trail camera" views
    "cam_empty": (D + "Table-Camera.jpeg", {"T1": (270, 775), "T2": (704, 559), "T3": (1173, 1112), "T4": (1627, 750), "T5": (1402, 535)}),
    "cam_A": (D + "WhatsApp Image 2026-12-04 at 14.58.21.jpeg", {"T1": (530, 938), "T3": (1265, 1224), "T4": (1703, 847), "T5": (1479, 541)}),
    "cam_B": (D + "WhatsApp Image 2026-12-04 at 14.58.22 (1).jpeg", {"T2": (867, 781), "T3": (1234, 1234), "T4": (1669, 963), "T5": (1438, 734)}),
    "cam_C": (D + "WhatsApp Image 2026-12-04 at 14.58.21 (2).jpeg", {"T1": (571, 949), "T2": (816, 667), "T4": (1575, 796)}),
    # top-down ground-truth views of the same can placements
    "top_A": (D + "WhatsApp Image 2026-12-04 at 14.58.21 (1).jpeg", {"T1": (673, 969), "T3": (1122, 1336), "T4": (1601, 1030), "T5": (1612, 551)}),
    "top_B": (D + "WhatsApp Image 2026-12-04 at 14.58.22 (2).jpeg", {"T2": (1177, 953), "T3": (347, 1112), "T4": (612, 1652), "T5": (1142, 1673)}),
    "top_C": (D + "WhatsApp Image 2026-12-04 at 14.58.22.jpeg", {"T1": (500, 785), "T2": (765, 316), "T4": (1469, 755), "T5": (1438, 265)}),
}
