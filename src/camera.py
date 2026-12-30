"""Geometria de aquisição. Fonte única de PPM/FOV para pose e face.

O EXIF das 36 imagens é Nikon D7000 (sensor DX 23,6 mm, 4928 px), não D700.
"""
import re
from functools import lru_cache
from PIL import Image

IMAGE_DIR = "data/images"
SENSOR_WIDTH_MM = 23.6
IMAGE_WIDTH_PX = 4928
PIXEL_PITCH_MM = SENSOR_WIDTH_MM / IMAGE_WIDTH_PX  # 4,79 um
PPM_BINS = [0, 50, 75, 100, 150, 200, 300, 500, float("inf")]
PPM_LABELS = ["<50", "50-75", "75-100", "100-150", "150-200", "200-300", "300-500", ">500"]


def parse_fname(fname):
    """Distância (m) e focal nominal (mm) a partir do nome do arquivo."""
    m = re.search(r"d_(\d+)_f_(\d+)", fname)
    return float(m.group(1)), float(m.group(2))


@lru_cache(maxsize=None)
def geometry(fname):
    """distance, focal nominal, PPM e FOV (PPM/FOV usam a focal real do EXIF)."""
    d, f_nom = parse_fname(fname)
    f_real = float(Image.open(f"{IMAGE_DIR}/{fname}").getexif().get_ifd(0x8769)[0x920A])
    ppm = f_real / (PIXEL_PITCH_MM * d)
    return {"distance": d, "focal": f_nom, "focal_exif": f_real,
            "ppm": ppm, "fov_w_m": IMAGE_WIDTH_PX / ppm}
