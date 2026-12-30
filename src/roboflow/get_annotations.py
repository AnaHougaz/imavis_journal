import os
from roboflow import Roboflow

from getpass import getpass

rf = Roboflow(api_key=getpass("Roboflow API key: "))
rf.workspace("ana-hougaz-s-workspace").search_export(
    query="split:train",
    dataset="segmentation-2-bcsa9",
    format="coco",
    location="./segmentation-2-export",
)
