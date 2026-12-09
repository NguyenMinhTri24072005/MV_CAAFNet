"""caafseg — thư viện suy luận CAAF-ResUNet không phụ thuộc torch (SPECS §11.3).

Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.

    from caafseg import read_volume, load_model, segment
    vol = read_volume("ct.zip")
    bundle = load_model("models")                 # bundle production trong registry
    res = segment(vol, (z, y, x), bundle)
"""
from caafseg.bundle import Bundle, BundleError, load_bundle, load_model
from caafseg.io import Volume, VolumeError, read_volume
from caafseg.measure import MEASURE_VERSION, measure
from caafseg.segment import SegmentError, SegmentOptions, SegmentResult, segment

__version__ = "0.1.0"
__all__ = ["Bundle", "BundleError", "load_bundle", "load_model", "Volume", "VolumeError", "read_volume",
           "MEASURE_VERSION", "measure", "SegmentError", "SegmentOptions", "SegmentResult", "segment", "__version__"]
