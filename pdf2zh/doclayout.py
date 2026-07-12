import abc
import os
import os.path
import sys
import logging

try:
    import numpy as np
except ImportError:
    np = None

if np is None:
    raise ImportError("numpy is required for pdf2zh.doclayout")

import ast

logger = logging.getLogger(__name__)

# --- iOS-safe imports ---
# On iOS, onnx/onnxruntime/huggingface_hub/cv2 may not be available.
# We gracefully degrade and provide IOSBridgeModel as a fallback.

_has_onnx = False
_has_cv2 = False

try:
    import cv2
    # Verify cv2 is functional (not just a stub)
    _test_img = np.zeros((2, 2, 3), dtype=np.uint8)
    cv2.resize(_test_img, (1, 1))
    _has_cv2 = True
except (ImportError, NotImplementedError, Exception):
    _has_cv2 = False

try:
    import onnx
    import onnxruntime
    _has_onnx = True
except ImportError:
    _has_onnx = False

try:
    from babeldoc.assets.assets import get_doclayout_onnx_model_path
except ImportError:
    def get_doclayout_onnx_model_path():
        raise NotImplementedError("babeldoc.assets not available")

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

try:
    from pdf2zh.config import ConfigManager
except ImportError:
    ConfigManager = None


# --- DocLayout-YOLO standard class names (10 classes) ---
DOCLAYOUT_YOLO_NAMES = {
    0: "title",
    1: "plain_text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}

DOCLAYOUT_YOLO_STRIDE = 32


class DocLayoutModel(abc.ABC):
    @staticmethod
    def load_onnx():
        model = OnnxModel.from_pretrained()
        return model

    @staticmethod
    def load_available():
        """Load the best available model for the current platform."""
        if _has_onnx:
            try:
                return DocLayoutModel.load_onnx()
            except Exception as e:
                logger.warning(f"Failed to load OnnxModel: {e}")
        # Fallback: IOSBridgeModel (requires model_path to be set later)
        logger.info("Using IOSBridgeModel fallback (no onnxruntime)")
        return None

    @property
    @abc.abstractmethod
    def stride(self) -> int:
        """Stride of the model input."""
        pass

    @abc.abstractmethod
    def predict(self, image, imgsz=1024, **kwargs) -> list:
        """
        Predict the layout of a document page.

        Args:
            image: The image of the document page.
            imgsz: Resize the image to this size. Must be a multiple of the stride.
            **kwargs: Additional arguments.
        """
        pass


class YoloResult:
    """Helper class to store detection results from ONNX model."""

    def __init__(self, boxes, names):
        self.boxes = [YoloBox(data=d) for d in boxes]
        self.boxes.sort(key=lambda x: x.conf, reverse=True)
        self.names = names


class YoloBox:
    """Helper class to store detection results from ONNX model."""

    def __init__(self, data):
        self.xyxy = data[:4]
        self.conf = data[-2]
        self.cls = data[-1]


# --- OnnxModel: original implementation using onnxruntime (desktop) ---

class OnnxModel(DocLayoutModel):
    def __init__(self, model_path: str):
        if not _has_onnx:
            raise ImportError(
                "onnx and onnxruntime are required for OnnxModel. "
                "On iOS, use IOSBridgeModel instead."
            )
        self.model_path = model_path

        model = onnx.load(model_path)
        metadata = {d.key: d.value for d in model.metadata_props}
        self._stride = ast.literal_eval(metadata["stride"])
        self._names = ast.literal_eval(metadata["names"])

        self.model = onnxruntime.InferenceSession(model.SerializeToString())

    @staticmethod
    def from_pretrained():
        pth = get_doclayout_onnx_model_path()
        return OnnxModel(pth)

    @property
    def stride(self):
        return self._stride

    def resize_and_pad_image(self, image, new_shape):
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        h, w = image.shape[:2]
        new_h, new_w = new_shape

        r = min(new_h / h, new_w / w)
        resized_h, resized_w = int(round(h * r)), int(round(w * r))

        image = cv2.resize(
            image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
        )

        pad_w = (new_w - resized_w) % self.stride
        pad_h = (new_h - resized_h) % self.stride
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        left, right = pad_w // 2, pad_w - pad_w // 2

        image = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        return image

    def scale_boxes(self, img1_shape, boxes, img0_shape):
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad_x = round((img1_shape[1] - img0_shape[1] * gain) / 2 - 0.1)
        pad_y = round((img1_shape[0] - img0_shape[0] * gain) / 2 - 0.1)
        boxes[..., :4] = (boxes[..., :4] - [pad_x, pad_y, pad_x, pad_y]) / gain
        return boxes

    def predict(self, image, imgsz=1024, **kwargs):
        orig_h, orig_w = image.shape[:2]
        pix = self.resize_and_pad_image(image, new_shape=imgsz)
        pix = np.transpose(pix, (2, 0, 1))  # CHW
        pix = np.expand_dims(pix, axis=0)  # BCHW
        pix = pix.astype(np.float32) / 255.0
        new_h, new_w = pix.shape[2:]

        preds = self.model.run(None, {"images": pix})[0]

        preds = preds[preds[..., 4] > 0.25]
        preds[..., :4] = self.scale_boxes(
            (new_h, new_w), preds[..., :4], (orig_h, orig_w)
        )
        return [YoloResult(boxes=preds, names=self._names)]


OnnxModel._swift_inference_fn = None


def _create_swift_ctypes_bridge_callable():
    """Return swift_doclayout_inference from the host app binary for Swift registration."""
    import ctypes

    try:
        main_program = ctypes.CDLL(None)
        fn = main_program.swift_doclayout_inference
        fn.restype = ctypes.c_int32
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        return fn
    except (OSError, AttributeError):
        return None


# --- IOSBridgeModel: uses ctypes to call Swift ONNX bridge on iOS ---

class IOSBridgeModel(DocLayoutModel):
    """
    Document layout model for iOS that delegates ONNX inference to Swift
    via the swift_doclayout_inference C function (ctypes bridge).

    Swift side handles: image preprocessing (resize, pad, BCHW normalization),
    ONNX Runtime inference, postprocessing (NMS, box scaling).

    Python side handles: writing raw image data to temp file, reading JSON results.
    """

    def __init__(self, model_path: str):
        """
        Args:
            model_path: Path to .onnx model file accessible on the iOS filesystem.
        """
        self.model_path = model_path
        self._stride = DOCLAYOUT_YOLO_STRIDE
        self._names = dict(DOCLAYOUT_YOLO_NAMES)
        self._bridge_fn = None

        logger.info(f"IOSBridgeModel initialized with model: {model_path}")

    @property
    def stride(self):
        return self._stride

    def _get_bridge_function(self):
        """Lazily load the ctypes bridge function."""
        if self._bridge_fn is not None:
            return self._bridge_fn

        import ctypes
        import ctypes.util

        # The swift_doclayout_inference function is exported from the main app binary
        # via @_cdecl in DocLayoutBridge.swift. On iOS, we can load it from the
        # main executable or from a framework.
        fn = None

        # Strategy 1: Try loading from the main executable (RTLD_DEFAULT)
        try:
            RTLD_DEFAULT = ctypes.c_void_p(0)  # dlsym(RTLD_DEFAULT, ...) on macOS/iOS
            # Use ctypes.CDLL with None to get the main program handle
            main_program = ctypes.CDLL(None)
            fn = main_program.swift_doclayout_inference
            fn.restype = ctypes.c_int32
            fn.argtypes = [
                ctypes.c_char_p,  # image_path
                ctypes.c_int32,   # imgsz
                ctypes.c_char_p,  # model_path
                ctypes.c_char_p,  # output_path
            ]
            logger.info("IOSBridgeModel: Loaded swift_doclayout_inference from main program")
        except (OSError, AttributeError) as e:
            logger.warning(f"IOSBridgeModel: Failed to load from main program: {e}")
            fn = None

        if fn is None:
            raise RuntimeError(
                "Could not find swift_doclayout_inference. "
                "Ensure DocLayoutBridge.swift is compiled into the app."
            )

        self._bridge_fn = fn
        return self._bridge_fn

    def predict(self, image, imgsz=1024, **kwargs):
        """
        Predict document layout by delegating to Swift ONNX bridge.

        Args:
            image: numpy array (H, W, 3) in BGR format (from PyMuPDF via numpy).
            imgsz: Target size for model input.

        Returns:
            List containing a single YoloResult with detected boxes.
        """
        import struct
        import json
        import tempfile

        bridge_fn = self._get_bridge_function()

        h, w = image.shape[:2]

        # Convert BGR -> RGB (PyMuPDF produces BGR via [:, :, ::-1])
        # The image from high_level.py is already BGR (via [:, :, ::-1] on RGB pixmap)
        # Swift bridge expects RGB data
        rgb_image = image[:, :, ::-1].copy()

        # Write image data to temp file:
        # Format: [width:int32_le][height:int32_le][RGB pixel bytes]
        img_fd, img_path = tempfile.mkstemp(suffix=".bin", prefix="doclayout_img_")
        out_fd, out_path = tempfile.mkstemp(suffix=".json", prefix="doclayout_out_")
        try:
            os.close(out_fd)  # Close output fd, Swift will write to it

            with os.fdopen(img_fd, 'wb') as f:
                f.write(struct.pack('<ii', w, h))  # little-endian int32
                f.write(rgb_image.tobytes())

            # Call Swift bridge
            ret = bridge_fn(
                img_path.encode('utf-8'),
                imgsz,
                self.model_path.encode('utf-8'),
                out_path.encode('utf-8'),
            )

            if ret != 0:
                logger.error(f"IOSBridgeModel: swift_doclayout_inference returned {ret}")
                # Return empty result on failure
                return [YoloResult(boxes=np.empty((0, 6), dtype=np.float32), names=self._names)]

            # Read JSON result
            with open(out_path, 'r') as f:
                result = json.load(f)

            boxes_list = result.get("boxes", [])
            if not boxes_list:
                return [YoloResult(boxes=np.empty((0, 6), dtype=np.float32), names=self._names)]

            # Convert to numpy array: [[x1, y1, x2, y2, conf, cls], ...]
            # Swift bridge already returns boxes in original image coordinates
            preds = np.array(boxes_list, dtype=np.float32)

            return [YoloResult(boxes=preds, names=self._names)]

        finally:
            # Clean up temp files
            try:
                os.unlink(img_path)
            except OSError:
                pass
            try:
                os.unlink(out_path)
            except OSError:
                pass


class ModelInstance:
    value: OnnxModel = None
