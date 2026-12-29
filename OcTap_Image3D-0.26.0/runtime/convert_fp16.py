"""Convert the verified BiRefNet weight to fp16 for DirectML (run in the converter venv).

Standard library plus onnx / onnxconverter-common only; never imports bpy.
Usage: python convert_fp16.py SOURCE TARGET
Inputs/outputs stay float32 (keep_io_types), so the inference code is unchanged.
"""
import hashlib
import sys
import warnings


def main():
    source, target = sys.argv[1], sys.argv[2]
    warnings.filterwarnings("ignore", category=UserWarning)
    import onnx
    from onnxconverter_common import float16
    model = onnx.load(source)
    converted = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(converted, target)
    digest = hashlib.sha256()
    with open(target, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    print(digest.hexdigest(), flush=True)


if __name__ == "__main__":
    main()
