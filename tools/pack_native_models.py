"""Package only the model assets consumed by the embedded Android engine."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--temporal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [
        args.stem / "stem.pte", args.stem / "rope.f32", args.camera / "camera.pte",
        args.temporal / "temporal.pte", ROOT / "vulkan/dino-224/dino.pte",
        ROOT / "vulkan/frames-224/frames.pte", ROOT / "vulkan/depth-224/depth.pte",
    ]
    if any(not path.is_file() for path in files):
        parser.error("One or more exported assets are missing")
    temporal = json.loads((args.temporal / "export.json").read_text(encoding="utf-8"))
    camera_metadata = args.camera / "export.json"
    camera = json.loads(camera_metadata.read_text(encoding="utf-8"))["history_frames"] if camera_metadata.is_file() else 16
    format_tuple = (temporal["capacity_frames"], temporal.get("special_history_frames", 0), camera)
    if (temporal["image_size"] != 224 or temporal["query_frames"] != 2
            or temporal["cache_mode"] != "runner" or format_tuple not in {(4, 0, 16), (6, 64, 64)}):
        parser.error("The temporal and camera model combination is incompatible with Android")
    pending = args.output.with_suffix(".partial")
    with ZipFile(pending, "w", ZIP_STORED) as archive:
        for path in files:
            archive.write(path, path.name)
        if format_tuple == (6, 64, 64):
            archive.writestr("native-stream.json", json.dumps({
                "version": 2, "temporal_frames": 6, "archive_frames": 64, "camera_frames": 64,
            }) + "\n")
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("The model ZIP failed verification")
    pending.replace(args.output)
    print(f"{args.output} · {args.output.stat().st_size} byte")


if __name__ == "__main__":
    main()
