import re
import subprocess
import time
from pathlib import Path

import cv2

from app.services.video_service import VideoService


_FRAME_PROGRESS_RE = re.compile(r"Processed frames\s+(\d+)-(\d+)/(\d+)")


class VideoEnhancementService:

    def __init__(self):
        self.video_service = VideoService()

        self.wsl_project_dir = (
            "/home/pc/thesis/mmagic"
        )

    def enhance_video(
        self,
        input_video_path: str,
        output_video_path: str,
        gpu_fraction: float = 0.5,
        max_dimension: int | None = 960,
        progress_cb=None,
    ):

        frames_dir = "outputs/frames_for_enhancement"
        enhanced_dir = "outputs/frames_enhanced"

        metadata = self.video_service.get_metadata(
            input_video_path
        )
        total_frames = int(metadata.get("frame_count") or metadata.get("total_frames") or 0)
        if total_frames <= 0:
            cap = cv2.VideoCapture(str(input_video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        fps = float(metadata.get("fps") or 30.0)
        duration_sec = total_frames / max(1.0, fps)

        for directory in [frames_dir, enhanced_dir]:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            for old_frame in path.glob("*.png"):
                old_frame.unlink()

        t_total0 = time.perf_counter()

        if progress_cb:
            progress_cb("extract", 0, total_frames)
        t_ext0 = time.perf_counter()
        self.video_service.extract_frames(
            input_video_path,
            frames_dir,
        )

        if max_dimension is not None:
            if progress_cb:
                progress_cb("resize", 0, total_frames)
            self.resize_frames_for_enhancement(
                frames_dir,
                max_dimension=max_dimension,
            )
        extract_resize_sec = time.perf_counter() - t_ext0

        if progress_cb:
            progress_cb("infer", 0, total_frames)
        t_inf0 = time.perf_counter()
        self.run_basicvsrpp(
            frames_dir,
            enhanced_dir,
            gpu_fraction=gpu_fraction,
            progress_cb=progress_cb,
        )
        infer_sec = time.perf_counter() - t_inf0

        if progress_cb:
            progress_cb("rebuild", total_frames, total_frames)
        t_reb0 = time.perf_counter()
        self.restore_frame_resolution(
            enhanced_dir,
            metadata["width"],
            metadata["height"],
        )

        self.video_service.rebuild_video(
            enhanced_dir,
            output_video_path,
            metadata["fps"],
        )
        rebuild_sec = time.perf_counter() - t_reb0
        total_sec = time.perf_counter() - t_total0

        return {
            "extract_resize_sec": round(extract_resize_sec, 2),
            "infer_sec": round(infer_sec, 2),
            "rebuild_sec": round(rebuild_sec, 2),
            "total_sec": round(total_sec, 2),
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 2),
            "max_dimension": max_dimension,
            "width": int(metadata["width"]),
            "height": int(metadata["height"]),
            "fps": round(fps, 2),
        }

    @staticmethod
    def resize_frames_for_enhancement(
        frames_directory: str,
        max_dimension: int,
    ):
        frames_dir = Path(frames_directory)

        for frame_path in frames_dir.glob("*.png"):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise RuntimeError(
                    f"Could not read enhancement frame: {frame_path}"
                )

            height, width = frame.shape[:2]
            largest_dimension = max(width, height)
            if largest_dimension <= max_dimension:
                continue

            scale = max_dimension / largest_dimension
            resized = cv2.resize(
                frame,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
            if not cv2.imwrite(str(frame_path), resized):
                raise RuntimeError(
                    f"Could not resize enhancement frame: {frame_path}"
                )

    @staticmethod
    def restore_frame_resolution(
        frames_directory: str,
        width: int,
        height: int,
    ):
        frames_dir = Path(frames_directory)

        for frame_path in frames_dir.glob("*.png"):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise RuntimeError(
                    f"Could not read enhanced frame: {frame_path}"
                )

            restored = cv2.resize(
                frame,
                (width, height),
                interpolation=cv2.INTER_CUBIC,
            )
            if not cv2.imwrite(str(frame_path), restored):
                raise RuntimeError(
                    f"Could not restore enhanced frame: {frame_path}"
                )

    def run_basicvsrpp(
        self,
        input_frames_dir,
        output_frames_dir,
        gpu_fraction: float = 0.5,
        progress_cb=None,
    ):
        """Run chunked BasicVSR++ inference through WSL with live stdout progress."""

        output_dir = Path(output_frames_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for output_frame in output_dir.glob("*.png"):
            output_frame.unlink()

        input_wsl = (
            "/mnt/c/Users/pc/Documents/THESIS 1/"
            "cctv-weapon-detection-system/"
            f"{input_frames_dir}"
        )
        output_wsl = (
            "/mnt/c/Users/pc/Documents/THESIS 1/"
            "cctv-weapon-detection-system/"
            f"{output_frames_dir}"
        )

        proc = subprocess.Popen(
            [
                "wsl",
                "/home/pc/thesis/mmagic_env/bin/python",
                "-u",
                "/home/pc/thesis/mmagic/"
                "basicvsr_enhance_folder.py",
                input_wsl,
                output_wsl,
                str(gpu_fraction),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        output_lines = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            output_lines.append(line)
            print(line, flush=True)
            if progress_cb:
                match = _FRAME_PROGRESS_RE.search(line)
                if match:
                    end_idx = int(match.group(2)) + 1
                    total = int(match.group(3))
                    progress_cb("infer", min(end_idx, total), total)

        returncode = proc.wait()
        if returncode != 0:
            raise RuntimeError(
                "\n".join(output_lines[-20:]) or "BasicVSR++ WSL process failed."
            )

    def verify_wsl_access(self):
        result = subprocess.run(
            [
                "wsl",
                "bash",
                "-c",
                "echo BasicVSR_OK",
            ],
            capture_output=True,
            text=True,
        )

        return (
            result.returncode == 0
            and "BasicVSR_OK"
            in result.stdout
        )