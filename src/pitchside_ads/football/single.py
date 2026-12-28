"""单图推理与几何叠图。模型包独立于训练工作区，不写回模型卡。"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.bundle import CALIBRATION, MANIFEST, new_output, open_bundle
from pitchside_ads.football.inference import CalibratedPredictor
from pitchside_ads.models.card import MODEL_JSON


def mask_overlay(image: Image.Image, mask: Image.Image) -> Image.Image:
    """仅在栏面内着色。孔洞和场外像素不变，亮色内边标出预测边界。"""
    if image.mode != "RGB" or mask.mode != "L" or image.size != mask.size:
        raise ConfigError("叠图需要同尺寸 RGB 图和灰度掩膜")
    edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(5)))
    tint = Image.blend(image, Image.new("RGB", image.size, (0, 211, 175)), 0.43)
    output = Image.composite(tint, image, mask)
    output.paste((146, 255, 221), mask=edge)
    return output


def quad_overlay(image: Image.Image, logos: list[dict]) -> Image.Image:
    """保留实际四条边，裁剪区域边界外的坐标只在绘制时截断。"""
    output = image.copy()
    draw = ImageDraw.Draw(output)
    width = max(2, round(max(image.size) / 650))
    for label in logos:
        pts = label["quad"]
        corners = list(zip(pts[::2], pts[1::2], strict=True))
        for color, stroke in [("#10223c", width + 2), ("#ffda4e", width)]:
            draw.line([*corners, corners[0]], fill=color, width=stroke, joint="curve")
        text = f"{label['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text)
        w, h = right - left + 8, bottom - top + 6
        x = max(0, min(image.width - w, round(min(p[0] for p in corners))))
        y = max(0, min(image.height - h, round(min(p[1] for p in corners)) - h))
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill="#10223c")
        draw.text((x + 4 - left, y + 3 - top), text, fill="#ffda4e")
    return output


def _input_hashes(bundle: Path, image: Path, choice: Path | None) -> dict[Path, str]:
    """权重由模型包单独校验。其余输入在加载前和发布前分别核对。"""
    paths = [bundle / name for name in (MODEL_JSON, CALIBRATION, MANIFEST)]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ConfigError("模型包缺少本地常规文件或在推理过程中发生变化")
    paths.append(image)
    if choice is not None:
        paths.append(choice)
    try:
        return {p: hash_file(p) for p in paths}
    except OSError as exc:
        raise ConfigError("无法读取图像、模型包或选模记录，输入可能发生变化") from exc


def predict_image(
    bundle: Path, image: Path, output: Path, *, device: str = "cpu", choice: Path | None = None
) -> dict:
    """分割保存原图二值掩膜，OBB 仅输出栏内裁剪的四角点和置信度。"""
    if not re.fullmatch(r"cpu|[0-9]+", device):
        raise ConfigError("设备须为 cpu 或单个显卡编号")
    if not image.is_file() or image.suffix.lower() not in {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }:
        raise ConfigError("需要一张本地图像")
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ConfigError("结果目录不能位于模型包内")
    with new_output(output) as stage:
        inputs = _input_hashes(bundle, image, choice)
        with Image.open(image) as src:
            if getattr(src, "n_frames", 1) != 1:
                raise ConfigError("单图推理不接受多帧文件")
            normalized = src.format != "PNG" or src.mode != "RGB" or src.getexif().get(274, 1) != 1
            entry, val = open_bundle(bundle, choice=choice)
            runner = CalibratedPredictor(entry, val, device=device)
            if normalized and runner.decode_rgb is not None:
                frame = runner.decode_rgb(image)
            else:
                frame = ImageOps.exif_transpose(src).convert("RGB")
            frame.info.clear()
        source = image.resolve()
        if normalized:
            # 与可视化使用同一方向和颜色。临时文件不会随结果发布。
            source = stage.parent / "input.png"
            frame.save(source)
        result = runner.predict(source, frame.size)
        payload = {
            "schema": "football-prediction-v1",
            "task": entry.card.task,
            "image": image.name,
            "input_sha256": inputs[image],
            "size": list(frame.size),
            "exif_transposed_rgb": True,
            "normalized_png": normalized,
            "model": entry.card.ref,
            "weights_sha256": val["weights_sha256"],
            "manifest_sha256": inputs[bundle / MANIFEST],
            "calibration_sha256": inputs[bundle / CALIBRATION],
            **({"choice_sha256": inputs[choice]} if choice is not None else {}),
            "thresholds_from": val["ref"],
            "threshold": runner.threshold,
            "operator": ">=",
            "device": runner.device,
            "params": runner.params,
            "geometry": val["geometry"],
            "simulated": False,
        }
        if entry.card.task == "segment":
            binary = Image.fromarray(result.astype("uint8") * 255)
            binary.save(stage / "mask.png")
            overlay = mask_overlay(frame, binary)
            payload.update(
                mask="mask.png",
                mask_sha256=hash_file(stage / "mask.png"),
                board_pixels=int(result.sum()),
                area_fraction=float(result.mean()),
            )
        else:
            overlay = quad_overlay(frame, result)
            payload.update(detections=result, instances=len(result), coordinates="crop_pixels")
        overlay.save(stage / "overlay.png")
        payload.update(overlay="overlay.png", overlay_sha256=hash_file(stage / "overlay.png"))
        write_json(stage / "prediction.json", payload)
        try:
            if (
                entry.weights.is_symlink()
                or hash_file(entry.weights) != val["weights_sha256"]
                or _input_hashes(bundle, image, choice) != inputs
            ):
                raise ConfigError("图像、模型包或选模记录在推理过程中发生变化")
        except OSError as exc:
            raise ConfigError("推理权重不可读或发生变化") from exc
    return payload
