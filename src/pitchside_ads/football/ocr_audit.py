"""Standalone OCR comparison. The signed report and its exposure clock are immutable."""

from pathlib import Path

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.brand_gallery import local_file, read_gallery
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.export_verify import verify_bundle
from pitchside_ads.football.registry import STAGES


def audit_text(
    *, bundle: Path, manifest_sha256: str, video: Path, gallery: Path, weights: Path, target: Path
) -> str:
    if target.resolve().is_relative_to(bundle.resolve()):
        raise ConfigError("诊断输出必须位于原报告目录之外")
    verify_bundle(bundle, manifest_sha256=manifest_sha256)
    facts = read_json(bundle / "facts.json")
    summary = facts["summary"]
    if not summary.get("ocr") or summary["media"]["kind"] != "file":
        raise ConfigError("需要固定了文字复核参数的录像报告")
    if hash_file(local_file(video)) != summary["source_sha256"]:
        raise ConfigError("原录像摘要不符")
    pin = facts["models"]["brand"]["gallery_sha256"]
    if not pin:
        raise ConfigError("缺少图库摘要")
    _, refs = read_gallery(str(gallery), pin, ())
    cfg = summary["ocr"]
    stage = STAGES.get("adaptive-ocr")(
        **STAGES.check_params("adaptive-ocr", cfg, where="audit_text")
    )
    result = stage.exact_text(
        facts["frames"], video=video, weights=weights, brand_ids=[ref.brand_id for ref in refs]
    )
    if hash_file(video) != summary["source_sha256"]:
        raise ConfigError("复核期间录像已变更")
    with new_output(target) as folder:
        write_json(
            folder / "text.json",
            dict(
                schema="football-ocr-diagnostic-v1",
                manifest_sha256=manifest_sha256,
                source_sha256=summary["source_sha256"],
                gallery_sha256=pin,
                ocr=cfg,
                **result,
            ),
        )
    return hash_file(target / "text.json")
