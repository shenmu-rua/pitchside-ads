"""Build the per-user Windows x64 client MSI with the approved local defense fixture."""

import argparse
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
VIDEO = "d5fb835b1b58e4dead32792ea6739b475d4c2ddf654b053c674f8602e4986339"
VERSION = "0.1.0"
PRODUCT = "{30DB8A0C-B385-48F8-9015-22CA8DF58E68}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sample(port, job, target):
    require(re.fullmatch("[0-9a-f]{32}", job) and 1 <= port <= 65535, "Invalid local job")
    url = f"http://127.0.0.1:{port}/api/v1/football/jobs/{job}/"
    with httpx.Client(base_url=url, timeout=90, trust_env=False) as client:
        detail = client.get("detail").raise_for_status().json()
        require(
            detail["summary"]["source_sha256"] == VIDEO
            and detail["status"] == "finished"
            and detail["revision"] == 1
            and detail["processed_ms"] == 7000
            and detail["processed_frames"] == 28
            and detail["summary"]["stages"]["brand"] == "commercial-template-v1",
            "Expected original 7s defense sample",
        )
        rates = detail["config"]["rates"]
        require(
            len(rates) == 1
            and rates[0]["scenario"] is True
            and rates[0]["price"] == "3000"
            and rates[0]["reference_ms"] == 30000
            and rates[0]["currency"] == "CNY",
            "Scenario only",
        )
        item = detail["exports"][-1]
        require(
            item["revision"] == 1 and item["pdf"] and not item["acceptance_version"],
            "Unreviewed PDF required",
        )
        archive = client.get("exports/" + item["archive"]).raise_for_status().content
    require(hashlib.sha256(archive).hexdigest() == item["archive_sha256"], "Archive mismatch")
    frames = []
    with ZipFile(io.BytesIO(archive)) as package:
        facts = json.loads(package.read("facts.json"))
        require(
            facts["report"] == detail["report"] and len(facts["frames"]) == 28, "Report mismatch"
        )
        for frame in facts["frames"]:
            raw = package.read(frame["overlay"])
            require(hashlib.sha256(raw).hexdigest() == frame["overlay_sha256"], "Evidence mismatch")
            with Image.open(io.BytesIO(raw)) as image:
                buf = io.BytesIO()
                image.resize((960, 540), Image.Resampling.LANCZOS).save(
                    buf, "PNG", compress_level=2
                )
                frames.append([frame["start_ms"], base64.b64encode(buf.getvalue()).decode("ascii")])
        (target / "report.pdf").write_bytes(package.read("report.pdf"))
    # No local service settings, audit, keys, model files or source video in the presentation.
    detail.update(
        config={},
        exports=[],
        audit=[],
        title="葡萄牙 vs 西班牙 · 教学试算",
        match_name="葡萄牙 vs 西班牙",
        summary={},
    )
    detail["report"] = {k: detail["report"][k] for k in ("brands", "rules")}
    (target / "match-demo.json").write_text(
        json.dumps(dict(detail=detail, frames=frames), ensure_ascii=False), encoding="utf-8"
    )


def installer(target):
    import msilib as m
    from msilib import schema, sequence

    require(m.AMD64, "Use 64-bit Python 3.12")
    output = target / f"SIDELINE-{VERSION}-x64.msi"
    db = m.init_database(
        str(output), schema, "SIDELINE - Pitchside Ads", PRODUCT, VERSION, "Pitchside Ads"
    )
    summary = db.GetSummaryInformation(1)
    summary.SetProperty(m.PID_WORDCOUNT, 10)
    summary.Persist()
    del summary

    def add(table, *rows, database=db):
        m.add_data(database, table, list(rows))

    add("InstallExecuteSequence", *sequence.InstallExecuteSequence)
    add("Property", ("ARPNOMODIFY", "1"), ("INSTALLLEVEL", "1"), ("ARPINSTALLLOCATION", "[APPDIR]"))
    add(
        "Directory",
        ("TARGETDIR", None, "SourceDir"),
        ("LocalAppDataFolder", "TARGETDIR", "."),
        ("APPDIR", "LocalAppDataFolder", "SIDELINE|Pitchside Ads"),
        ("DesktopFolder", "TARGETDIR", "."),
        ("ProgramMenuFolder", "TARGETDIR", "."),
    )
    add("Feature", ("Desktop", None, "SIDELINE", None, 1, 1, "APPDIR", 0))
    add(
        "Component",
        ("App", "{9D1D6EB6-4FC2-4177-A193-9B94A030616A}", "APPDIR", 260, None, "Installed"),
    )
    add("Registry", ("Installed", 1, r"Software\Pitchside Ads\SIDELINE", "Version", VERSION, "App"))
    add("FeatureComponents", ("Desktop", "App"))
    cab = m.CAB("payload.cab")
    for key, name, short in [
        ("Player", "pitchside-desktop.exe", "SIDE.EXE"),
        ("Replay", "match-demo.json", "DEMO.JSN"),
        ("Report", "report.pdf", "REPORT.PDF"),
    ]:
        path = target / name
        index, _ = cab.append(str(path), name, key)
        add("File", (key, "App", short + "|" + name, path.stat().st_size, None, None, 512, index))
    for key, folder, name, file, args in [
        ("DesktopLink", "DesktopFolder", "SIDELINE|SIDELINE", "Player", "--demo"),
        ("StartLink", "ProgramMenuFolder", "SIDELINE|SIDELINE Studio", "Player", None),
        ("ReportLink", "ProgramMenuFolder", "SIDERPT|SIDELINE Report", "Report", None),
    ]:
        add(
            "Shortcut",
            (
                key,
                folder,
                name,
                "App",
                "[#" + file + "]",
                args,
                None,
                None,
                None,
                None,
                1,
                "APPDIR",
            ),
        )
    cab.commit(db)
    db.Commit()
    del add, db
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".msi.sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    sys.stdout.write(f"{output}  {checksum}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    target = ROOT / "cache" / "defense"
    target.mkdir(parents=True, exist_ok=True)
    exe = target / "pitchside-desktop.exe"
    shutil.copyfile(ROOT / "apps/desktop/target/release" / exe.name, exe)
    sample(args.port, args.job, target)
    subprocess.run([str(exe), "--verify-demo"], check=True, timeout=60)
    installer(target)


if __name__ == "__main__":
    main()
