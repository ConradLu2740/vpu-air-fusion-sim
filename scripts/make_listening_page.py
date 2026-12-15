import argparse
import csv
import html
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_diverse"))
    args = parser.parse_args()
    rows = list(csv.DictReader((args.output_dir / "metrics.csv").open(encoding="utf-8")))
    selected = []
    for noise_type in ("wind", "traffic", "chatter"):
        for snr in (0.0, 20.0):
            match = next(
                row
                for row in rows
                if row["noise_type"] == noise_type and float(row["snr_db"]) == snr
            )
            selected.append(match)

    blocks = []
    for row in selected:
        name = row["name"]
        items = []
        for method, label in (
            ("raw_air", "原始气导麦"),
            ("rule", "规则法"),
            ("neural", "神经融合"),
            ("neural_no_vpu", "去 VPU 消融"),
        ):
            audio_path = args.output_dir / "audio" / f"{name}_{method}.wav"
            audio_src = audio_path.relative_to(args.output_dir).as_posix()
            si = float(row[f"{method}_si_snr"])
            stoi = float(row[f"{method}_stoi"])
            pesq = float(row[f"{method}_pesq"])
            items.append(
                "<div class='item'>"
                f"<strong>{html.escape(label)}</strong> "
                f"<span>SI-SNR {si:.2f} dB · STOI {stoi:.3f} · PESQ {pesq:.3f}</span>"
                f"<audio controls preload='none' src='{html.escape(audio_src)}'></audio>"
                "</div>"
            )
        blocks.append(
            "<section>"
            f"<h2>{html.escape(name)}</h2>"
            + "".join(items)
            + "</section>"
        )

    page = (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<title>VPU 融合试听</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:980px;margin:40px auto;padding:0 20px;}"
        "section{border:1px solid #ddd;border-radius:12px;padding:16px;margin:20px 0;}"
        ".item{display:grid;grid-template-columns:180px 1fr;gap:8px;align-items:center;margin:12px 0;}"
        "audio{width:100%;grid-column:1/-1;}span{color:#555;font-size:14px;}"
        "</style><h1>VPU 融合试听</h1>"
        "<p>建议戴耳机，先听原始气导麦，再比较规则法和神经融合。</p>"
        + "".join(blocks)
        + "</html>"
    )
    for row in selected:
        for method in ("raw_air", "rule", "neural", "neural_no_vpu"):
            audio_path = args.output_dir / "audio" / f"{row['name']}_{method}.wav"
            if not audio_path.exists():
                raise FileNotFoundError(audio_path)
    target = args.output_dir / "listening.html"
    target.write_text(page, encoding="utf-8")
    print(target.resolve())


if __name__ == "__main__":
    main()
