"""Introduction figure: compiles scripts/scenario.tex (TikZ) to results/figures/scenario.{pdf,png}.

  python scripts/scenario_figure.py

The figure states interval values, so they are checked against datasets/scenarios/jin.yaml first.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "scenario.tex"
FIGS = ROOT / "results" / "figures"
TEX = pathlib.Path(os.environ.get("APPDATA", "")) / "TinyTeX"


def check_values() -> None:
    sc = yaml.safe_load((ROOT / "datasets" / "scenarios" / "jin.yaml").read_text(encoding="utf-8"))
    md, es = sc["mobile_devices"], sc["edge_servers"]
    ox, oy = md["positions_m"][md["origin_device"]]
    near = min(range(es["count"]), key=lambda u: (es["positions_m"][u][0] - ox) ** 2 + (es["positions_m"][u][1] - oy) ** 2)
    text = SRC.read_text(encoding="utf-8")
    pair = lambda v, fmt: fmt.format(*(f"{x:g}" for x in v))   # noqa: E731
    for want in (pair(md["cpu_ghz"][md["origin_device"]], "{{{}}}{{{}}}{{GHz}}"),
                 pair(es["cpu_ghz"][near], "{{{}}}{{{}}}{{GHz}}"), pair(sc["cloud"]["cpu_ghz"], "{{{}}}{{{}}}{{GHz}}"),
                 pair(sc["links"]["wireless_uplink"]["bandwidth_mhz"], "$[{},\\,{}]$\\,MHz"),
                 pair(sc["links"]["backhaul_mbps"], "$[{},\\,{}]$\\,Mbit/s")):
        if want not in text:
            raise SystemExit(f"scenario.tex does not match jin.yaml: expected {want}")


def main() -> int:
    check_values()
    FIGS.mkdir(parents=True, exist_ok=True)
    tex = shutil.which("pdflatex") or str(TEX / "bin" / "windows" / "pdflatex.exe")
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(SRC, d)
        p = subprocess.run([tex, "-interaction=nonstopmode", "-halt-on-error", "scenario.tex"], cwd=d,
                           capture_output=True, text=True, errors="replace")
        if p.returncode:
            print(p.stdout[-2500:])
            return 1
        shutil.copy(pathlib.Path(d) / "scenario.pdf", FIGS / "scenario.pdf")
    gsdir = TEX / "tlpkg" / "tlgs"
    gs = gsdir / "bin" / "gswin64c.exe"
    if gs.exists():
        inc = ";".join(str(gsdir / s) for s in ("Resource/Init", "lib", "kanji", "Resource/Font", "iccprofiles"))
        subprocess.run([str(gs), "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r220", "-dTextAlphaBits=4",
                        "-dGraphicsAlphaBits=4", f"-I{inc}", f"-sOutputFile={FIGS / 'scenario.png'}",
                        str(FIGS / "scenario.pdf")], check=True)
    print("wrote", FIGS / "scenario.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
