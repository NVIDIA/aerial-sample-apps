#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive HTML report of the mutual-impedance sliding curves.

Runs `geometry_tests mutual_impedance_reference_tests --json`, which sweeps one
element away from another and records the mutual impedance at every separation,
then renders every case as an interactive Plotly figure in one self-contained
HTML file. Plotly is inlined, so the file needs no network and no sibling
assets.

Per case: Re(Z) and Im(Z) against the slide, reference against the solver, plus
the relative or absolute error against its tolerance. Points the solver refuses
as unphysical (overlapping wires) appear as gaps, not as zeros.

Run:
    python3 tools/generate_sliding_report.py
    python3 tools/generate_sliding_report.py --serve --port 28007
"""
import argparse
import json
import logging
import pathlib
import subprocess
import sys
import tempfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BUILD = REPO_ROOT / "build"
DEFAULT_OUT = (REPO_ROOT / "documentation" / "verification" / "reports"
               / "mutual_impedance_sliding")
PLOTLY_ASSET = (REPO_ROOT / "documentation" / "verification" / "reports"
                 / "debug_mutual_impedance_sliding" / "assets" / "plotly.min.js")

# NVIDIA green, the palette this report uses.
GREEN = "#76b900"
GREEN_DARK = "#3d6200"
GREEN_DARKER = "#2b4700"
MUTED = "#55701c"
BORDER = "#c3e0a8"
INK = "#20340a"
DANGER = "#b42318"
GRID = "#dcebc8"

TOTAL_STEPS = 4


def step(index, title):
    logging.info("--- Step %d/%d  %s %s", index, TOTAL_STEPS, title,
                 "-" * max(3, 44 - len(title)))


def field(name, value):
    logging.info("      %-14s %s", name, value)


def export_curves(build_dir):
    """Run the sweep gate and return its JSON."""
    executable = build_dir / "geometry_tests"
    if not executable.exists():
        raise SystemExit(f"missing {executable}; build it with "
                         f"`cmake --build {build_dir} --target geometry_tests`")
    with tempfile.TemporaryDirectory(prefix="asim-mc-sliding-") as tmp:
        raw = pathlib.Path(tmp) / "curves.json"
        subprocess.run([str(executable), "mutual_impedance_reference_tests",
                        "--json", str(raw)],
                       cwd=REPO_ROOT, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.loads(raw.read_text(encoding="utf-8"))


def plotly_source():
    """The vendored Plotly bundle, so the report works offline."""
    if not PLOTLY_ASSET.exists():
        raise SystemExit(f"missing vendored Plotly bundle at {PLOTLY_ASSET}")
    return PLOTLY_ASSET.read_text(encoding="utf-8")


def series(points, source, part):
    """One trace's y values, with gaps where the point was not evaluated."""
    out = []
    for point in points:
        value = point.get(source)
        out.append(None if value is None else value[part])
    return out


def case_figure(index, test):
    """Re(Z) and Im(Z) against the slide, reference against solver."""
    points = test["points"]
    x = [p["slide_lambda"] for p in points]
    checked = test.get("closed_form_checked")

    traces = []
    for axis, part in (("", "re"), ("2", "im")):
        traces.append({
            "x": x, "y": series(points, "reference", part),
            "name": "reference", "legendgroup": "reference",
            "showlegend": axis == "",
            "mode": "lines", "line": {"color": GREEN_DARKER, "width": 3},
            "xaxis": f"x{axis}", "yaxis": f"y{axis}",
        })
        traces.append({
            "x": x, "y": series(points, "mom", part),
            "name": "MoM solver", "legendgroup": "mom",
            "showlegend": axis == "",
            "mode": "markers", "marker": {"color": GREEN, "size": 6},
            "xaxis": f"x{axis}", "yaxis": f"y{axis}",
        })
        if checked:
            traces.append({
                "x": x, "y": series(points, "closed_form", part),
                "name": "closed form", "legendgroup": "closed",
                "showlegend": axis == "",
                "mode": "lines",
                "line": {"color": MUTED, "width": 1.5, "dash": "dot"},
                "xaxis": f"x{axis}", "yaxis": f"y{axis}",
            })

    axis_common = {"gridcolor": GRID, "zerolinecolor": BORDER,
                   "showgrid": True, "linecolor": BORDER, "mirror": True,
                   "ticks": "outside"}
    layout = {
        "title": {"text": f"P{index}. {test['id']} {test['name']} "
                          f"&mdash; mutual impedance vs separation"},
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": dict(axis_common, title={"text": "slide (wavelengths)"},
                      domain=[0.0, 0.46]),
        "yaxis": dict(axis_common, title={"text": "Re(Z) (ohm)"}),
        "xaxis2": dict(axis_common, title={"text": "slide (wavelengths)"},
                       domain=[0.54, 1.0]),
        "yaxis2": dict(axis_common, title={"text": "Im(Z) (ohm)"}),
        "legend": {"orientation": "h", "y": -0.22},
        "margin": {"l": 70, "r": 20, "t": 60, "b": 70},
        "height": 420,
        "paper_bgcolor": "#ffffff", "plot_bgcolor": "#ffffff",
        "font": {"color": INK},
        "hovermode": "x unified",
    }
    return traces, layout


def error_figure(index, test):
    """Error against the case tolerance, on a log axis."""
    points = test["points"]
    x = [p["slide_lambda"] for p in points]
    metric = next((p["error_metric"] for p in points
                   if p.get("error_metric")), "relative")
    traces = [{
        "x": x, "y": [p.get("mom_error") for p in points],
        "name": "MoM error", "mode": "lines+markers",
        "line": {"color": GREEN, "width": 2}, "marker": {"size": 5},
    }]
    if test.get("closed_form_checked"):
        traces.append({
            "x": x, "y": [p.get("closed_form_error") for p in points],
            "name": "closed-form error", "mode": "lines",
            "line": {"color": MUTED, "width": 1.5, "dash": "dot"},
        })
    traces.append({
        "x": x, "y": [p.get("tolerance_usage_percent") for p in points],
        "name": "tolerance used (%)", "mode": "lines",
        "line": {"color": DANGER, "width": 1.5, "dash": "dash"},
        "yaxis": "y2",
    })
    axis_common = {"gridcolor": GRID, "zerolinecolor": BORDER,
                   "showgrid": True, "linecolor": BORDER, "mirror": True,
                   "ticks": "outside"}
    layout = {
        "title": {"text": f"P{index}. {test['id']} &mdash; error vs tolerance "
                          f"({metric})"},
        "xaxis": dict(axis_common, title={"text": "slide (wavelengths)"}),
        "yaxis": dict(axis_common, title={"text": f"{metric} error"},
                      type="log"),
        "yaxis2": {"title": {"text": "tolerance used (%)"},
                   "overlaying": "y", "side": "right", "showgrid": False,
                   "rangemode": "tozero", "linecolor": BORDER,
                   "ticks": "outside"},
        "legend": {"orientation": "h", "y": -0.25},
        "margin": {"l": 70, "r": 70, "t": 60, "b": 70},
        "height": 340,
        "paper_bgcolor": "#ffffff", "plot_bgcolor": "#ffffff",
        "font": {"color": INK},
        "hovermode": "x unified",
    }
    return traces, layout


def summary_figure(index, tests):
    """Worst tolerance usage per case: how close each ran to failing."""
    ids = [t["id"] for t in tests]
    worst = []
    for test in tests:
        usage = [p.get("tolerance_usage_percent") for p in test["points"]
                 if p.get("tolerance_usage_percent") is not None]
        worst.append(max(usage) if usage else 0.0)
    axis_common = {"gridcolor": GRID, "zerolinecolor": BORDER,
                   "showgrid": True, "linecolor": BORDER, "mirror": True,
                   "ticks": "outside"}
    traces = [{
        "x": ids, "y": worst, "type": "bar", "name": "worst tolerance used",
        "marker": {"color": [DANGER if w >= 100 else GREEN for w in worst]},
        "hovertemplate": "%{x}: %{y:.2f}%% of tolerance<extra></extra>",
    }]
    layout = {
        "title": {"text": f"P{index}. Worst tolerance usage per case "
                          f"(100% = failure)"},
        "xaxis": dict(axis_common, title={"text": "case"}),
        "yaxis": dict(axis_common, title={"text": "tolerance used (%)"},
                      rangemode="tozero"),
        "margin": {"l": 70, "r": 20, "t": 60, "b": 60},
        "height": 360,
        "paper_bgcolor": "#ffffff", "plot_bgcolor": "#ffffff",
        "font": {"color": INK}, "showlegend": False,
    }
    return traces, layout


def geometry_row(test):
    geometry = test.get("geometry") or {}
    parts = [f"roll {test['first_pol_angle_deg']:g}&deg; / "
             f"{test['second_pol_angle_deg']:g}&deg;",
             f"&Delta;&alpha; {test['delta_alpha_deg']:g}&deg;",
             f"reference: {test['reference_kind']}"]
    for key in ("layout", "sweep_axis"):
        if key in geometry:
            parts.append(f"{key.replace('_', ' ')}: {geometry[key]}")
    evaluated = sum(1 for p in test["points"] if not p.get("skipped"))
    parts.append(f"{evaluated}/{len(test['points'])} points evaluated")
    return " &middot; ".join(parts)


CSS = f"""
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #fff; color: {INK};
       font-family: Bahnschrift, "Arial Narrow", "Segoe UI", sans-serif; }}
main {{ max-width: 1200px; margin: 0 auto; padding: 32px 24px 72px; }}
header {{ margin-bottom: 24px; padding-bottom: 18px;
          border-bottom: 2px solid {GREEN}; }}
h1 {{ margin: 8px 0; color: {GREEN_DARK}; font-size: clamp(1.8rem, 4vw, 3rem);
      line-height: 1.05; }}
h2 {{ color: {GREEN_DARKER}; margin-top: 40px; }}
p.lead {{ max-width: 820px; font-size: 1.05rem; color: {MUTED}; }}
nav {{ position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap;
       gap: 8px; margin: 0 0 24px; padding: 12px; border: 1px solid {BORDER};
       border-left: 4px solid {GREEN}; background: rgba(255,255,255,.96); }}
nav a {{ color: {GREEN_DARK}; text-decoration: none; font-weight: 700;
         font-size: .85rem; padding: 2px 6px; border: 1px solid {BORDER}; }}
nav a:hover {{ background: {GREEN}; color: #fff; }}
.meta {{ font-size: .9rem; color: {MUTED}; margin: 4px 0 0; }}
.badge {{ display: inline-block; padding: 3px 8px; font-size: .72rem;
          font-weight: 800; letter-spacing: .07em; border: 1px solid; }}
.pass {{ color: {GREEN_DARK}; border-color: {GREEN}; background: #eef5e2; }}
.fail {{ color: {DANGER}; border-color: {DANGER}; background: #fef3f2; }}
section {{ margin-bottom: 8px; padding-top: 8px; }}
.plot {{ border: 1px solid {BORDER}; margin: 12px 0 28px; }}
"""


def build_html(raw, plotly_js):
    tests = raw["tests"]
    metadata = raw.get("metadata", {})
    figures = []          # (div_id, traces, layout)

    figures.append(("plot-summary", *summary_figure(0, tests)))

    nav = "".join(f'<a href="#{t["id"].lower()}">{t["id"]}</a>' for t in tests)
    body = []
    number = 1
    for test in tests:
        passed = test.get("passed")
        badge = ("pass", "PASS") if passed else ("fail", "FAIL")
        curve_id = f'plot-{test["id"].lower()}-curve'
        err_id = f'plot-{test["id"].lower()}-error'
        figures.append((curve_id, *case_figure(number, test)))
        figures.append((err_id, *error_figure(number + 1, test)))
        body.append(f"""
<section id="{test['id'].lower()}">
  <h2>{test['id']} &middot; {test['name']}
      <span class="badge {badge[0]}">{badge[1]}</span></h2>
  <p class="meta">{geometry_row(test)}</p>
  <div class="plot" id="{curve_id}"></div>
  <div class="plot" id="{err_id}"></div>
</section>""")
        number += 2

    scripts = "\n".join(
        f"Plotly.newPlot({json.dumps(div)}, {json.dumps(traces)}, "
        f"{json.dumps(layout)}, {{responsive: true, displaylogo: false}});"
        for div, traces, layout in figures)

    failing = [t["id"] for t in tests if not t.get("passed")]
    status = (f'<span class="badge fail">{len(failing)} FAILING: '
              f'{", ".join(failing)}</span>' if failing
              else f'<span class="badge pass">ALL {len(tests)} CASES PASS</span>')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>asim_mc mutual-impedance sliding curves</title>
<style>{CSS}</style>
<script>{plotly_js}</script>
</head>
<body>
<main>
<header>
  <h1>Mutual impedance vs separation</h1>
  <p class="lead">Every sliding case in
  <code>tests/geometry_tests.cpp</code>: one element slides away from another
  and the mutual impedance is compared against its reference at each
  separation. Gaps are separations the solver refuses as unphysical, where the
  wires would overlap.</p>
  <p>{status}</p>
  <p class="meta">{len(tests)} cases &middot;
  {sum(len(t['points']) for t in tests)} sweep points &middot;
  {" &middot; ".join(f"{k}: {v}" for k, v in metadata.items())}</p>
</header>
<nav><a href="#summary">Summary</a>{nav}</nav>
<section id="summary">
  <h2>Summary</h2>
  <div class="plot" id="plot-summary"></div>
</section>
{"".join(body)}
</main>
<script>
{scripts}
</script>
</body>
</html>
"""


def serve(directory, bind, port):
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    httpd = ThreadingHTTPServer((bind, port), handler)
    field("serving", f"http://{bind}:{port}/index.html")
    httpd.serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", type=pathlib.Path, default=DEFAULT_BUILD,
                    help="build holding geometry_tests (default: %(default)s)")
    ap.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUT,
                    help="directory for index.html (default: %(default)s)")
    ap.add_argument("--input-json", type=pathlib.Path,
                    help="use an existing exporter JSON instead of running the "
                         "test")
    ap.add_argument("--serve", action="store_true",
                    help="serve the report over HTTP after writing it")
    ap.add_argument("--bind", default="127.0.0.1", help="HTTP bind address")
    ap.add_argument("--port", type=int, default=28007, help="HTTP port")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="log the per-step detail as well as the stages")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(message)s")

    step(1, "Collect sweep data")
    if args.input_json:
        field("source", args.input_json)
        raw = json.loads(args.input_json.read_text(encoding="utf-8"))
    else:
        field("source", f"{args.build_dir / 'geometry_tests'} "
                        f"mutual_impedance_reference_tests --json")
        raw = export_curves(args.build_dir.resolve())
    tests = raw["tests"]
    field("cases", f"{len(tests)}: {', '.join(t['id'] for t in tests)}")
    field("points", sum(len(t["points"]) for t in tests))
    failing = [t["id"] for t in tests if not t.get("passed")]
    logging.log(logging.ERROR if failing else logging.INFO, "      [%s] %s",
                "FAIL" if failing else "PASS",
                f"{len(failing)} failing cases: {', '.join(failing)}"
                if failing else f"all {len(tests)} cases pass")

    step(2, "Inline Plotly")
    plotly_js = plotly_source()
    field("bundle", f"{len(plotly_js) / 1024 / 1024:.1f} MiB, vendored from "
                    f"the dev branch")

    step(3, "Render HTML")
    html = build_html(raw, plotly_js)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    field("figures", f"{1 + 2 * len(tests)} interactive plots")
    field("path", out_path.relative_to(REPO_ROOT))
    field("size", f"{out_path.stat().st_size / 1024 / 1024:.1f} MiB, "
                  f"self-contained")

    step(4, "Serve")
    if not args.serve:
        field("skipped", "pass --serve to host it over HTTP")
        return 0
    serve(args.output_dir, args.bind, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
