"""Render the notebook's Plotly Sankey, sunburst and geographic traces as PNGs."""

from collections import defaultdict
from functools import lru_cache
import json
import re

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import PathPatch, Rectangle, Wedge
from matplotlib.path import Path
import numpy as np
from shapely.geometry import Polygon


def plain(text):
    return re.sub(r"<[^>]+>", "", str(text or ""))


def sankey(ax, trace):
    labels = list(trace.node.label)
    links = list(zip(trace.link.source, trace.link.target, trace.link.value, strict=True))
    sources, targets = defaultdict(float), defaultdict(float)
    levels = [0] * len(labels)
    for source, target, value in links:
        sources[source] += value
        targets[target] += value
    for _ in labels:
        for source, target, _ in links:
            levels[target] = max(levels[target], levels[source] + 1)
    stages = defaultdict(list)
    for node, level in enumerate(levels):
        stages[level].append(node)
    colors = colormaps["tab20"]
    width = .025
    x = {i: .045 + .91 * levels[i] / max(1, max(levels)) for i in range(len(labels))}
    gap = min(.019, .22 / max(map(len, stages.values())))
    sizes = {i: max(sources[i], targets[i]) for i in range(len(labels))}
    scale = min((.80 - gap * (len(nodes) - 1)) / max(1, sum(sizes[i] for i in nodes))
                for nodes in stages.values())
    y = {}
    for nodes in stages.values():
        top = (.99 + sum(sizes[i] * scale for i in nodes) + gap * (len(nodes) - 1)) / 2
        for i in nodes:
            h = sizes[i] * scale
            y[i] = top - h
            color = colors(i % 20)
            ax.add_patch(Rectangle((x[i] - width/2, y[i]), width, h, color=color, zorder=2))
            left = levels[i] == max(levels)
            ax.text(x[i] + (-.018 if left else .018), y[i] + h/2, plain(labels[i]),
                    va="center", ha="right" if left else "left", fontsize=8, zorder=3,
                    bbox={"facecolor":"white", "alpha":.8, "edgecolor":"none", "pad":.7})
            top = y[i] - gap
    out_used, in_used = defaultdict(float), defaultdict(float)
    for source, target, value in links:
        h = value * scale
        a, b = y[source] + out_used[source], y[target] + in_used[target]
        u, v = x[source] + width/2, x[target] - width/2
        mid = (u + v)/2
        vertices = [(u,a), (mid,a), (mid,b), (v,b), (v,b+h),
                    (mid,b+h), (mid,a+h), (u,a+h), (u,a)]
        codes = [Path.MOVETO, *([Path.CURVE4]*3), Path.LINETO, *([Path.CURVE4]*3), Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(vertices, codes), color=colors(source % 20), alpha=.34, lw=0))
        out_used[source] += h
        in_used[target] += h
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")


def sunburst(ax, trace):
    records = defaultdict(list)
    for ident, parent, label, value in zip(trace.ids, trace.parents, trace.labels, trace.values, strict=True):
        records[parent].append((ident, label, value))
    colors = colormaps["tab20"]

    def ring(parent, start, end, level, color_index=0):
        nodes = records[parent]
        n = sum(value for _, _, value in nodes)
        if not n:
            return
        span = end - start
        for i, (ident, label, value) in enumerate(nodes):
            theta = span * value / n
            color = colors((i + color_index) % 20)
            ax.add_patch(Wedge((0, 0), level, start, start+theta, width=.96,
                               edgecolor="white", facecolor=color, linewidth=.8))
            if theta >= 18:
                angle = np.deg2rad(start + theta/2)
                r = level - .49
                ax.text(r*np.cos(angle), r*np.sin(angle), "\n".join(plain(label).split(" ", 1)),
                        ha="center", va="center", fontsize=7)
            ring(ident, start, start+theta, level+1, color_index+i+2)
            start += theta

    ring("", 0, 360, 1)
    radius = max(str(ident).count("/") + 1 for ident in trace.ids) + .04
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal")
    ax.axis("off")


@lru_cache(maxsize=1)
def world_polygons(topology_path):
    topo = json.loads(topology_path.read_bytes())
    scale = np.array(topo["transform"]["scale"])
    translate = np.array(topo["transform"]["translate"])
    arcs = [np.cumsum(arc, axis=0)*scale + translate for arc in topo["arcs"]]

    def coordinates(indices):
        joined = [(arcs[i] if i >= 0 else arcs[~i][::-1]) for i in indices]
        return np.concatenate([*map(lambda a: a[:-1], joined[:-1]), joined[-1]])

    regions = []
    for entry in topo["objects"]["countries"]["geometries"]:
        parts = entry["arcs"] if entry["type"] == "MultiPolygon" else [entry["arcs"]]
        for rings in parts:
            if not rings or not rings[0]:
                continue
            poly = Polygon(coordinates(rings[0]), [coordinates(ring) for ring in rings[1:]])
            if not poly.is_empty and poly.is_valid:
                regions.append((entry.get("id"), poly))
    return regions


def geographic(fig, figure, topology_path):
    geo = figure.layout.geo
    projection = (
        ccrs.Orthographic(central_longitude=12, central_latitude=20)
        if geo.projection.type == "orthographic" else ccrs.PlateCarree()
    )
    ax = fig.add_subplot(projection=projection)
    ax.set_global()
    ax.set_facecolor("#f8fafc")
    ax.spines["geo"].set_visible(False)
    data = figure.data
    choropleth = next((trace for trace in data if trace.type == "choropleth"), None)
    colors = {}
    if choropleth is not None:
        values = dict(zip(choropleth.locations, choropleth.z, strict=True))
        color_map = colormaps["PuBuGn"] if str(figure.layout.title.text).lower().find("applicant") >= 0 else colormaps["YlOrRd"]
        norm = Normalize(0, max(values.values(), default=1))
        colors = {country: color_map(norm(val)) for country, val in values.items()}
        fig.colorbar(ScalarMappable(norm=norm, cmap=color_map), ax=ax, shrink=.72, pad=.02, label="Submissions")
    for iso, poly in world_polygons(topology_path):
        ax.add_geometries([poly], crs=ccrs.PlateCarree(), facecolor=colors.get(iso, "#dfe6ed"),
                          edgecolor="white", linewidth=.32, zorder=0)
    for trace in data:
        if trace.type != "scattergeo":
            continue
        if trace.mode == "lines":
            ax.plot(trace.lon, trace.lat, transform=ccrs.Geodetic(), color="#286a9e",
                    alpha=.35, linewidth=trace.line.width or 1, zorder=2)
        elif trace.mode == "markers":
            markers = np.asarray(trace.marker.size or 8)
            ax.scatter(trace.lon, trace.lat, transform=ccrs.PlateCarree(), color="#b52031",
                       s=markers**2/2, edgecolors="white", linewidths=.55, alpha=.8, zorder=3)
    return ax


def write_static(figure, path, topology_path, width=1200, height=700, scale=1):
    fig = plt.figure(figsize=(width/125, height/125), layout="constrained")
    trace = figure.data[0]
    if trace.type == "sankey":
        sankey(fig.add_subplot(), trace)
    elif trace.type == "sunburst":
        sunburst(fig.add_subplot(), trace)
    elif trace.type in ("choropleth", "scattergeo"):
        geographic(fig, figure, topology_path)
    else:
        raise ValueError(f"Unsupported static figure: {trace.type}")
    fig.suptitle(plain(figure.layout.title.text), fontsize=14, weight="bold")
    fig.savefig(path, dpi=125*scale, facecolor="white")
    plt.close(fig)
