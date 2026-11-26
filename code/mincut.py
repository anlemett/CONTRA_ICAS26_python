from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point, Polygon

_PLOT_COUNTER = 0


_KOBENHAVN_COLORS = {
    "KOBENHAVN CTA UA": "#ef9a9a",
    "KOBENHAVN CTA UC": "#90caf9",
    "KOBENHAVN CTA UV": "#a5d6a7",
    "KOBENHAVN UA": "#ef9a9a",
    "KOBENHAVN UC": "#90caf9",
    "KOBENHAVN UV": "#a5d6a7",
}


def _adjacent_style(name: str, index: int) -> tuple[str, float]:
    if name in _KOBENHAVN_COLORS:
        return _KOBENHAVN_COLORS[name], 0.45
    palette = plt.get_cmap("tab20")
    rgba = palette(index % 20)
    return rgba, 0.20


def spherical_to_eq_azimuth(lat: np.ndarray, lon: np.ndarray, lat_c: float, lon_c: float) -> tuple[np.ndarray, np.ndarray]:
    r_e = 6_371_000.0 * math.pi
    phi1 = np.deg2rad(lat_c)
    lam0 = np.deg2rad(lon_c)
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)

    cos_rho = np.sin(phi1) * np.sin(phi) + np.cos(phi1) * np.cos(phi) * np.cos(lam - lam0)
    cos_rho = np.clip(cos_rho, -1.0, 1.0)
    sin_rho = np.sqrt(np.maximum(1.0 - cos_rho**2, 0.0))
    rho = np.arccos(cos_rho)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(sin_rho == 0.0, 1.0, rho / sin_rho)

    y_a = k * np.cos(phi) * np.sin(lam - lam0)
    x_a = k * (np.cos(phi1) * np.sin(phi) - np.sin(phi1) * np.cos(phi) * np.cos(lam - lam0))

    x = (r_e / math.pi) * x_a
    y = (r_e / math.pi) * y_a
    mask = (lat == lat_c) & (lon == lon_c)
    x[mask] = 0.0
    y[mask] = 0.0
    return x, y


def _point_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        x = a
    else:
        t = float(np.dot(pt - a, ab) / denom)
        t = min(1.0, max(0.0, t))
        x = a + t * ab
    return float(np.linalg.norm(x - pt)), x


def _line_line_dist(v1: np.ndarray, v2: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    d1, x2_1 = _point_seg_dist(v1, w1, w2)
    d2, x2_2 = _point_seg_dist(v2, w1, w2)
    d3, x1_3 = _point_seg_dist(w1, v1, v2)
    d4, x1_4 = _point_seg_dist(w2, v1, v2)
    dvals = [d1, d2, d3, d4]
    idx = int(np.argmin(dvals))
    if idx == 0:
        return d1, v1, x2_1
    if idx == 1:
        return d2, v2, x2_2
    if idx == 2:
        return d3, x1_3, w1
    return d4, x1_4, w2


def boundary_to_boundary_distance(poly1: np.ndarray, poly2: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    d_best = float("inf")
    p1_best = poly1[0]
    p2_best = poly2[0]

    if len(poly1) == 1:
        for j in range(len(poly2) - 1):
            d, x = _point_seg_dist(poly1[0], poly2[j], poly2[j + 1])
            if d < d_best:
                d_best = d
                p1_best = poly1[0]
                p2_best = x
        return d_best, p1_best, p2_best

    if len(poly2) == 1:
        for i in range(len(poly1) - 1):
            d, x = _point_seg_dist(poly2[0], poly1[i], poly1[i + 1])
            if d < d_best:
                d_best = d
                p1_best = x
                p2_best = poly2[0]
        return d_best, p1_best, p2_best

    for i in range(len(poly1) - 1):
        for j in range(len(poly2) - 1):
            d, p1, p2 = _line_line_dist(poly1[i], poly1[i + 1], poly2[j], poly2[j + 1])
            if d < d_best:
                d_best = d
                p1_best = p1
                p2_best = p2
    return d_best, p1_best, p2_best


def _project_xy(lat: np.ndarray, lon: np.ndarray, lat_c: float, lon_c: float) -> tuple[np.ndarray, np.ndarray]:
    north, east = spherical_to_eq_azimuth(lat, lon, lat_c, lon_c)
    return east, north


def _project_polygon(poly: Polygon, lat_c: float, lon_c: float) -> np.ndarray:
    coords = np.asarray(poly.exterior.coords[:-1], dtype=float)
    x, y = _project_xy(coords[:, 1], coords[:, 0], lat_c, lon_c)
    return np.column_stack([x, y])


def omincut(sector_polygon: Polygon, t_edge: np.ndarray, b_edge: np.ndarray) -> float:
    c = sector_polygon.centroid
    tx, ty = _project_xy(t_edge[:, 1], t_edge[:, 0], c.y, c.x)
    bx, by = _project_xy(b_edge[:, 1], b_edge[:, 0], c.y, c.x)
    d, _, _ = boundary_to_boundary_distance(np.column_stack([bx, by]), np.column_stack([tx, ty]))
    return d


def _shortest_path(edges: list[tuple[int, int]], weights: list[float], source: int, target: int) -> tuple[list[int], float]:
    g = nx.Graph()
    for (u, v), w in zip(edges, weights):
        g.add_edge(u, v, weight=float(w))
    path = nx.shortest_path(g, source=source, target=target, weight="weight")
    length = float(nx.shortest_path_length(g, source=source, target=target, weight="weight"))
    return path, length


def _polyline_intersects(a: np.ndarray, b: np.ndarray) -> bool:
    if len(a) < 2 or len(b) < 2:
        return False
    return LineString(a).intersects(LineString(b))


def _prepare_graph(sector_polygon: Polygon, t_edge: np.ndarray, b_edge: np.ndarray, weather_polygons: list[Polygon], nowcast: bool):
    c = sector_polygon.centroid
    tx, ty = _project_xy(t_edge[:, 1], t_edge[:, 0], c.y, c.x)
    bx, by = _project_xy(b_edge[:, 1], b_edge[:, 0], c.y, c.x)
    t_xy = np.column_stack([tx, ty])
    b_xy = np.column_stack([bx, by])

    weather_xy: list[np.ndarray] = []
    for poly in weather_polygons:
        inter = sector_polygon.intersection(poly)
        if inter.is_empty:
            continue
        if inter.geom_type == "Polygon":
            weather_xy.append(_project_polygon(inter, c.y, c.x))
        elif inter.geom_type == "MultiPolygon":
            for g in inter.geoms:
                if g.area > 0:
                    weather_xy.append(_project_polygon(g, c.y, c.x))

    nw = len(weather_xy)
    ng = 2 + nw
    edges = [(i, j) for i in range(1, ng + 1) for j in range(i + 1, ng + 1)]
    weights = [0.0] * len(edges)

    d, _, _ = boundary_to_boundary_distance(b_xy, t_xy)
    weights[edges.index((1, ng))] = d

    for i in range(nw):
        wi = weather_xy[i]
        if not _polyline_intersects(t_xy, wi):
            d, _, _ = boundary_to_boundary_distance(t_xy, wi)
            if not nowcast:
                d = max(0.0, d - 25002.0)
            weights[edges.index((1, i + 2))] = d
        if not _polyline_intersects(b_xy, wi):
            d, _, _ = boundary_to_boundary_distance(b_xy, wi)
            if not nowcast:
                d = max(0.0, d - 25002.0)
            weights[edges.index((i + 2, ng))] = d

        for j in range(i + 1, nw):
            d, _, _ = boundary_to_boundary_distance(wi, weather_xy[j])
            if not nowcast:
                d = max(0.0, d - 50004.0)
            weights[edges.index((i + 2, j + 2))] = d

    return t_xy, b_xy, weather_xy, edges, weights, ng


def wmincut(sector_polygon: Polygon, t_edge: np.ndarray, b_edge: np.ndarray, weather_polygons: list[Polygon], nowcast: bool = False) -> tuple[list[int], float, np.ndarray, np.ndarray, list[np.ndarray], list[tuple[int, int]], list[float], int]:
    t_xy, b_xy, weather_xy, edges, weights, ng = _prepare_graph(sector_polygon, t_edge, b_edge, weather_polygons, nowcast)
    path, length = _shortest_path(edges, weights, 1, ng)
    return path, length, t_xy, b_xy, weather_xy, edges, weights, ng


def wmincut_wrapper(sector_polygon: Polygon, adjacent_sectors, t_edge: np.ndarray, b_edge: np.ndarray, cost_obstacles, flow_trajectories, h: float, t_index: int, time_label: str, plot_mincut: bool, plot_mincut_fl: int | None, plot_mincut_trajectories: bool, plot_contrail_dots: bool, plot_t_b_mincut: bool, plot_adj_sectors: bool, output_root: Path, nowcast: bool) -> float:
    cost_polygons = [w.polygon for w in cost_obstacles]
    path, length, t_xy, b_xy, weather_xy, edges, weights, ng = wmincut(sector_polygon, t_edge, b_edge, cost_polygons, nowcast=nowcast)

    do_plot = plot_mincut and (plot_mincut_fl is None or int(h) == int(plot_mincut_fl))
    if not do_plot:
        return length

    out_dir = output_root / time_label / f"FL{int(round(h))}"
    out_dir.mkdir(parents=True, exist_ok=True)
    global _PLOT_COUNTER
    _PLOT_COUNTER += 1
    base_name = f"mincut_{_PLOT_COUNTER:03d}"

    fig, ax = plt.subplots(figsize=(8, 8))
    c = sector_polygon.centroid
    sp = _project_polygon(sector_polygon, c.y, c.x)
    if plot_adj_sectors:
        for idx, (adj_name, adj_poly) in enumerate(adjacent_sectors):
            if adj_poly is None or adj_poly.is_empty:
                continue
            if adj_poly.geom_type == "Polygon":
                geoms = [adj_poly]
            elif adj_poly.geom_type == "MultiPolygon":
                geoms = [g for g in adj_poly.geoms if g.area > 0]
            else:
                geoms = []
            facecolor, alpha = _adjacent_style(adj_name, idx)
            for geom in geoms:
                adj_xy = _project_polygon(geom, c.y, c.x)
                if len(adj_xy) == 0:
                    continue
                adj_closed = np.vstack([adj_xy, adj_xy[0]])
                ax.fill(adj_closed[:, 0], adj_closed[:, 1], facecolor=facecolor, alpha=alpha, edgecolor="none", zorder=0)
                ax.plot(adj_closed[:, 0], adj_closed[:, 1], color="black", linewidth=1.2, zorder=1)

    sp_closed = np.vstack([sp, sp[0]])
    ax.fill(sp_closed[:, 0], sp_closed[:, 1], facecolor="#7fa6c6", alpha=0.35, edgecolor="none", zorder=1)
    ax.plot(sp_closed[:, 0], sp_closed[:, 1], color="black", linewidth=1.2, zorder=2)

    def plot_boundary(edge_xy: np.ndarray, color: str) -> None:
        if len(edge_xy) == 0:
            return
        if len(edge_xy) == 1:
            ax.scatter(
                edge_xy[:, 0],
                edge_xy[:, 1],
                s=110,
                c=color,
                edgecolors="black",
                linewidths=0.8,
                zorder=7,
            )
            return
        ax.plot(edge_xy[:, 0], edge_xy[:, 1], color=color, linewidth=2, zorder=7)

    if plot_t_b_mincut:
        plot_boundary(t_xy, "blue")
        plot_boundary(b_xy, "red")

    for w in weather_xy:
        ax.fill(
            w[:, 0],
            w[:, 1],
            facecolor="#c70039",
            edgecolor="#c70039",
            linewidth=1.0,
            alpha=0.22,
            zorder=4,
        )

    hot_points_xy: list[np.ndarray] = []
    c_sector = sector_polygon.centroid
    for obstacle in cost_obstacles:
        if len(obstacle.points) == 0:
            continue
        inside = [
            sector_polygon.intersects(Point(float(lon), float(lat)))
            for lon, lat in obstacle.points
        ]
        if not any(inside):
            continue
        pts = obstacle.points[np.array(inside, dtype=bool)]
        x_pts, y_pts = _project_xy(pts[:, 1], pts[:, 0], c_sector.y, c_sector.x)
        hot_points_xy.append(np.column_stack([x_pts, y_pts]))

    if plot_contrail_dots:
        for pts_xy in hot_points_xy:
            ax.scatter(
                pts_xy[:, 0],
                pts_xy[:, 1],
                s=12,
                c="#7a0019",
                edgecolors="white",
                linewidths=0.25,
                alpha=0.95,
                zorder=6,
            )

    if plot_mincut_trajectories:
        for traj in flow_trajectories:
            if len(traj) < 2:
                continue
            x_traj, y_traj = _project_xy(traj[:, 1], traj[:, 0], c_sector.y, c_sector.x)
            line, = ax.plot(
                x_traj,
                y_traj,
                color="#1b1f3b",
                linewidth=1.6,
                alpha=0.95,
                zorder=6,
                solid_capstyle="round",
            )
            line.set_path_effects([
                pe.Stroke(linewidth=5.2, foreground="#ffd54f", alpha=0.9),
                pe.Normal(),
            ])

    def node_poly(node_id: int) -> np.ndarray:
        if node_id == 1:
            return t_xy
        if node_id == ng:
            return b_xy
        return weather_xy[node_id - 2]

    if plot_t_b_mincut:
        for i in range(len(path) - 1):
            u = min(path[i], path[i + 1])
            v = max(path[i], path[i + 1])
            idx = edges.index((u, v))
            if weights[idx] == 0:
                continue
            _, p1, p2 = boundary_to_boundary_distance(node_poly(path[i]), node_poly(path[i + 1]))
            line, = ax.plot(
                [p1[0], p2[0]],
                [p1[1], p2[1]],
                linestyle="--",
                color="#ffb000",
                linewidth=2.6,
                zorder=8,
                solid_capstyle="round",
            )
            line.set_path_effects([pe.Stroke(linewidth=4.0, foreground="black"), pe.Normal()])
            ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], s=16, c="#ffb000", edgecolors="black", linewidths=0.6, zorder=9)

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.savefig(out_dir / f"{base_name}_map.png", dpi=400, bbox_inches="tight")
    plt.close(fig)

    g = nx.Graph()
    for (u, v), w in zip(edges, weights):
        g.add_edge(u, v, weight=round(float(w), 1))
    node_labels = {}
    next_label = 1
    for n in sorted(g.nodes()):
        if n == 1:
            node_labels[n] = "T"
        elif n == ng:
            node_labels[n] = "B"
        else:
            node_labels[n] = str(next_label)
            next_label += 1

    vertex_label_font_size = 22
    edge_weight_font_size = 16

    fig2, ax2 = plt.subplots(figsize=(8, 4.6))
    pos = nx.spring_layout(g, seed=7, k=1.25)
    # Stretch layout horizontally so dense graphs read better.
    for n in pos:
        pos[n] = np.array([1.35 * pos[n][0], pos[n][1]])
    path_edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)] if plot_t_b_mincut else []

    max_path_edge = None
    if path_edges:
        max_path_edge = max(path_edges, key=lambda e: g.get_edge_data(e[0], e[1])["weight"])

    # Draw graph without the max-path edge in the straight-edge layer.
    nx.draw_networkx_nodes(
        g,
        pos=pos,
        ax=ax2,
        node_size=600,
        node_color="white",
        edgecolors="black",
        linewidths=1.0,
    )
    nx.draw_networkx_labels(g, pos=pos, labels=node_labels, ax=ax2, font_size=vertex_label_font_size)
    base_edges = list(g.edges())
    if max_path_edge is not None:
        base_edges = [e for e in base_edges if not ({e[0], e[1]} == {max_path_edge[0], max_path_edge[1]})]
    if base_edges:
        nx.draw_networkx_edges(g, pos=pos, edgelist=base_edges, ax=ax2, edge_color="black", width=1.0)

    # Draw mincut edges as straight, except the largest one.
    straight_path_edges = [e for e in path_edges if e != max_path_edge]
    if straight_path_edges:
        nx.draw_networkx_edges(g, pos=pos, edgelist=straight_path_edges, edge_color="red", width=2.5, ax=ax2)

    # Place non-arc edge labels slightly off-edge (close to edge, not on it).
    graph_center = np.mean(np.array([pos[n] for n in g.nodes()]), axis=0)
    for u, v, dct in g.edges(data=True):
        if max_path_edge is not None and {u, v} == {max_path_edge[0], max_path_edge[1]}:
            continue
        p1 = np.array(pos[u], dtype=float)
        p2 = np.array(pos[v], dtype=float)
        mid = 0.5 * (p1 + p2)
        d = p2 - p1
        norm = np.linalg.norm(d)
        if norm > 0:
            normal = np.array([-d[1], d[0]]) / norm
        else:
            normal = np.array([0.0, 0.0])
        to_center = graph_center - mid
        sign = -1.0 if float(np.dot(normal, to_center)) > 0 else 1.0
        label_pos = mid + 0.045 * normal * sign
        ax2.text(label_pos[0], label_pos[1], str(dct["weight"]), fontsize=edge_weight_font_size, ha="center", va="center")

    if max_path_edge is not None and g.has_edge(*max_path_edge):
        u, v = max_path_edge
        p1 = np.array(pos[u], dtype=float)
        p2 = np.array(pos[v], dtype=float)
        mid = 0.5 * (p1 + p2)
        d = p2 - p1
        norm = np.linalg.norm(d)
        if norm > 0:
            normal = np.array([-d[1], d[0]]) / norm
        else:
            normal = np.array([0.0, 0.0])
        to_center = graph_center - mid
        rad_sign = 1.0 if float(np.dot(normal, to_center)) > 0 else -1.0
        arc_rad = 0.25 * rad_sign

        # Redraw the convex arc with geometry-driven sign.
        nx.draw_networkx_edges(
            g,
            pos=pos,
            edgelist=[max_path_edge],
            edge_color="red",
            width=2.8,
            ax=ax2,
            arrows=True,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={arc_rad}",
        )
        label_pos = mid - 0.5 * arc_rad * norm * normal
        wtxt = str(g.get_edge_data(u, v)["weight"])
        ax2.text(label_pos[0], label_pos[1], wtxt, fontsize=edge_weight_font_size, ha="center", va="center")

    ax2.set_axis_off()
    ax2.margins(x=0.06, y=0.04)
    fig2.savefig(out_dir / f"{base_name}_graph.png", dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig2)

    return length
