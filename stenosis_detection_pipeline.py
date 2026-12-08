import gc
import base64
import json
import os
import psutil
import nibabel as nib
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt

from skimage.morphology import binary_closing, ball, skeletonize
from scipy.ndimage import (
    binary_fill_holes, 
    label, map_coordinates, 
    binary_dilation, 
    binary_erosion,
    generate_binary_structure,
    affine_transform
)
import kimimaro as km

import networkx as nx
from itertools import product
from scipy.spatial import cKDTree

from scipy.interpolate import splprep, splev, interp1d
from scipy.signal import savgol_filter, find_peaks
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.interpolate import PchipInterpolator

import argparse

import skeletor
import trimesh
from skimage.measure import marching_cubes

import time


TERMINAL_RAO_LAO_DEG = 0.0
TERMINAL_CRA_CAU_DEG = 50.0

N_SEGMENTS = 4
FIXED_OBLIQUE_RAO_LAO_DEGS = [60.0, 60.0, 45.0, 45.0]
FIXED_OBLIQUE_CRA_CAU_DEGS = [0.0, 15.0, -15.0, -15.0]
EMPTY_IMAGE_DATA_URI = (
    'data:image/png;base64,'
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
)


def image_file_to_data_uri(image_path):
    """Embed generated PNGs so dashboards work when opened via file://."""
    with open(image_path, 'rb') as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode('ascii')
    return f'data:image/png;base64,{encoded_image}'

from functools import wraps
from time import perf_counter

def time_function(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            duration = perf_counter() - start
            print(f"{func.__name__} took {duration:.3f} seconds")

    return wrapper

# 1. Load CT and mask, apply windowing, and skeletonize
def apply_window(image, level, width):
    lower = level - width / 2
    upper = level + width / 2
    windowed = np.clip(image, lower, upper)
    # Normalized to [0, 1]
    windowed = (windowed - lower) / (upper - lower)
    return windowed

def cardiac_view_angles(rao_lao='RAO', rao_lao_deg=0.0,
                        cra_cau='CRA', cra_cau_deg=0.0):
    lateral_view = str(rao_lao).upper()
    cranial_view = str(cra_cau).upper()
    if lateral_view not in {'RAO', 'LAO'}:
        raise ValueError("rao_lao must be 'RAO' or 'LAO'")
    if cranial_view not in {'CRA', 'CAU'}:
        raise ValueError("cra_cau must be 'CRA' or 'CAU'")

    lateral_deg = abs(float(rao_lao_deg)) * (1.0 if lateral_view == 'RAO' else -1.0)
    cranial_deg = abs(float(cra_cau_deg)) * (1.0 if cranial_view == 'CRA' else -1.0)
    return {
        'rao_lao': lateral_view,
        'rao_lao_deg': lateral_deg,
        'cra_cau': cranial_view,
        'cra_cau_deg': cranial_deg,
    }


def signed_angles_to_cardiac_view(rao_lao_deg=0.0, cra_cau_deg=0.0):
    """Convert signed rotations back to named RAO/LAO and CRA/CAU views."""
    lateral_deg = float(rao_lao_deg)
    cranial_deg = float(cra_cau_deg)
    return {
        'rao_lao': 'RAO' if lateral_deg >= 0.0 else 'LAO',
        'rao_lao_deg': abs(lateral_deg),
        'cra_cau': 'CRA' if cranial_deg >= 0.0 else 'CAU',
        'cra_cau_deg': abs(cranial_deg),
    }

def cardiac_projection_matrix(rao_lao='RAO', rao_lao_deg=0.0,
                              cra_cau='CRA', cra_cau_deg=0.0):
    """Return the world-frame rotation for a fixed cardiac projection."""
    angles = cardiac_view_angles(rao_lao, rao_lao_deg, cra_cau, cra_cau_deg)
    lateral = np.deg2rad(angles['rao_lao_deg'])
    cranial = np.deg2rad(angles['cra_cau_deg'])
    cos_lateral, sin_lateral = np.cos(lateral), np.sin(lateral)
    cos_cranial, sin_cranial = np.cos(cranial), np.sin(cranial)
    rotation_y = np.array([
        [cos_lateral, 0.0, sin_lateral],
        [0.0, 1.0, 0.0],
        [-sin_lateral, 0.0, cos_lateral],
    ])
    rotation_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_cranial, -sin_cranial],
        [0.0, sin_cranial, cos_cranial],
    ])
    return rotation_x @ rotation_y


def rotation_to_cardiac_view(rotation):
    """Approximate RAO/LAO and CRA/CAU labels from a projection rotation."""
    view_direction = np.asarray(rotation, dtype=float).T @ np.array([0.0, 0.0, 1.0])
    lateral_deg = np.rad2deg(np.arctan2(-view_direction[0], view_direction[2]))
    cranial_deg = np.rad2deg(np.arctan2(
        view_direction[1],
        np.hypot(view_direction[0], view_direction[2]),
    ))
    return signed_angles_to_cardiac_view(lateral_deg, cranial_deg)


STENOSIS_LEVELS = [
    {
        'key': 'minimal',
        'label': 'Minimal (<25%)',
        'low': 0.0,
        'high': 25.0,
        'line_color': '#2ca02c',
        'fill_color': 'rgba(44,160,44,0.24)',
    },
    {
        'key': 'mild',
        'label': 'Mild (25%-49%)',
        'low': 25.0,
        'high': 50.0,
        'line_color': '#f1c40f',
        'fill_color': 'rgba(241,196,15,0.24)',
    },
    {
        'key': 'moderate',
        'label': 'Moderate (50%-69%)',
        'low': 50.0,
        'high': 70.0,
        'line_color': '#ff8c00',
        'fill_color': 'rgba(255,140,0,0.24)',
    },
    {
        'key': 'severe',
        'label': 'Severe (70%-99%)',
        'low': 70.0,
        'high': 100.0,
        'line_color': '#d62728',
        'fill_color': 'rgba(214,39,40,0.28)',
    },
]


def classify_stenosis_levels(percent_stenosis):
    p = np.asarray(percent_stenosis, dtype=np.float64)
    return {
        'minimal': p < 25.0,
        'mild': (p >= 25.0) & (p < 50.0),
        'moderate': (p >= 50.0) & (p < 70.0),
        'severe': p >= 70.0,
    }


def add_stenosis_boundary_traces(fig, x_axis, s_top_mm, s_bot_mm, stenosis_level_masks, row, col, showlegend=False):
    for level in STENOSIS_LEVELS:
        key = level['key']
        mask = np.asarray(stenosis_level_masks[key], dtype=bool)
        has_points = bool(np.any(mask))
        legend_label = f"{level['label']} boundary"

        fig.add_trace(
            go.Scatter(
                x=x_axis[mask] if has_points else [None],
                y=s_top_mm[mask] if has_points else [None],
                mode='lines',
                line=dict(color=level['line_color'], width=2.3),
                name=legend_label,
                showlegend=showlegend,
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=x_axis[mask] if has_points else [None],
                y=s_bot_mm[mask] if has_points else [None],
                mode='lines',
                line=dict(color=level['line_color'], width=2.3),
                showlegend=False,
            ),
            row=row,
            col=col,
        )


@time_function
def kimimaro_skeletonize(seg):
    print("Start kimimaro (TEASAR) skeletonization", flush=True)
    skeleton = km.skeletonize(seg.astype(np.uint8), 
                teasar_params={
                    "scale": 1.5, 
                    "const": 10, #300,
                    "pdrf_scale": 100000,
                    "pdrf_exponent": 8,
                    "soma_acceptance_threshold": 3500,
                    "soma_detection_threshold": 750,
                    "soma_invalidation_const": 300,
                    "soma_invalidation_scale": 2
                },
                dust_threshold=50, #1000, 
                fill_holes=False, # Already filled in the preprocessing step
                parallel=5)
    return skeleton

def skeleton_to_volume(skeletons, shape):
    """Convert kimimaro skeleton dict to a binary volume."""
    volume = np.zeros(shape, dtype=bool)
    
    coords = np.round(skeleton.vertices).astype(int)
    for z, y, x in coords:
        if 0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]:
            volume[z, y, x] = True
    return volume

def skeletor_skeletonize(seg, method="wavefront"):
    print("skeletor_skeletonize", flush=True)
    
    start_time = time.time()
    verts, faces, normals, values = marching_cubes(seg, level=0.5)
    print("marching_cubes done in {:.2f} seconds".format(time.time() - start_time), flush=True)
    
    start_time = time.time()
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    print("Trimesh done in {:.2f} seconds".format(time.time() - start_time), flush=True)
    
    start_time = time.time()
    fixed = skeletor.pre.fix_mesh(mesh, remove_disconnected=5, inplace=False)
    print("Mesh fixing done in {:.2f} seconds".format(time.time() - start_time), flush=True)

    start_time = time.time()
    if method == "wavefront":
        skeleton = skeletor.skeletonize.by_wavefront(fixed, waves=1, step_size=1)
    elif method == "vertex_cluster":
        skeleton = skeletor.skeletonize.by_vertex_clusters(fixed, sampling_dist=0.01)
    elif method == "teasar":
        skeleton = skeletor.skeletonize.by_teasar(fixed, inv_dist=1)
    elif method == "edge_collapse":
        skeleton = skeletor.skeletonize.by_edge_collapse(fixed)
    elif method == "tangent_ball":
        skeleton = skeletor.skeletonize.by_tangent_ball(fixed)
    print("Skeletonization done in {:.2f} seconds".format(time.time() - start_time), flush=True)
    
    return skeleton # <Skeleton(vertices=(N, 3), edges=(M, 2), method=wavefront)>

# 2. Build graph from skeleton
def build_graph(skeleton):
    G = nx.Graph()

    skeleton_voxels = np.argwhere(skeleton > 0)
    voxel_set = set(map(tuple, skeleton_voxels)) # transform to set of tuples for fast lookup

    # Define 26-connectivity offsets
    offsets = list(product([-1, 0, 1], repeat=3))
    offsets.remove((0, 0, 0)) # remove the center voxel

    # Build edges
    for voxel in skeleton_voxels:
        voxel_tuple = tuple(voxel)
        for offset in offsets:
            neighbor = tuple(voxel + offset)
            if neighbor in voxel_set:
                G.add_edge(voxel_tuple, neighbor)
    return G

def build_graph_from_dict_skeleton(skeleton):
    G = nx.Graph()
    for edge in skeleton.edges:
        v1 = tuple(skeleton.vertices[edge[0]])
        v2 = tuple(skeleton.vertices[edge[1]])
        G.add_edge(v1, v2)
    return G

def build_graph_from_vertices_and_edges(vertices, edges):
    G = nx.Graph()
    for edge in edges:
        v1 = tuple(vertices[edge[0]])
        v2 = tuple(vertices[edge[1]])
        G.add_edge(v1, v2)
    return G

def remove_small_cycles(G, max_cycle_size=3):
    cycles = nx.cycle_basis(G)
    removed = 0

    for cycle in cycles:
        if len(cycle) > max_cycle_size:
            continue

        edges = [(cycle[i], cycle[(i+1)%len(cycle)]) for i in range(len(cycle))]
        lengths = [np.linalg.norm(np.array(u)-np.array(v)) for u,v in edges]
        edge_to_remove = edges[np.argmin(lengths)]

        if G.has_edge(*edge_to_remove):
            G.remove_edge(*edge_to_remove)
            removed += 1

    print(f"Removed {removed} small cycles")

    return G

def count_long_branches(bif_pt, G, min_branch_len=10):
    neighbor_paths = []
    for neighbor in G.neighbors(bif_pt):
        path = [bif_pt, neighbor]
        prev, curr = bif_pt, neighbor
        # Count the path length from one bif_pt to another
        while G.degree[curr] == 2:
            next_nodes = list(G.neighbors(curr))
            next_node = next_nodes[0] if next_nodes[0] != prev else next_nodes[1]
            path.append(next_node)
            prev, curr = curr, next_node
        neighbor_paths.append(path)
    return sum(len(p) >= min_branch_len for p in neighbor_paths)
# For clustered bifurcations, choose one representative with 
# longest outreach branch length as the cluster center
def deduplicate_bifurcations(bif_pts_voxels, G, min_branch_len=10, proximity=1.5):
    if len(bif_pts_voxels) == 0:
        return []
    
    bif_pts_voxels = np.array(bif_pts_voxels)
    tree = cKDTree(bif_pts_voxels)
    visited = set()
    clusters = []

    for idx in range(len(bif_pts_voxels)):
        if idx in visited:
            continue
        neighbors = tree.query_ball_point(bif_pts_voxels[idx], proximity) # the returned neighbors are represented by indices
        cluster = set(neighbors)
        visited.update(cluster)
        clusters.append(list(cluster))

    deduped = []
    for cluster in clusters:
        candidates = [tuple(bif_pts_voxels[i]) for i in cluster]
        if len(candidates) == 1:
            deduped.append(candidates[0])
            continue
        ranked = sorted(candidates,
                        key=lambda pt: count_long_branches(pt, G, min_branch_len=min_branch_len), 
                        reverse=True)
        # for each cluster, choose the one with the longest branch
        # as the cluster center assigned as bifurcation point
        deduped.append(ranked[0]) 
    
    return deduped

def deduplicate_bifurcations_graph(junction_nodes, G, min_branch_len=10):
    J = G.subgraph(junction_nodes)
    clusters = list(nx.connected_components(J))
    representatives = []

    for cluster in clusters:
        representative = max(cluster, key=lambda pt: count_long_branches(pt, G, min_branch_len=min_branch_len))
        representatives.append(representative)

    return representatives

def collapse_junction_clusters(G_ori, min_cluster_size=4, min_degree=3):
    """
    Collapse connected clusters of junction nodes into a single
    representative junction while preserving all graph connectivity.

    Important:
        All clusters are detected from the original graph and collapsed
        simultaneously through a node -> representative mapping.
    """

    G = G_ori.copy()

    junction_nodes = [n for n in G.nodes() if G.degree(n) >= min_degree]
    J = G.subgraph(junction_nodes)
    clusters = list(nx.connected_components(J))

    print("Junction cluster sizes:", sorted([len(c) for c in clusters], reverse=True)[:20], flush=True)

    collapse_clusters = [
	set(cluster) for cluster in clusters
        if len(cluster) >= min_cluster_size]

    print(
        f"Clusters to collapse: {len(collapse_clusters)}",
        flush=True
    )

    if len(collapse_clusters) == 0:
        return G

    node_to_rep = {}
    representatives = []

    for collapse_idx, cluster in enumerate(collapse_clusters):

        pts = np.asarray(list(cluster), dtype=float)
        centroid = np.round(pts.mean(axis=0)).astype(int)

        # Choose an EXISTING skeleton node as representative.
        representative = min(
            cluster,
            key=lambda n: np.linalg.norm(
                np.asarray(n, dtype=float) -
                np.asarray(centroid, dtype=float)
            )
        )
        representatives.append(representative)

        # Every node in this cluster maps to representative
        for node in cluster:
            node_to_rep[node] = representative

        print(
            f"Cluster {collapse_idx}: "
            f"{len(cluster)} nodes -> {representative}, "
            f"centroid={tuple(centroid)}",
            flush=True
        )

    # 4. Rebuild graph using the mapping
    G_new = nx.Graph()

    # ---- Add nodes ----
    for node, data in G.nodes(data=True):

        representative = node_to_rep.get(node, node)

        # If this representative has not been added yet
        if representative not in G_new:

            # Prefer attributes of the representative itself
            rep_data = G.nodes[representative].copy()

            G_new.add_node(
                representative,
                **rep_data
            )

    # 5. Re-map EVERY original edge
    for u, v, data in G.edges(data=True):
        new_u = node_to_rep.get(u, u)
        new_v = node_to_rep.get(v, v)

        # Edge entirely inside the same junction cluster
        # becomes a self-loop -> discard it.
        if new_u == new_v:
            continue

        # Add the collapsed edge
        G_new.add_edge(new_u, new_v,**data)

    # ---------------------------------------------------------
    # 6. Debug / validation
    # ---------------------------------------------------------
    print(
        f"Original graph: "
        f"{G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges",
        flush=True
    )

    print(
        f"Collapsed graph: "
        f"{G_new.number_of_nodes()} nodes, "
        f"{G_new.number_of_edges()} edges",
        flush=True
    )

    # Check connectivity
    n_components_before = nx.number_connected_components(G)
    n_components_after = nx.number_connected_components(G_new)

    print(
        f"Connected components: "
        f"{n_components_before} -> {n_components_after}",
        flush=True
    )

    if n_components_after > n_components_before:
        print(
            "WARNING: collapse increased the number of connected components!",
            flush=True
        )

    # Print final degree of representatives
    for rep in representatives:
        if rep in G_new:
            print(
                f"Representative {rep}: "
                f"degree={G_new.degree(rep)}",
                flush=True
            )

    print(
        f"Collapsed {len(collapse_clusters)} junction clusters",
        flush=True
    )

    return G_new

def is_meaningful_bifurcation(G, bif_pt, min_branch_len=10):
    neighbor_paths = []
    for neighbor in G.neighbors(bif_pt):
        path = [bif_pt, neighbor]
        prev, curr = bif_pt, neighbor
        while G.degree[curr] == 2:
            next_nodes = list(G.neighbors(curr))
            next_node = next_nodes[0] if next_nodes[0] != prev else next_nodes[1]
            path.append(next_node)
            prev, curr = curr, next_node
        neighbor_paths.append(path)
    
    long_branches = [p for p in neighbor_paths if len(p) >= min_branch_len]
    return len(long_branches) >= 2

# Remove short appendages by:
# (1) Finding endpoints too close to bifurcations
# (2) Removing those branches from the skeleton graph
# (3) Re-evaluating junctions from the pruned skeleton
def remove_short_appendages(endpoints, junctions, G, min_branch_len=10):
    """
    Remove terminal branches shorter than min_branch_len from the skeleton.
    
    Returns:
        G_pruned: Modified graph with short appendages removed
        new_endpoints: Recomputed endpoints from pruned graph
        new_junctions: Recomputed junctions from pruned graph
    """
    # Create a copy of the graph to modify
    G_pruned = G.copy()
    
    # Find short appendages and collect edges to remove
    edges_to_remove = set()
    
    for endpoint in endpoints:
        # Trace from endpoint backward to find path length to a junction or another endpoint
        path = [endpoint]
        prev = None
        curr = endpoint
        
        # Traverse the path from endpoint
        while True:
            neighbors = [n for n in G_pruned.neighbors(curr) if n != prev]

            if len(neighbors) == 0:
                break

            next_node = neighbors[0]

            # don't include junction
            if G_pruned.degree[next_node] > 2:
                break

            path.append(next_node)

            if next_node in endpoints and next_node != endpoint:
                break

            prev, curr = curr, next_node
    
        # If path is too short, mark all edges for removal
        if len(path) < min_branch_len:
            for i in range(len(path) - 1):
                edge = tuple(sorted((path[i], path[i+1])))
                edges_to_remove.add(edge)
    
    # Remove the identified edges from the graph
    for edge in edges_to_remove:
        if G_pruned.has_edge(edge[0], edge[1]):
            G_pruned.remove_edge(edge[0], edge[1])
    
    # Remove isolated nodes from the graph
    isolated_nodes = list(nx.isolates(G_pruned))
    G_pruned.remove_nodes_from(isolated_nodes)
    
    # Recompute endpoints and junctions from the pruned graph
    new_endpoints = [node for node in G_pruned.nodes if G_pruned.degree(node) == 1]
    new_junctions = [node for node in G_pruned.nodes if G_pruned.degree(node) > 2]
    
    return G_pruned, new_endpoints, new_junctions

# 3. Path finding and smoothing
def smooth_vessel_path_old(path_coords, smoothing_factor=5):
    if len(path_coords)<4:
        return path_coords
    try:
        tck, _ = splprep(path_coords.T, s=smoothing_factor)
        u_fine = np.linspace(0, 1, len(path_coords)*2)
        smoothed_coords = np.stack(splev(u_fine, tck), axis=1)
        print("Smooth coords:", smoothed_coords.shape, flush=True)
        return smoothed_coords
    except Exception:
        return path_coords

def smooth_vessel_path(
    path_coords,
    smoothing_factor=5,
    resample_spacing=0.5,
    dense_factor=20
):
    """
    Smooth a 3D vessel path with B-spline and then
    resample it uniformly by arc length.

    Parameters
    ----------
    path_coords : (N, 3)
        Input path in WORLD coordinates.

    smoothing_factor : float
        Smoothing parameter for scipy.interpolate.splprep.

    resample_spacing : float
        Desired spacing between consecutive output points in mm.

    dense_factor : int
        Number of dense spline samples per original point
        used to accurately estimate arc length.

    Returns
    -------
    resampled_coords : (M, 3)
        Smooth, uniformly arc-length-resampled vessel path.
    """

    path_coords = np.asarray(path_coords, dtype=float)
    
    # 1. Remove consecutive duplicate points
    diffs = np.linalg.norm(np.diff(path_coords, axis=0), axis=1)
    keep = np.concatenate([[True], diffs > 1e-8])
    path_coords = path_coords[keep]

    if len(path_coords) < 4:
        return path_coords.copy()

    # 2. Fit B-spline
    try:
        tck, _ = splprep(path_coords.T, s=smoothing_factor)
    except Exception as e:
        print(f"splprep failed: {e}", flush=True)
        return path_coords.copy()

    # 3. Dense sampling of spline
    n_dense = max(len(path_coords) * dense_factor, 1000)
    u_dense = np.linspace(0.0, 1.0, n_dense)
    dense_coords = np.stack(splev(u_dense, tck), axis=1)

    # 4. Calculate cumulative ARC LENGTH
    dense_diffs = np.linalg.norm(np.diff(dense_coords, axis=0), axis=1)
    cumulative_length = np.concatenate([[0.0], np.cumsum(dense_diffs)])
    total_length = cumulative_length[-1]

    if total_length <= 0:
        return path_coords.copy()

    # 5. Uniform arc-length sampling
    n_samples = int(np.floor(total_length / resample_spacing)) + 1

    target_lengths = np.arange(n_samples) * resample_spacing

    # Always include the final endpoint
    if target_lengths[-1] < total_length:
        target_lengths = np.append(target_lengths, total_length)

    # 6. Interpolate XYZ independently according to ARC LENGTH
    resampled_coords = np.column_stack([
        np.interp(target_lengths, cumulative_length, dense_coords[:, dim])
        for dim in range(3)
    ])

    return resampled_coords

# Split tree branches into non-overlapping segments
def extract_non_overlapping_segments(G, endpoints, junctions):
    key_nodes = set(endpoints + junctions)

    visited_edges = set()
    segments = []

    def trace_segment(start, neighbor):
        path = [start, neighbor]
        prev = start
        curr = neighbor

        while curr not in key_nodes:
            neighbors = list(G.neighbors(curr))
            
            # remove where we came from
            next_nodes = [n for n in neighbors if n != prev]
            
            if len(next_nodes) == 0:
                    break

            elif len(next_nodes) > 1:
                # 🚨 THIS IS THE FIX
                # we hit ambiguity → treat as implicit junction
                break

            next_node = next_nodes[0]
            path.append(next_node)
            prev, curr = curr, next_node
        
        return path

    for node in key_nodes:
        for neighbor in G.neighbors(node):
            edge = tuple(sorted((node, neighbor)))
            if edge in visited_edges:
                continue

            path = trace_segment(node, neighbor)

            # mark all edges in this path as visited
            for i in range(len(path) - 1):
                e = tuple(sorted((path[i], path[i+1])))
                visited_edges.add(e)

            segments.append({
                'path': path,
                'start': path[0],
                'end': path[-1],
                'length': len(path),
                'neighbors': [],
                'is_leaf': (path[0] in endpoints or path[-1] in endpoints),
            })
            
    return segments

def build_segment_graph(segments):
    SG = nx.Graph()
    for i, seg in enumerate(segments):
        SG.add_node(i, segment=seg)
    
    node_to_segments = {}
    for i, seg in enumerate(segments):
        for pt in [seg['start'], seg['end']]:
            node_to_segments.setdefault(pt, []).append(i)
    
    for pt, seg_ids in node_to_segments.items():
        for i in range(len(seg_ids)):
            for j in range(i+1, len(seg_ids)):
                SG.add_edge(seg_ids[i], seg_ids[j], junction=pt)
                segments[seg_ids[i]]['neighbors'].append(seg_ids[j])
                segments[seg_ids[j]]['neighbors'].append(seg_ids[i])
    return SG

def find_segment_path(SG, segments, seg_start_ids, seg_end_ids):
    # seg_{xxx}_idx: len==1 if endpoints, len==3 if junctions
    best_path = None
    best_length = float('inf')
    
    for s in seg_start_ids:
        for t in seg_end_ids:
            # if s == t:
            #     continue <- this is wrong: a single segment path is still a path!!!!
            try:
                path = nx.shortest_path(SG, s, t)
                # compute length (sum of segment lengths)
                length = sum(segments[i]['length'] for i in path) - len(path) + 1
                if length < best_length:
                    best_length = length
                    best_path = path
            except nx.NetworkXNoPath:
                print("No path between segments", s, t, flush=True)
                continue
    
    return best_path

def stitch_segments(segment_indices, segments, path_type, affine,
                    smooth_path=True):
    full_path = []
    junctions_in_path = []

    if len(segment_indices) == 1:
        full_path = segments[segment_indices[0]]['path']
    else:
        # enforce connectivity, since the directions of segments are arbitrary
        seg_0 = segments[segment_indices[0]]
        seg_1 = segments[segment_indices[1]]
        if seg_0['end'] == seg_1['start']:
            full_path = seg_0['path'] + seg_1['path'][1:]
        elif seg_0['end'] == seg_1['end']:
            full_path = seg_0['path'] + seg_1['path'][-2::-1]
        elif seg_0['start'] == seg_1['start']:
            full_path = seg_0['path'][::-1] + seg_1['path'][1:]
        elif seg_0['start'] == seg_1['end']:
            full_path = seg_0['path'][::-1] + seg_1['path'][-2::-1]
        else:
            raise ValueError(
                f"Disconnected segments: {seg_0['start']} vs {seg_1['start']}, "
                f"{seg_0['start']} vs {seg_1['end']}, "
                f"{seg_0['end']} vs {seg_1['start']}, "
                f"{seg_0['end']} vs {seg_1['end']}"
            )
        for seg_id in segment_indices[2:]:
            seg = segments[seg_id]
            if full_path[-1] == seg['start']:
                full_path.extend(seg['path'][1:])
            elif full_path[-1] == seg['end']:
                full_path.extend(seg['path'][-2::-1])
            else:
                raise ValueError(
                    f"Disconnected segments: {full_path[-1]} vs {seg['start']}, "
                    f"{full_path[-1]} vs {seg['end']}"
                )
            junctions_in_path.append(full_path[-1])
        junctions_in_path = junctions_in_path[:-1] # remove the last one since it's not a junction in the path but the end of the path
        
    full_path_world = nib.affines.apply_affine(affine, np.array(full_path))
    if smooth_path:
        smoothed_path_world = smooth_vessel_path(full_path_world)
        full_path = nib.affines.apply_affine(np.linalg.inv(affine), smoothed_path_world).astype(int)
    else:
        smoothed_path_world = full_path_world

    return {
        "segment_ids": segment_indices,
        "path": full_path,
        "length": len(full_path),
        "start": full_path[0],
        "end": full_path[-1],
        "junctions_in_path": junctions_in_path,
        "type": path_type,
        "smoothed_path_world": smoothed_path_world
    }

def extract_paths_from_segments(SG, segments, endpoints, junctions, affine,
                                min_path_length=20, modes=[1,2,3], smooth_path=True):
    point_to_segments = {}
    all_paths = []

    if len(segments) == 1:
        full_path = stitch_segments([0], segments, 'single_segment', affine,
                                    smooth_path=smooth_path)
        if full_path['length'] >= min_path_length:
            all_paths.append(full_path)
        return all_paths

    # Map endpoints/junctions to edges in SG
    for i, seg in enumerate(segments):
        for pt in [seg['start'], seg['end']]:
            point_to_segments.setdefault(pt, []).append(i)
    
    def build_path(pt1, pt2, path_type):
        seg_start_ids = point_to_segments.get(pt1, [])
        seg_end_ids = point_to_segments.get(pt2, [])
        seg_path_ids = find_segment_path(SG, segments, seg_start_ids, seg_end_ids)
        if seg_path_ids is None:
            return None
        
        full_path = stitch_segments(seg_path_ids, segments, path_type, affine,
                                    smooth_path=smooth_path)
        if full_path['length'] < min_path_length:
            return None
        
        return full_path
        
    # (1) endpoint ↔ endpoint
    if 1 in modes:
        for i in range(len(endpoints)):
            for j in range(i+1, len(endpoints)):
                p = build_path(endpoints[i], endpoints[j],
                               'endpoint_to_endpoint')
                if p:
                    all_paths.append(p)

    # (2) endpoint ↔ junction
    if 2 in modes:
        for ep in endpoints:
            for jn in junctions:
                p = build_path(ep, jn,
                               'endpoint_to_junction')
                if p:
                    all_paths.append(p)

    # (3) junction ↔ junction
    if 3 in modes:
        for i in range(len(junctions)):
            for j in range(i+1, len(junctions)):
                p = build_path(junctions[i], junctions[j],
                               'junction_to_junction')
                if p:
                    all_paths.append(p)

    return all_paths

def remove_overlapping_paths(paths, overlap_ratio_threshold=0.8):
    unique_paths = []
    paths = sorted(paths, key=lambda x: x['length'], reverse=True)
    
    for path in paths:
        path_set = set(path['path'])
        is_duplicate = False
        for existing in unique_paths:
            existing_set = set(existing['path'])
            overlap = len(path_set.intersection(existing_set))
            overlap_ratio = overlap / min(len(path_set), len(existing_set))
            if overlap_ratio > overlap_ratio_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_paths.append(path)
    
    return unique_paths

def mark_path_classification(paths):
    main_vessel = max(paths, key=lambda x: x['length'])
    for path in paths:
        if path == main_vessel:
            path['classification'] = 'main_vessel'
        elif path['length'] > main_vessel['length'] * 0.5:
            path['classification'] = 'major_branch'
        elif path['length'] > main_vessel['length'] * 0.2:
            path['classification'] = 'minor_branch'
        else:
            path['classification'] = 'small_branch'
    return paths, main_vessel

def select_vessels_from_mask(paths, mask, affine, threshold_ratio=0.9, path_dict_key='smoothed_path_world'):
    # Select vessels that have at least threshold_ratio of their path points inside the mask
    selected_paths = []
    for path in paths:
        if path_dict_key == 'smoothed_path_world':
            # Convert world coordinates to voxel coordinates
            path_voxels = np.round(nib.affines.apply_affine(np.linalg.inv(affine), path[path_dict_key])).astype(int)
        elif path_dict_key == "path": # voxel coordinates already
            path_voxels = np.array(path['path'])
        
        in_mask = 0
        total = 0
        for v in path_voxels:
            z, y, x = v
            if 0 <= z < mask.shape[0] and 0 <= y < mask.shape[1] and 0 <= x < mask.shape[2]:
                total += 1
                if mask[z, y, x] > 0:
                    in_mask += 1
        if total > 0 and in_mask / total >= threshold_ratio:
            selected_paths.append(path)
    return selected_paths


def retain_components_overlapping_path(mask, path):
    """Keep only 3D mask components touched by the selected voxel path."""
    mask = np.asarray(mask) > 0
    path_voxels = np.asarray(path, dtype=int)
    if path_voxels.size == 0:
        return np.zeros_like(mask, dtype=np.uint8), 0, 0

    labeled_mask, component_count = label(
        mask.astype(np.uint8),
        structure=np.ones((3, 3, 3), dtype=np.uint8),
    )
    valid_path_voxels = path_voxels[
        np.all((path_voxels >= 0) & (path_voxels < np.asarray(mask.shape)), axis=1)
    ]
    if len(valid_path_voxels) == 0:
        return np.zeros_like(mask, dtype=np.uint8), component_count, 0

    path_labels = labeled_mask[
        valid_path_voxels[:, 0],
        valid_path_voxels[:, 1],
        valid_path_voxels[:, 2],
    ]
    overlapping_labels = np.unique(path_labels[path_labels > 0])
    filtered_mask = np.isin(labeled_mask, overlapping_labels).astype(np.uint8)
    return filtered_mask, component_count, len(overlapping_labels)

# 5. Coordinate frame generation
def compute_tangents(points, smoothed=True, window_size=5):
    # local average of forward and backward differences in a window of window_size
    tangents = np.gradient(points, axis=0)
    if smoothed:
        kernel = np.ones(window_size) / window_size
        tangents = np.array([np.convolve(tangents[:, i], kernel, mode='same') for i in range(3)]).T
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / (norms + 1e-8) # avoid division by zero
    return tangents

def rotation_matrix(axis, theta):
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    I = np.eye(3)
    R = (I + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K))
    return R

def compute_fixed_frames(tangents, global_up=np.array([0, 0, 1])):
    # Compute consistent coordinate frames along the vessel
    frames = []
    prev_n = None
    prev_t = None
    
    for t in tangents:
        t = t / (np.linalg.norm(t) + 1e-8)
        if prev_n is None:
            n = np.cross(global_up, t)
        else:
            axis = np.cross(prev_t, t)
            axis /= (np.linalg.norm(axis) + 1e-8)

            angle = np.arccos(np.clip(np.dot(prev_t, t), -1.0, 1.0))
            R = rotation_matrix(axis, angle)
            
            n = R @ prev_n

#         if np.linalg.norm(n) < 1e-5: # if t is parallel to global_up
#             alt_up = np.array([0, 1, 0]) # alternative up vector
#             n = np.cross(alt_up, t)
        
        n = n / (np.linalg.norm(n) + 1e-8)
        b = np.cross(t, n)

#         # Flip check to ensure continuity
#         if prev_n is not None and np.dot(n, prev_n) < 0:
#             n, b = -n, -b

        frames.append((t, n, b))
        prev_n = n
        prev_t = t

    return np.stack(frames)

def smooth_frames(frames, window_size=5):
    # Smooth the normal and binormal vectors to reduce noise
    t, n, b = frames[:, 0], frames[:, 1], frames[:, 2]
    kernel = np.ones(window_size) / window_size
    n_smooth = np.array([np.convolve(n[:, i], kernel, mode='same') for i in range(3)]).T
    b_smooth = np.array([np.convolve(b[:, i], kernel, mode='same') for i in range(3)]).T
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-8)
    n_smooth = n_smooth / (np.linalg.norm(n_smooth, axis=1, keepdims=True) + 1e-8)
    b_smooth = b_smooth / (np.linalg.norm(b_smooth, axis=1, keepdims=True) + 1e-8)
    return np.stack([t, n_smooth, b_smooth], axis=1)

def enforce_frame_continuity(frames):
    # Ensure that the frames do not flip abruptly
    continuous_frames = [frames[0]]
    for i in range(1, len(frames)):
        t, n, b = frames[i]
        prev_t, prev_n, prev_b = continuous_frames[-1]

        if np.dot(n, prev_n) < 0:
            n, b = -n, -b
        elif np.dot(b, prev_b) < 0:
            n, b = -n, -b

        continuous_frames.append((t, n, b))
    
    return np.array(continuous_frames)

# Coordinate frame generation for selected path
# Assume the vessel is already smoothed
def generate_frames_for_vessel(vessel_coords,
        tangent_smoothing=True, frame_smoothing=True,
        tangent_smooth_window=5, frame_smooth_window=5):
    tangents = compute_tangents(vessel_coords, smoothed=tangent_smoothing, 
                                window_size=tangent_smooth_window)
    frames = compute_fixed_frames(tangents)
    if frame_smoothing:
        frames = smooth_frames(frames, window_size=frame_smooth_window)
    frames = enforce_frame_continuity(frames)

    # Validate orthogonality
    orthogonality_check = []
    for t, n, b in frames:
        dot_tn = np.dot(t, n)
        dot_tb = np.dot(t, b)
        dot_nb = np.dot(n, b)
        max_dot = max(abs(dot_tn), abs(dot_tb), abs(dot_nb))
        orthogonality_check.append(max_dot)
    max_error = max(orthogonality_check)
    return frames, max_error

# 6. Vessel straightening
def fit_plane(points):
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered)
    normal = vh[-1]  # smallest singular vector
    normal /= np.linalg.norm(normal)
    return centroid, normal

def project_to_plane(points, plane_origin, plane_normal):
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    
    v = points - plane_origin
    dist = np.dot(v, plane_normal)
    
    projected = points - dist[:, None] * plane_normal
    return projected

def plane_basis_from_normal(normal):

    normal = normal.astype(np.float64)
    normal /= np.linalg.norm(normal)

    if abs(normal[0]) < 0.9:
        helper = np.array([1,0,0], dtype=np.float64)
    else:
        helper = np.array([0,1,0], dtype=np.float64)

    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)

    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    return u, v

# For junction indices
def find_closest_indices(points, path):
    indices = []
    for pt in points:
        dists = np.linalg.norm(path - pt, axis=1)
        idx = np.argmin(dists)
        indices.append(idx)
    return np.array(indices)

# Mask refinement
def refined_mask(mask, volume, threshold_p=None, dilation_iters=2, 
                dilation_structure=None):
    N, H, W = mask.shape
    center_point = (H//2, W//2)

    if dilation_structure is None:
        dilation_structure = generate_binary_structure(2, 1) # 8-connectivity

    refined_mask = np.zeros_like(mask, dtype=np.uint8)

    for i in range(N):
        slice_img = volume[i]
        slice_mask = mask[i]

        # Intensity-based filtering
        if threshold_p is not None:
            # Use center pixel as reference HU
            ref_HU = slice_img[center_point[0], center_point[1]]
            # valid_HU = np.abs(slice_img - ref_HU) <= threshold_p * np.abs(ref_HU)
            valid_HU = (ref_HU - slice_img) <= threshold_p * np.abs(ref_HU)
            initial_filtered = (slice_mask == 1) & valid_HU
        else:
            initial_filtered = (slice_mask == 1)

        # Dilation
        dilated = binary_dilation(initial_filtered, structure=dilation_structure, iterations=dilation_iters)
        # Ensure new voxels are still within HU range
        if threshold_p is not None:
            refined_slice = (dilated & valid_HU).astype(np.uint8)
        else:
            refined_slice = dilated
        refined_mask[i] = refined_slice
    
    return refined_mask

def find_single_component(mask):
    N, H, W = mask.shape
    center_point = (H//2, W//2)
    selected_mask = np.zeros_like(mask, dtype=np.uint8)

    for i in range(N):
        # Select only the mask containing the center point (for branchinig points)
        slice_mask = mask[i]
        components, _ = label(slice_mask)
        selected_idx = components[center_point[0], center_point[1]]
        if slice_mask[center_point[0], center_point[1]] > 0: # should not happen, for debugging
            selected_cc = (components == selected_idx).astype(int)
            selected_mask[i] = selected_cc
#         print("Component", i, "id", selected_idx, "sum", selected_mask[i].sum(), np.unique(selected_mask[i]))
    
    return selected_mask

def transform_volume(
    coords_world,
    original_affine, #　ct_affine
    original_volume,
    mask=None, # if mask
    frames=None, # for straightening
    
    mode = 'straightening',
    fit_best_plane=True, fit_plane_range=None,
    plane_origin=None, plane_normal=None,
    
    refine_mask=True, refine_threshold=0.4,
    single_component=True,
    
    cross_section_radius = 10,
    output_size = (128, 128),
    rotated_angle=0,
    
    interp_mode='nearest',
    interp_order=0,
    mask_interp_mode='nearest',
    mask_interp_order=0,
):
    supported_mode = ['straightening', 'stretching']
        # CPR = curved planar reformat = curved MPR -> 'stretching'
        # MPR = multiplanar reconstruction -> 'straightening'
    if mode not in supported_mode:
        print(f"[Error] {mode} not in {supported_mode}", flush=True)
        return None
    
    straightening = (mode == 'straightening')
    stretching = (mode == 'stretching')
    
    N = len(coords_world)

    if fit_plane_range is None: # -> all
        fit_plane_range = np.arange(N)
    fit_plane_range = np.array(fit_plane_range) # to ensure magic slicing

    if straightening:
        if frames is None:
            print("[ERROR] local frames not provided in straightening mode.", flush=True)
            return None, None, None
    else:
        frames = [None] * N

    if stretching:
        if fit_best_plane:
            plane_origin, plane_normal = fit_plane(coords_world[fit_plane_range])
        elif plane_origin is None or plane_normal is None:
            print("[ERROR] plane origin or normal not provided in not fit_best_plane stretching mode.", flush=True)
            return None, None, None

        projected_path = project_to_plane(coords_world, plane_origin, plane_normal)
        # 3d coordinate system: Z along the vessel path, Y along the plane normal, X = Z x Y
        # 'projected_path': coord_world projected to the plane, in original world coordinates

        z_axis = projected_path[-1] - projected_path[0]
        z_axis /= np.linalg.norm(z_axis)

        y_axis = plane_normal / np.linalg.norm(plane_normal)

        x_axis = np.cross(z_axis, y_axis)
        x_axis /= np.linalg.norm(x_axis)

        # re-orthogonalize Z
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis)

        # Original: place the path in the middle
        path_along = projected_path

        # Update: path_along is the midline of the plane along the centroid 
        # instead of the projected path, to decrease distortion in the curved plane
        # centroid = coords_world.mean(axis=0)
        # y_step_vec = (projected_path[-1] - projected_path[0])/(N-1)
        # path_along = np.array([centroid + (i-(i-1)/2) * y_step_vec for i in range(N)])


    else:
        path_along = coords_world

    if isinstance(cross_section_radius, (int, float)):
        cross_section_radius = [cross_section_radius] * 2
    if isinstance(output_size, int):
        output_size = [output_size] * 2
    
    grid_lin = [np.linspace(-cross_section_radius[i], cross_section_radius[i], output_size[i]) for i in range(2)]
    gx, gy = np.meshgrid(grid_lin[0], grid_lin[1], indexing='ij')
    gx, gy = gx.flatten(), gy.flatten()

    # Allocate outputs
    transformed_volume = []
    transformed_mask = []
    transformed_points = [] # in pixel space for each slice of the transformed volume
    
    inv_affine = np.linalg.inv(original_affine)
    inv_affine_linear = inv_affine[:3, :3]
    inv_affine_offset = inv_affine[:3, 3]

    for i, (point, frame) in enumerate(zip(path_along, frames)):
        
        theta = rotated_angle

        if straightening: # straightened CPR = longitudinal MPR
            t, n, b = frame
        elif stretching: # stretched CPR
            n, b = x_axis, y_axis

        n_rot = np.cos(theta) * n + np.sin(theta) * b
        b_rot = -np.sin(theta) * n + np.cos(theta) * b
        sample_points = point + np.outer(gx, n_rot) + np.outer(gy, b_rot) # world space coordinates of the sampling grid

        voxel_coords = sample_points @ inv_affine_linear.T + inv_affine_offset
        voxel_coords = voxel_coords.T # voxel space coordinates

        ct_values = map_coordinates(original_volume, voxel_coords, order=interp_order, mode=interp_mode)
        slice_img = ct_values.reshape(output_size)
        transformed_volume.append(slice_img)

        if mask is not None:
            mask_values = map_coordinates(mask, voxel_coords, order=mask_interp_order, mode=mask_interp_mode)
            slice_mask = mask_values.reshape(output_size)
            transformed_mask.append(slice_mask)
        

        if mode == 'straightening':
            transformed_point = [i, output_size[0]//2, output_size[1]//2] # center of the slice
            transformed_points.append(transformed_point)

        elif mode == 'stretching':
            # Project the original path point to the current stretched CPR slice basis.
            # Each slice is centered at path_along[i], so we only need local (n_rot, b_rot)
            # coordinates and then convert mm -> pixel indices.

            # local_vec = coords_world[i] - point
            # u_mm = float(np.dot(local_vec, n_rot))
            # v_mm = float(np.dot(local_vec, b_rot))

            # # Avoid division by zero if radius is accidentally set to 0.
            # radius_u = max(float(cross_section_radius[0]), 1e-8)
            # radius_v = max(float(cross_section_radius[1]), 1e-8)

            # u_px = (u_mm + radius_u) * (output_size[0] - 1) / (2.0 * radius_u)
            # v_px = (v_mm + radius_v) * (output_size[1] - 1) / (2.0 * radius_v)
            # u_px = float(np.clip(u_px, 0, output_size[0] - 1))
            # v_px = float(np.clip(v_px, 0, output_size[1] - 1))

            # transformed_point = [i, u_px, v_px]
            # transformed_points.append(transformed_point)
            
            vec = coords_world[i] - point
            u = np.dot(vec, n_rot)
            v = np.dot(vec, b_rot)

            u_radius, v_radius = cross_section_radius
            u_output, v_output = output_size

            u_pixel = (u - (-u_radius)) / (2.0 * u_radius) * u_output
            v_pixel = (v - (-v_radius)) / (2.0 * v_radius) * v_output

            transformed_point = [i, u_pixel, v_pixel]
            transformed_points.append(transformed_point)


    transformed_volume = np.stack(transformed_volume, axis=0)  # (N, output_size[0], output_size[1])
    transformed_points = np.stack(transformed_points, axis=0)  # (N, 3)
    if mask is not None:
        transformed_mask = np.stack(transformed_mask, axis=0)

        if refine_mask:
            transformed_mask = refined_mask(transformed_mask, transformed_volume, 
                                            threshold_p=refine_threshold)
        if single_component:
            transformed_mask = find_single_component(transformed_mask)
            
        return transformed_volume, transformed_mask, transformed_points
    return transformed_volume, transformed_points

def get_straightened_volume(
    smoothed_coords_world, ct_data, binary_mask, vessel_frames, 
    args, affine, junction_indices, theta=0
):
    straightened_volume, straightened_mask, _ = transform_volume(
        smoothed_coords_world,
        affine,
        ct_data,
        mask=binary_mask,
        frames=vessel_frames,
        mode='straightening',
        rotated_angle=theta,

        refine_mask=args.refine_mask,
        refine_threshold=args.refine_threshold_ratio,
        single_component=True, #args.single_component,
        
        cross_section_radius=args.cross_section_radius,
        output_size=args.output_plane_size,
        interp_mode=args.interp_mode,
        interp_order=args.interp_order
    )
    
    straightened_volume_view = straightened_volume[:, straightened_volume.shape[1] // 2, :].T
    straightened_volume_view = apply_window(straightened_volume_view, level=args.window_level, width=args.window_width)
    straightened_mask_view = straightened_mask[:, straightened_mask.shape[1] // 2, :].T

    s_top, s_bot = extract_mask_boundaries_strict(straightened_mask_view)
    s_top, s_bot, x_b = fill_missing_boundaries(s_top, s_bot)

    rad_y = float(args.cross_section_radius[1])
    size_y = int(args.output_plane_size[1])
    y_mm = np.linspace(-rad_y, rad_y, size_y)
    pixel_size_y = (2.0 * rad_y) / max(size_y - 1, 1)
    s_top_mm = -rad_y + s_top * pixel_size_y
    s_bot_mm = -rad_y + s_bot * pixel_size_y
    measured_diameter_raw = s_bot_mm - s_top_mm

    if args.diameter_smoothing:
        if len(measured_diameter_raw) >= args.diameter_smooth_window:
            measured_diameter = savgol_filter(
                measured_diameter_raw,
                window_length=args.diameter_smooth_window,
                polyorder=args.diameter_smooth_polyorder,
            )
        else:
            measured_diameter = measured_diameter_raw.copy()
        measured_diameter = np.maximum(measured_diameter, 0.0)
    else:        
        measured_diameter = measured_diameter_raw

    pixel_spacing = (
        (2.0 * float(args.cross_section_radius[0])) / max(straightened_mask.shape[1] - 1, 1),
        (2.0 * float(args.cross_section_radius[1])) / max(straightened_mask.shape[2] - 1, 1),
    )
    measured_area_raw = np.sum(straightened_mask > 0, axis=(1, 2)).astype(float)
    measured_area_raw *= pixel_spacing[0] * pixel_spacing[1]

    if args.diameter_smoothing:
        if len(measured_area_raw) >= args.diameter_smooth_window:
            measured_area = savgol_filter(
                measured_area_raw,
                window_length=args.diameter_smooth_window,
                polyorder=args.diameter_smooth_polyorder,
            )
        else:
            measured_area = measured_area_raw.copy()
        measured_area = np.maximum(measured_area, 0.0)
    else:
        measured_area = measured_area_raw

    if args.predict_diameter_mode == 'piecewise_linear':
        predicted_diameter = predict_piecewise_diameter(
            x_b,
            measured_diameter,
            junction_indices,
        )
        predicted_area = predict_piecewise_diameter(
            x_b,
            measured_area,
            junction_indices,
        )
    elif args.predict_diameter_mode == 'local_maximum':
        predicted_diameter = predict_local_maximum_diameter(
            x_b,
            measured_diameter,
            n_iter=args.predict_diameter_local_maximum_iter,
        )
        predicted_area = predict_local_maximum_diameter(
            x_b,
            measured_area,
            n_iter=args.predict_diameter_local_maximum_iter,
        )
    elif args.predict_diameter_mode == 'linear_regression':
        predicted_diameter = predict_linear_regression_diameter(
            x_b,
            measured_diameter,
        )
        predicted_area = predict_linear_regression_diameter(
            x_b,
            measured_area,
        )
    # elif args.predict_diameter_mode == 'smooth':
    #     predicted_diameter = predict_smooth_diameter(
    #         x_b,
    #         measured_diameter,
    #         window_length=args.diameter_predict_smooth_window,
    #         polyorder=args.diameter_predict_smooth_polyorder
    #     )
    else:
        raise ValueError(f"Unsupported diameter prediction mode: {args.predict_diameter_mode}")

    percent_stenosis = np.clip((1 - measured_diameter / predicted_diameter) * 100, 0, 100)
    predicted_area = np.maximum(predicted_area, 1e-6)
    percent_area_stenosis = np.clip((1 - measured_area / predicted_area) * 100, 0, 100)

    return {
        "straightened_volume": straightened_volume,
        "straightened_mask": straightened_mask,
        "measured_diameter_raw": measured_diameter_raw,
        "measured_diameter": measured_diameter,
        "predicted_diameter": predicted_diameter,
        "percent_stenosis": percent_stenosis,
        "measured_area_raw": measured_area_raw,
        "measured_area": measured_area,
        "predicted_area": predicted_area,
        "percent_area_stenosis": percent_area_stenosis,
        "s_top_mm": s_top_mm,
        "s_bot_mm": s_bot_mm,
        "x_b": x_b,
        "y_mm": y_mm,
    }

def get_stretched_volume(
    smoothed_coords_world, ct_data, binary_mask,
    args, affine, theta=0
):
    stretched_volume, stretched_mask, stretched_points = transform_volume(
        smoothed_coords_world,
        affine,
        ct_data,
        mask=binary_mask,
        frames=None,
        mode='stretching',
        rotated_angle=theta,

        refine_mask=args.refine_mask,
        refine_threshold=args.refine_threshold_ratio,
        single_component=True, #args.single_component,
        
        cross_section_radius=args.cross_section_radius_cpr,
        output_size=args.output_plane_size,
        interp_mode=args.interp_mode,
        interp_order=args.interp_order,
    )
    # shape: (N, output_plane_size[0], output_plane_size[1])
    # aka axis-z, axis-y, axis-x in the stretching schema
    stretched_volume_view = stretched_volume[:, stretched_volume.shape[1] // 2, :].T # (N, output_plane_size[1])
    stretched_volume_view = apply_window(stretched_volume_view, level=args.window_level, width=args.window_width)
    stretched_mask_view = stretched_mask[:, stretched_mask.shape[1] // 2, :].T # (N, output_plane_size[1])
    
    return {
        "stretched_volume": stretched_volume,
        "stretched_mask": stretched_mask,
        "stretched_volume_view": stretched_volume_view,
        "stretched_mask_view": stretched_mask_view,
        "stretched_points": stretched_points,
    }

# @time_function # only costs ~0.1s
def get_MIP(volume, slice_index=None, slice_width=None, axis=2, mask=None, coords_voxel=None):
    """
    Generate a Maximum Intensity Projection (MIP) image from a 3D volume along a specified axis.

    Parameters:
    - volume: 3D numpy array representing the volume.
    - slice_index: Index of the slice to center the MIP around.
    - slice_width: Number of slices to include in the MIP (total slices = 2 * slice_width + 1).
    - axis: Axis along which to perform the MIP (0, 1, or 2).
    - mask: Optional 3D numpy array representing a mask to apply before generating the MIP.

    Returns:
    - mip_image: 2D numpy array representing the MIP image.
    """
    # A supplied center and width take precedence over the mask extent.
    if slice_index is not None and slice_width is not None:
        center_slice = int(np.clip(round(float(slice_index)), 0, volume.shape[axis] - 1))
        width = max(1, int(round(float(slice_width))))
        half_width = width // 2
        start_slice = max(center_slice - half_width, 0)
        end_slice = min(center_slice + half_width + 1, volume.shape[axis])
    elif mask is None:
        center_slice = volume.shape[axis] // 2
        start_slice = center_slice
        end_slice = center_slice + 1
    else:
        mask_indices = np.where(np.any(mask > 0, axis=(1, 2)))[0] if axis == 0 else \
                       np.where(np.any(mask > 0, axis=(0, 2)))[0] if axis == 1 else \
                       np.where(np.any(mask > 0, axis=(0, 1)))[0]
        if len(mask_indices) == 0:
            raise ValueError("Mask does not contain any non-zero slices.")
        start_slice = int(max(mask_indices[0], 0))
        end_slice = int(min(mask_indices[-1] + 1, volume.shape[axis]))

    # Extract the relevant slices
    if axis == 0:
        slices = volume[start_slice:end_slice, :, :]
        mip_image = np.max(slices, axis=0)
        if mask is not None:
            mask_slices = mask[start_slice:end_slice, :, :]
            mip_mask = np.max(mask_slices, axis=0)
    elif axis == 1:
        slices = volume[:, start_slice:end_slice, :]
        mip_image = np.max(slices, axis=1)
        if mask is not None:
            mask_slices = mask[:, start_slice:end_slice, :]
            mip_mask = np.max(mask_slices, axis=1)
    elif axis == 2:
        slices = volume[:, :, start_slice:end_slice]
        mip_image = np.max(slices, axis=2)
        if mask is not None:
            mask_slices = mask[:, :, start_slice:end_slice]
            mip_mask = np.max(mask_slices, axis=2)
    else:
        raise ValueError("Axis must be 0, 1, or 2.")

    if coords_voxel is not None:
        # Compress the coordinates to pixel coordinates in the MIP image
        coords_pixel = []
        for coord in coords_voxel:
            if axis == 0:
                pixel_coord = (coord[1], coord[2])  # y, z
            elif axis == 1:
                pixel_coord = (coord[0], coord[2])  # x, z
            elif axis == 2:
                pixel_coord = (coord[0], coord[1])  # x, y
            coords_pixel.append(pixel_coord)
        coords_pixel = np.array(coords_pixel)
    
    if mask is not None:
        if coords_voxel is not None:
            return mip_image, mip_mask, coords_pixel
        else:
            return mip_image, mip_mask
    else:
        if coords_voxel is not None:
            return mip_image, coords_pixel
        else:
            return mip_image


def extract_mask_boundaries_strict(mask_2d):
    """Extract top and bottom boundaries from 2D mask focusing on the central vessel component."""
    H, W = mask_2d.shape
    top = np.full(W, np.nan)
    bottom = np.full(W, np.nan)
    center_height = H // 2

    for x in range(W):
        col = mask_2d[:, x]
        if not np.any(col > 0):
            continue

        labeled_col, n_comp = label(col > 0)
        if n_comp == 0:
            continue

        # If center_height is inside a component, use that component
        center_comp = labeled_col[center_height]
        if center_comp > 0:
            target_comp = center_comp
        else:
            # Otherwise choose the component whose mean position is closest to center_height
            comp_centers = [np.mean(np.where(labeled_col == c)[0]) for c in range(1, n_comp + 1)]
            target_comp = int(np.argmin(np.abs(np.array(comp_centers) - center_height)) + 1)

        ys = np.where(labeled_col == target_comp)[0]
        if len(ys) > 0:
            top[x] = float(ys[0])
            bottom[x] = float(ys[-1])

    return top, bottom


def finite_line_values(values):
    """Convert non-finite line values to Plotly gaps instead of diagonal joins."""
    values = np.asarray(values, dtype=float)
    return [float(value) if np.isfinite(value) else None for value in values]

# Visualization utilities
## (3) Multiple angle visualization
def fill_missing_boundaries(top, bottom):
    top = top.copy()
    bottom = bottom.copy()
    x_axis = np.arange(len(top)) * resample_spacing

    valid_top = ~np.isnan(top)
    valid_bot = ~np.isnan(bottom)

    if np.sum(valid_top) >= 2:
        f_top = interp1d(x_axis[valid_top], top[valid_top], kind='linear',
                         bounds_error=False, fill_value='extrapolate')
        top[~valid_top] = f_top(x_axis[~valid_top])
    elif np.sum(valid_top) == 1:
        top[~valid_top] = top[valid_top][0]
    else:
        top[:] = len(top) // 2

    if np.sum(valid_bot) >= 2:
        f_bot = interp1d(x_axis[valid_bot], bottom[valid_bot], kind='linear',
                         bounds_error=False, fill_value='extrapolate')
        bottom[~valid_bot] = f_bot(x_axis[~valid_bot])
    elif np.sum(valid_bot) == 1:
        bottom[~valid_bot] = bottom[valid_bot][0]
    else:
        bottom[:] = len(bottom) // 2

    return top, bottom, x_axis


def predict_piecewise_diameter(x_axis_mm, measured_diameter_mm, control_positions_mm):
    control_positions_mm = np.asarray(control_positions_mm, dtype=float)
    if control_positions_mm.size == 0:
        control_positions_mm = np.array([x_axis_mm[0], x_axis_mm[-1]], dtype=float)
    else:
        control_positions_mm = np.unique(np.clip(
            np.r_[x_axis_mm[0], control_positions_mm, x_axis_mm[-1]],
            x_axis_mm[0],
            x_axis_mm[-1],
        ))

    control_indices = np.unique(
        np.clip(
            np.rint(control_positions_mm / resample_spacing).astype(int),
            0,
            len(x_axis_mm) - 1,
        )
    )
    if len(control_indices) < 2:
        control_indices = np.array([0, len(x_axis_mm) - 1], dtype=int)

    predicted_diameter = np.interp(x_axis_mm, x_axis_mm[control_indices], 
                                   measured_diameter_mm[control_indices])
    return np.maximum(predicted_diameter, 1e-6)

# def predict_local_maximum_diameter(x_axis_mm, measured_diameter_mm):
#     # Find every local maxima as reference diameter, and interpolate between them
#     print("predict_local_maximum_diameter", flush=True)
#     peaks = [] #control_positions_mm = []
#     diameters = measured_diameter_mm # short name
#     # for i in range(len(diameters)):
#     #     if i == 0:
#     #         if diameters[i] >= diameters[i+1]:
#     #             # control_positions_mm.append(x_axis_mm[i])
#     #             peaks.append(i)
#     #     elif i == len(diameters) - 1:
#     #         if diameters[i] >= diameters[i-1]:
#     #             # control_positions_mm.append(x_axis_mm[i])
#     #             peaks.append(i)
#     #     elif diameters[i] >= diameters[i-1] and diameters[i] >= diameters[i+1]:
#     #         # control_positions_mm.append(x_axis_mm[i])
#     #         peaks.append(i)
#     peaks, properties = find_peaks(measured_diameter_mm)
#     print("peaks:", peaks, "properties:", properties, flush=True)
#     # Leftmost and rightmost points are always considered peaks
#     peaks = np.append(peaks, 0)
#     peaks = np.append(peaks, len(measured_diameter_mm) - 1)
#     peaks = np.unique(peaks)
#     print("final peaks:", peaks, flush=True)
    
#     # return predict_piecewise_diameter(x_axis_mm, measured_diameter_mm, control_positions_mm)
#     if len(peaks) == 0:
#         return np.full_like(measured_diameter_mm, np.max(measured_diameter_mm))
#     predicted_diameter = np.interp(x_axis_mm, x_axis_mm[peaks], measured_diameter_mm[peaks])
#     return np.maximum(predicted_diameter, 1e-6)


def predict_local_maximum_diameter(x_axis_mm, measured_diameter_mm, n_iter=2):
    measured_diameter_copy = measured_diameter_mm.copy()

    def _predict_local_maximum_diameter_helper(diameter_data):
        # Find every local maxima as reference diameter, and interpolate between them
        # print("predict_local_maximum_diameter", flush=True)
        peaks = [] #control_positions_mm = []
        diameters = diameter_data # short name
        peaks, properties = find_peaks(diameter_data, height=1e-3)
        # print("peaks:", peaks, "properties:", properties, flush=True)
        # Leftmost and rightmost points are always considered peaks
        peaks = np.append(peaks, 0)
        peaks = np.append(peaks, len(diameter_data) - 1)
        peaks = np.unique(peaks)
        # print("final peaks:", peaks, flush=True)
        
        # return predict_piecewise_diameter(x_axis_mm, measured_diameter_mm, control_positions_mm)
        if len(peaks) == 0:
            return np.full_like(diameter_data, np.max(diameter_data))
        # predicted_diameter = np.interp(x_axis_mm, x_axis_mm[peaks], measured_diameter_mm[peaks])
        interpolator = PchipInterpolator(x_axis_mm[peaks], diameter_data[peaks])
        predicted_diameter = interpolator(x_axis_mm)
        return np.maximum(predicted_diameter, 1e-6)

    for _ in range(n_iter):
        predicted_diameter = _predict_local_maximum_diameter_helper(measured_diameter_copy)
        measured_diameter_copy = np.minimum(measured_diameter_copy, predicted_diameter)
    
    return predicted_diameter


def predict_smooth_diameter(x_axis_mm, measured_diameter_mm, window_length=11, polyorder=2):
    # Smooth the measured diameter using Savitzky-Golay filter
    if len(measured_diameter_mm) < window_length:
        window_length = len(measured_diameter_mm) // 2 * 2 + 1  # Make it odd
    smoothed_diameter = maximum_filter1d(measured_diameter_mm, window_length, mode='nearest')
    return smoothed_diameter

def predict_linear_regression_diameter(x_axis_mm, measured_diameter_mm):
    # Fit a linear regression model to the measured diameter
    from sklearn.linear_model import LinearRegression
    x_axis_mm = x_axis_mm.reshape(-1, 1)
    model = LinearRegression()
    model.fit(x_axis_mm, measured_diameter_mm)
    predicted_diameter = model.predict(x_axis_mm)
    return np.maximum(predicted_diameter, 1e-6)

# Vote across views slice by slice.
def contiguous_true_regions(mask):
    regions = []
    start_idx = None
    for idx, value in enumerate(mask):
        if value and start_idx is None:
            start_idx = idx
        elif not value and start_idx is not None:
            regions.append((start_idx, idx - 1))
            start_idx = None
    if start_idx is not None:
        regions.append((start_idx, len(mask) - 1))
    return regions

# Keep mask of volume_threshold%
def threshold_mask(mask, volume_threshold=0.5):
    N = mask.shape[0]
    true_counts = np.sum(mask, axis=(1,2))
    sorted_indices = np.argsort(true_counts)[::-1]
    cumulative_volume = np.cumsum(true_counts[sorted_indices])
    total_volume = cumulative_volume[-1]
    keep_indices = sorted_indices[cumulative_volume <= total_volume * volume_threshold]
    thresholded_mask = np.zeros_like(mask, dtype=bool)
    thresholded_mask[keep_indices] = mask[keep_indices].astype(bool)
    return thresholded_mask

def _projected_centerline_metrics(projected_coords_world, true_length_mm):
    """Measure projected length and foreshortening."""
    projected_coords_world = np.asarray(projected_coords_world, dtype=float)
    projected_points = projected_coords_world[:, :2]
    segment_lengths = np.linalg.norm(np.diff(projected_points, axis=0), axis=1)
    projected_length_mm = float(np.sum(segment_lengths))
    foreshortening_pct = max(
        0.0,
        (1.0 - projected_length_mm / max(float(true_length_mm), 1e-6)) * 100.0,
    )

    return {
        'projected_length_mm': projected_length_mm,
        'true_length_mm': float(true_length_mm),
        'foreshortening_pct': foreshortening_pct,
    }

def _oblique_sampling_affine(ct_affine, plane_origin_world, rotate_matrix):
    """Return the destination-voxel to source-voxel sampling transform."""
    inverse_rotation = np.linalg.inv(rotate_matrix)
    rotation_affine = np.eye(4, dtype=float)
    rotation_affine[:3, :3] = inverse_rotation
    rotation_affine[:3, 3] = (
        np.asarray(plane_origin_world, dtype=float)
        - inverse_rotation @ np.asarray(plane_origin_world, dtype=float)
    )
    return np.linalg.inv(ct_affine) @ rotation_affine @ ct_affine

@time_function
def get_oblique_volume(
    ct_volume, ct_affine, 
    plane_origin_world, 
    plane_normal_world=None,
    rotate_matrix=None, 
    mask=None,
    coords_world=None
):
    assert (plane_normal_world is not None) or (rotate_matrix is not None)

    if rotate_matrix is None:
        start = perf_counter()
        # Create orthogonal basis for the plane
        u, v = plane_basis_from_normal(plane_normal_world)
        rotate_matrix = np.vstack([u, v, plane_normal_world]).T
        # R = [u v n] # (3, 3)
    
    sampling_affine = _oblique_sampling_affine(
        ct_affine,
        plane_origin_world,
        rotate_matrix,
    )
    sampling_matrix = sampling_affine[:3, :3]
    sampling_offset = sampling_affine[:3, 3]
    rotated_ct_values = affine_transform(
        ct_volume,
        matrix=sampling_matrix,
        offset=sampling_offset,
        output_shape=ct_volume.shape,
        order=1,
        mode='nearest',
    )

    res = {}

    if coords_world is not None:
        # Map source-world centerline points into the destination oblique frame.
        # For point mapping we need the forward transform (R), not the inverse
        # sampling transform used for destination->source resampling.
        rotated_coords_world = rotate_matrix @ (coords_world.T - plane_origin_world[:, None]) + plane_origin_world[:, None]
        rotated_coords_world = rotated_coords_world.T
        res['coords_world'] = rotated_coords_world

    if mask is not None:
        rotated_mask_values = affine_transform(
            mask,
            matrix=sampling_matrix,
            offset=sampling_offset,
            output_shape=ct_volume.shape,
            order=0,
            mode='nearest',
        )
        res['mask'] = rotated_mask_values

    return rotated_ct_values, res
    

def get_optimal_view(
    coords_world, ct_volume, binary_mask, ct_affine, debug=False, max_angle_deg=20, num_candidates=8,
    fit_coords_world=None, return_rotation=False
):
    """
    Align the vessel to a single deterministic oblique plane for visualization.

    This intentionally removes any candidate-scoring heuristic. The goal is not to
    find the 'best' plane by objective value, but to place the whole vessel into one
    stable coordinate frame before display so all views share the same alignment.
    """
    if len(coords_world) < 2:
        return ct_volume, binary_mask, coords_world

    if fit_coords_world is None:
        fit_coords_world = coords_world
    if len(fit_coords_world) < 2:
        fit_coords_world = coords_world

    plane_origin_fit, plane_normal_fit = fit_plane(fit_coords_world)
    plane_normal_fit = plane_normal_fit / np.linalg.norm(plane_normal_fit)

    # Use the vessel tangent as the longitudinal axis to stabilize the in-plane basis.
    path_tangent = fit_coords_world[-1] - fit_coords_world[0]
    if np.linalg.norm(path_tangent) < 1e-8:
        path_tangent = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    path_tangent = path_tangent / np.linalg.norm(path_tangent)

    # Choose an in-plane x-axis that is orthogonal to both the path tangent and the plane normal.
    u = np.cross(plane_normal_fit, path_tangent)
    if np.linalg.norm(u) < 1e-8:
        # Fallback axis to avoid degeneracy when the vessel is nearly parallel to the plane normal.
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(plane_normal_fit, fallback)
    u = u / np.linalg.norm(u)
    v = np.cross(plane_normal_fit, u)
    v = v / np.linalg.norm(v)

    # Build the rotation matrix in the same convention used elsewhere in this file.
    rotate_matrix = np.vstack([u, v, plane_normal_fit]).T

    oblique_volume, res = get_oblique_volume(
        ct_volume,
        ct_affine,
        plane_origin_world=plane_origin_fit,
        plane_normal_world=plane_normal_fit,
        rotate_matrix=rotate_matrix,
        mask=binary_mask,
        coords_world=coords_world,
    )

    oblique_mask = res.get('mask', binary_mask)
    oblique_coords_world = res.get('coords_world', coords_world)

    inv_affine = np.linalg.inv(ct_affine)
    oblique_coords_voxel = np.dot(
        inv_affine,
        np.hstack([oblique_coords_world, np.ones((oblique_coords_world.shape[0], 1))]).T,
    ).T[:, :3]

    if return_rotation:
        return oblique_volume, oblique_mask, oblique_coords_voxel, rotate_matrix
    return oblique_volume, oblique_mask, oblique_coords_voxel


@time_function
def make_fixed_projection_mip(ct_data, mask_data, affine, centerline_world,
                              rao_lao='RAO', rao_lao_deg=0.0,
                              cra_cau='CRA', cra_cau_deg=0.0,
                              slice_index=None, slice_width=None,
                              crop_mask_data=None,
                              slice_extent_mask_data=None,
                              bone_filter_threshold=450,
                              mip_padding_slices=2,
                              window_level=200, window_width=800):
    """Create a fixed-angle MIP with centerline coordinates."""
    center_voxel = (np.asarray(ct_data.shape, dtype=float) - 1.0) / 2.0
    plane_origin = nib.affines.apply_affine(affine, center_voxel)
    voxel_rotation = cardiac_projection_matrix(
        rao_lao=rao_lao,
        rao_lao_deg=rao_lao_deg,
        cra_cau=cra_cau,
        cra_cau_deg=cra_cau_deg,
    )
    voxel_to_world = np.asarray(affine[:3, :3], dtype=float)
    rotation = voxel_to_world @ voxel_rotation @ np.linalg.inv(voxel_to_world)
    if crop_mask_data is None:
        crop_mask_data = mask_data
    if slice_extent_mask_data is None:
        slice_extent_mask_data = mask_data

    display_bit = (np.asarray(mask_data) > 0).astype(np.uint8)
    crop_bit = 2 * (np.asarray(crop_mask_data) > 0).astype(np.uint8)
    extent_bit = 4 * (np.asarray(slice_extent_mask_data) > 0).astype(np.uint8)
    encoded_mask = display_bit + crop_bit + extent_bit

    projected_volume, projected_res = get_oblique_volume(
        ct_data,
        affine,
        plane_origin_world=plane_origin,
        rotate_matrix=rotation,
        mask=encoded_mask,
        coords_world=centerline_world,
    )
    projected_encoded_mask = np.asarray(projected_res['mask'], dtype=np.uint8)
    projected_mask = (projected_encoded_mask & 1).astype(np.uint8)
    projected_crop_mask = ((projected_encoded_mask & 2) > 0).astype(np.uint8)
    projected_extent_mask = ((projected_encoded_mask & 4) > 0).astype(np.uint8)
    projected_coords_world = projected_res['coords_world']
    projected_coords_voxel = nib.affines.apply_affine(
        np.linalg.inv(affine), projected_coords_world
    )
    centerline_depth = projected_coords_voxel[:, 2]

    extent_slices = np.where(np.any(projected_extent_mask > 0, axis=(0, 1)))[0]
    if slice_index is None and len(extent_slices) > 0:
        slice_index = float((extent_slices[0] + extent_slices[-1]) / 2.0)
    if slice_index is None and len(centerline_depth) > 0:
        slice_index = float((np.min(centerline_depth) + np.max(centerline_depth)) / 2.0)
    if slice_index is None:
        mask_slice_indices = np.where(np.any(projected_extent_mask > 0, axis=(0, 1)))[0]
        slice_index = (
            float(mask_slice_indices[0] + mask_slice_indices[-1]) / 2.0
            if len(mask_slice_indices) > 0
            else projected_volume.shape[2] / 2.0
        )
    if slice_width is None and len(extent_slices) > 0:
        slice_width = min(
            projected_volume.shape[2],
            max(1, int(extent_slices[-1] - extent_slices[0] + 1 + 2 * mip_padding_slices)),
        )
    if slice_width is None:
        if len(extent_slices) > 0:
            vessel_extent = extent_slices[-1] - extent_slices[0] + 1
            slice_width = min(
                projected_volume.shape[2],
                max(1, int(vessel_extent + 2 * mip_padding_slices)),
            )
        else:
            slice_width = projected_volume.shape[2]

    # Restrict display overlays to the same depth band as the selected centerline.
    display_mask = projected_mask.copy()
    display_crop_mask = projected_crop_mask.copy()
    if len(extent_slices) > 0 or len(centerline_depth) > 0:
        half_width = max(0, int(np.ceil(float(slice_width) / 2.0)))
        depth_center = int(round(float(slice_index)))
        depth_start = max(0, depth_center - half_width)
        depth_end = min(projected_volume.shape[2], depth_center + half_width + 1)
        display_mask[:, :, :depth_start] = 0
        display_mask[:, :, depth_end:] = 0
        display_crop_mask[:, :, :depth_start] = 0
        display_crop_mask[:, :, depth_end:] = 0

    mip_image, mip_mask, mip_coords = get_MIP(
        projected_volume,
        slice_index=slice_index,
        slice_width=slice_width,
        axis=2,
        mask=display_mask,
        coords_voxel=projected_coords_voxel,
    )
    _, mip_crop_mask = get_MIP(
        projected_volume,
        slice_index=slice_index,
        slice_width=slice_width,
        axis=2,
        mask=display_crop_mask,
    )
    true_length_mm = float(np.linalg.norm(np.diff(centerline_world, axis=0), axis=1).sum())
    metrics = _projected_centerline_metrics(
        projected_coords_world,
        true_length_mm,
    )
    return {
        'volume': projected_volume,
        'mask': projected_mask,
        'mip': apply_window(mip_image, level=window_level, width=window_width),
        'mip_mask': mip_mask,
        'mip_crop_mask': mip_crop_mask,
        'mip_coords_pixel': mip_coords,
        'coords_voxel': projected_coords_voxel,
        'rotation': rotation,
        'voxel_rotation': voxel_rotation,
        'slice_index': slice_index,
        'slice_width': slice_width,
        **metrics,
    }


def make_best_plane_segment_mip(ct_data, mask_data, affine, centerline_world,
                                fit_start, fit_end, crop_mask_data=None,
                                slice_extent_mask_data=None,
                                window_level=200,
                                window_width=800):
    """Fit a best plane to one centerline segment and make a focused MIP."""
    if crop_mask_data is None:
        crop_mask_data = mask_data
    if slice_extent_mask_data is None:
        slice_extent_mask_data = mask_data
    encoded_mask = (
        (np.asarray(mask_data) > 0).astype(np.uint8)
        + 2 * (np.asarray(crop_mask_data) > 0).astype(np.uint8)
        + 4 * (np.asarray(slice_extent_mask_data) > 0).astype(np.uint8)
    )
    fit_coords = centerline_world[fit_start:fit_end]
    volume, projected_encoded_mask, coords_voxel, rotation = get_optimal_view(
        centerline_world,
        ct_data,
        encoded_mask,
        affine,
        fit_coords_world=fit_coords,
        return_rotation=True,
    )
    projected_encoded_mask = np.asarray(projected_encoded_mask, dtype=np.uint8)
    projected_mask = (projected_encoded_mask & 1).astype(np.uint8)
    projected_crop_mask = ((projected_encoded_mask & 2) > 0).astype(np.uint8)
    projected_extent_mask = ((projected_encoded_mask & 4) > 0).astype(np.uint8)
    segment_voxels = coords_voxel[fit_start:fit_end]
    z_values = segment_voxels[:, 2]
    slice_index = float((np.min(z_values) + np.max(z_values)) / 2.0)
    slice_width = max(1, int(np.ceil(np.max(z_values) - np.min(z_values) + 1)))
    mip_image, mip_mask, mip_coords = get_MIP(
        volume,
        slice_index=slice_index,
        slice_width=slice_width,
        axis=2,
        mask=projected_mask,
        coords_voxel=coords_voxel,
    )
    _, mip_crop_mask = get_MIP(
        volume,
        slice_index=slice_index,
        slice_width=slice_width,
        axis=2,
        mask=projected_crop_mask,
    )
    angle_info = rotation_to_cardiac_view(rotation)
    return {
        'volume': volume,
        'mask': projected_mask,
        'mip': apply_window(mip_image, level=window_level, width=window_width),
        'mip_mask': mip_mask,
        'mip_crop_mask': mip_crop_mask,
        'mip_coords_pixel': mip_coords,
        'coords_voxel': coords_voxel,
        'rotation': rotation,
        'slice_index': slice_index,
        'slice_width': slice_width,
        'angle_info': angle_info,
    }


def rotate_mip_ccw90(mip_image, mip_mask, coords_pixel):
    """Rotate an axis-2 MIP counter-clockwise and transform pixel points."""
    _, original_width = np.asarray(mip_mask).shape
    mip_image = np.rot90(mip_image, k=1)
    mip_mask = np.rot90(mip_mask, k=1)
    coords_pixel = np.asarray(coords_pixel, dtype=float)
    rotated_coords = np.column_stack([
        original_width - 1.0 - coords_pixel[:, 1],
        coords_pixel[:, 0],
    ])
    return mip_image, mip_mask, rotated_coords


def rotate_mip_180(mip_image, mip_mask, coords_pixel):
    """Rotate a MIP clockwise or counter-clockwise by 180 degrees."""
    height, width = np.asarray(mip_mask).shape
    mip_image = np.rot90(mip_image, k=2)
    mip_mask = np.rot90(mip_mask, k=2)
    coords_pixel = np.asarray(coords_pixel, dtype=float)
    rotated_coords = np.column_stack([
        height - 1.0 - coords_pixel[:, 0],
        width - 1.0 - coords_pixel[:, 1],
    ])
    return mip_image, mip_mask, rotated_coords


def crop_projection_to_mask(projection, padding_pixels=24):
    """Crop only display arrays to the mask bounding box and retain coordinates."""
    mask = np.asarray(
        projection.get('mip_crop_mask', projection['mip_mask'])
    ) > 0
    rows, cols = np.where(mask)
    coords = np.asarray(projection['mip_coords_pixel'], dtype=float)
    if len(coords) > 0:
        rows = np.r_[rows, np.floor(coords[:, 0]).astype(int)]
        cols = np.r_[cols, np.floor(coords[:, 1]).astype(int)]
    if len(rows) == 0:
        return projection

    row_min = max(0, int(rows.min()) - padding_pixels)
    row_max = min(mask.shape[0], int(rows.max()) + padding_pixels + 1)
    col_min = max(0, int(cols.min()) - padding_pixels)
    col_max = min(mask.shape[1], int(cols.max()) + padding_pixels + 1)

    projection['mip'] = projection['mip'][row_min:row_max, col_min:col_max]
    projection['mip_mask'] = projection['mip_mask'][row_min:row_max, col_min:col_max]
    projection['mip_coords_pixel'] = (
        projection['mip_coords_pixel'] - np.array([row_min, col_min])
    )
    projection['mip_crop_bounds'] = (row_min, row_max, col_min, col_max)
    return projection


def find_max_curvature_index(points, edge_margin=8):
    """Return the strongest interior curvature location along a centerline."""
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return 0
    first_derivative = np.gradient(points, axis=0)
    second_derivative = np.gradient(first_derivative, axis=0)
    cross_term = np.cross(first_derivative, second_derivative)
    denominator = np.linalg.norm(first_derivative, axis=1) ** 3
    curvature = np.linalg.norm(cross_term, axis=1) / np.maximum(denominator, 1e-8)
    margin = min(edge_margin, max(0, len(points) // 4))
    if len(points) - 2 * margin <= 0:
        return int(np.argmax(curvature))
    interior = curvature[margin:len(points) - margin]
    return int(margin + np.argmax(interior))


def restrict_mask_to_centerline_tail(mask, centerline_world, affine, start_index):
    """Keep bilateral mask voxels within the z extent of the centerline tail."""
    centerline_voxel = nib.affines.apply_affine(
        np.linalg.inv(affine), centerline_world[start_index:]
    )
    if len(centerline_voxel) == 0:
        return mask
    z_min = int(np.clip(np.floor(np.min(centerline_voxel[:, 2])), 0, mask.shape[2] - 1))
    z_max = int(np.clip(np.ceil(np.max(centerline_voxel[:, 2])), 0, mask.shape[2] - 1))
    tail_mask = np.zeros_like(mask)
    tail_mask[:, :, min(z_min, z_max):max(z_min, z_max) + 1] = mask[
        :, :, min(z_min, z_max):max(z_min, z_max) + 1
    ]
    return tail_mask


def restrict_mask_to_centerline_range(mask, centerline_world, affine,
                                      start_index, end_index, padding_voxels=2):
    """Keep mask voxels inside a padded 3D bounding box for one centerline segment."""
    centerline_voxel = nib.affines.apply_affine(
        np.linalg.inv(affine), centerline_world[start_index:end_index]
    )
    if len(centerline_voxel) == 0:
        return np.zeros_like(mask)
    lower = np.floor(centerline_voxel.min(axis=0)).astype(int) - padding_voxels
    upper = np.ceil(centerline_voxel.max(axis=0)).astype(int) + padding_voxels + 1
    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, np.asarray(mask.shape))
    segment_mask = np.zeros_like(mask)
    segment_mask[
        lower[0]:upper[0], lower[1]:upper[1], lower[2]:upper[2]
    ] = mask[
        lower[0]:upper[0], lower[1]:upper[1], lower[2]:upper[2]
    ]
    return segment_mask

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Run the stenosis detection pipeline")
    parser.add_argument("--input_img_dir", type=str, required=True, help="Path to the input directory containing the coronary/pelvic artery data")
    parser.add_argument("--input_mask_dir", type=str, required=True, help="Path to the input directory containing the coronary/pelvic artery data")
    parser.add_argument("--input_IPA_mask_dir", type=str, help="Path to the input directory containing the IPA masks for pelvic artery data (optional, only needed if --enable_IPA_search is set)")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output directory where results will be saved")
    
    parser.add_argument("--mode", type=str, choices=["pelvic"], default="pelvic")
    parser.add_argument("--enable_IPA_search", action="store_true", default=True)
    parser.add_argument("--select_threshold_ratio", type=float, default=0.3, help="Threshold ratio for selecting paths")
    parser.add_argument("--use_IPA_mask_only", action="store_true", help="Whether to use only the IPA mask for path extraction (ignoring the main vessel mask)")
    parser.add_argument("--skeletonize_mode", type=str, choices=["skimage", "kimimaro", "skeletor"],
                         default="skimage", help="Method for skeletonization of the vessel mask")
    parser.add_argument("--skeletor_method", type=str, choices=["wavefront", "vertex_cluster", "tangent_ball", "edge_collapse", "teasar"], default="wavefront", help="Skeletonization method to use when --skeletor is selected")

    # CT window determination
    # default: [-200, 800] HU, i.e. window_level=300, window_width=500
    parser.add_argument("--window_level", type=int, default=200, help="Window level for CT intensity windowing")
    parser.add_argument("--window_width", type=int, default=800, help="Window width for CT intensity windowing")

    # Mask processing: Intensity-based filtering on/off and threshold & single component
    parser.add_argument("--refine_mask", action="store_true", help="Whether to apply intensity-based filtering to refine the mask")
    parser.add_argument("--refine_threshold_ratio", type=float, default=0.4, help="Threshold ratio for intensity-based mask refinement (relative to center pixel HU)")
    # parser.add_argument("--single_component", action="store_true", help="Whether to select only the single connected component containing the center point in each slice after mask refinement") # set to always true

    # Path finding parameters
    parser.add_argument("--smooth_path", action="store_true", help="Whether to apply smoothing to the extracted vessel paths")
    parser.add_argument("--min_path_length", type=int, default=20, help="Minimum length of paths to keep (in number of points)")
    # parser.add_argument("--extend_step_max", type=int, default=1, help="Maximum number of steps to extend from endpoints when building paths")
    # parser.add_argument("--dedup_proximity", type=float, default=5.0, help="Proximity threshold (in mm) for deduplicating similar paths")

    parser.add_argument("--tangent_smooth_window", type=int, default=11, help="Window size for smoothing the tangent vectors along the vessel path")
    parser.add_argument("--frame_smooth_window", type=int, default=11, help="Window size for smoothing the Frenet-Serret frames along the vessel path, aka normal & binormal vectors")

    # Straightening parameters
    parser.add_argument("--resample_spacing", type=float, default=0.5, help="Spacing for resampling (mm between slices)")
    parser.add_argument("--cross_section_radius", type=float, default=10.0, help="Radius for cross-section extraction (mm)")
    parser.add_argument("--cross_section_radius_cpr", type=float, default=32.0, help="Radius for cross-section extraction (mm)")
    parser.add_argument("--output_plane_size", nargs=2, type=int, default=(128, 128), help="Size of the output plane (pixels)")
    parser.add_argument("--interp_mode", type=str, default='nearest', help="Interpolation mode")
    parser.add_argument("--interp_order", type=int, default=1, help="Interpolation order")

    # Multiple angle
    parser.add_argument("--angles_deg_interval", type=int, default=30, help="Angle interval in degrees for multi-angle analysis")

    # Diameter smoothing setting
    parser.add_argument("--diameter_smoothing", action="store_true", help="Whether to apply smoothing to the measured diameter along the vessel")
    parser.add_argument("--diameter_smooth_window", type=int, default=5, help="Window size for smoothing the measured diameter along the vessel")
    parser.add_argument("--diameter_smooth_polyorder", type=int, default=3, help="Polynomial order for smoothing the measured diameter along the vessel")
    
    parser.add_argument("--predict_diameter_mode", type=str, 
                        choices=['piecewise_linear', 'local_maximum', 'linear_regression'], #, 'smooth'], 
                        default='piecewise_linear', help="Method for predicting reference diameter along the vessel")
    parser.add_argument("--predict_diameter_local_maximum_iter", type=int, default=2, help="Number of iterations for local maximum diameter prediction (only used if --predict_diameter_mode is set to 'local_maximum')")

    # Stenosis threshold setting
    parser.add_argument("--stenosis_threshold_ratio", type=float, default=0.5, help="Threshold ratio for stenosis detection (relative to reference diameter)")

    # Optimal view search parameters
    parser.add_argument("--num_candidates", type=int, default=1, help="Number of candidate planes to search for optimal view")
    parser.add_argument("--max_angle_deg", type=float, default=0.0, help="Maximum angle (in degrees) to rotate the plane normal for optimal view search")
    parser.add_argument(
        "--best_fit_segments",
        action="store_true",
        help="Use a separately fitted best plane for each oblique segment; otherwise use the fixed clinical angle.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Generate the interactive multi-angle HTML dashboard; otherwise stop after static images.",
    )

    parser.add_argument("--debug", action="store_true", help="Enable debug mode to visualize intermediate steps of the pipeline")
    parser.add_argument("--debug_fn", type=str, default="CVAI_Train_06_2348550.nii.gz", help="Filename to use in debug mode (should be present in the input directories)")
    parser.add_argument("--debug_all", action="store_true", help="Whether to run all cases in debug mode (visualizing each one), or just the specified debug_fn case")

    args = parser.parse_args()
    args.mode = "pelvic"
    args.enable_IPA_search = True
    args.debug = args.debug or args.debug_all

    if isinstance(args.cross_section_radius, (int, float)):
        args.cross_section_radius = [args.cross_section_radius] * 2
    if isinstance(args.cross_section_radius_cpr, (int, float)):
        args.cross_section_radius_cpr = [args.cross_section_radius_cpr] * 2
    if isinstance(args.output_plane_size, (int, float)):
        args.output_plane_size = [args.output_plane_size] * 2

    print(args, flush=True)
    
    print(f"Running stenosis detection pipeline with input: {args.input_img_dir} and {args.input_mask_dir}, output: {args.output_dir}, and mode: {args.mode}", flush=True)
    
    ct_files = sorted([os.path.join(args.input_img_dir, f) for f in os.listdir(os.path.join(args.input_img_dir)) if f.endswith(".nii.gz")])
    mask_files = sorted([os.path.join(args.input_mask_dir, f) for f in os.listdir(os.path.join(args.input_mask_dir)) if f.endswith(".nii.gz")])
    IPA_mask_files = sorted([os.path.join(args.input_IPA_mask_dir, f) for f in os.listdir(os.path.join(args.input_IPA_mask_dir)) if f.endswith(".nii.gz")])
    print(f"Found {len(ct_files)} CT files, {len(mask_files)} mask files, and {len(IPA_mask_files)} IPA mask files.", flush=True)

    for ct_file, mask_file, IPA_mask_file in zip(ct_files, mask_files, IPA_mask_files):
        save_dir = os.path.join(args.output_dir, os.path.basename(mask_file).replace(".nii.gz", ""))
        os.makedirs(save_dir, exist_ok=True)
        print(f"Processing CT: {ct_file} with mask: {mask_file} and IPA mask: {IPA_mask_file}", flush=True)

        # 1. Load CT and mask, apply windowing, and skeletonize
        mask_nii = nib.load(mask_file)
        ct_nii = nib.load(ct_file)
        IPA_mask_nii = nib.load(IPA_mask_file)
        print("Data loaded", flush=True)
        ct_affine = ct_nii.affine
        mask_affine = mask_nii.affine
        IPA_mask_affine = IPA_mask_nii.affine

        mask_data = np.asarray(mask_nii.dataobj, dtype=np.uint8)
        ct_data = np.asarray(ct_nii.dataobj, dtype=np.float32)
        IPA_mask_data = np.asarray(IPA_mask_nii.dataobj, dtype=np.uint8)
        
        del mask_nii, ct_nii, IPA_mask_nii # free memory
        gc.collect()

        print("Data converted to numpy arrays", flush=True)
        
        # Mask union
        if args.use_IPA_mask_only:
            binary_mask = (IPA_mask_data > 0).astype(np.uint8) # ensure binary
        else:
            print("mask_data sum before union:", mask_data.sum(), mask_data.shape, flush=True)
            print("IPA_mask_data sum before union:", IPA_mask_data.sum(), IPA_mask_data.shape, flush=True)
            binary_mask = np.maximum(mask_data, IPA_mask_data).astype(np.uint8) 
            # binary_mask = np.zeros_like(mask_data, dtype=np.uint8)
            # np.add(mask_data, IPA_mask_data, out=binary_mask)
            print("binary_mask sum after union:", binary_mask.sum(), flush=True)
        print("Mask union completed", flush=True)

        start_time = time.time()
        mask_data = binary_fill_holes(mask_data)
        print("Mask morphological processing completed in", time.time() - start_time, "seconds", flush=True)

        IPA_mask_data_thresholded = IPA_mask_data.astype(np.uint8) 
        # skip thresholding for now since it may remove too many small segments, and we will rely on skeletonization to filter out irrelevant branches
        print("IPA_mask_data sum before processing:", IPA_mask_data.sum(), flush=True)
        
        x_center = IPA_mask_data.shape[0] // 2
        labeled, n_labeled = label(IPA_mask_data_thresholded.astype(np.uint32), structure=np.ones((3,3,3)))
        left_half, right_half = np.zeros_like(IPA_mask_data_thresholded), np.zeros_like(IPA_mask_data_thresholded)
        for i in range(1, n_labeled+1):
            component = (labeled == i)
            if component.sum() == 0:
                continue
            x_mean = np.mean(np.where(component)[0])
            if x_mean >= IPA_mask_data_thresholded.shape[0] // 2:
                left_half[component] = 1
            else:
                right_half[component] = 1
        left_largest = left_half # get_largest_component(left_half)
        right_largest = right_half # get_largest_component(right_half)
        IPA_mask_data_processed = np.maximum(left_largest, right_largest).astype(np.uint8)

        print("Left largest: shape", left_largest.shape, "sum", left_largest.sum(), flush=True)
        print("Right largest: shape", right_largest.shape, "sum", right_largest.sum(), flush=True)
        print("IPA_mask_data_processed: shape", IPA_mask_data_processed.shape, "sum", IPA_mask_data_processed.sum(), flush=True)

        print("Start skeletonize", flush=True)
        if args.skeletonize_mode == "skimage":
            skeleton = skeletonize(binary_mask)
            skeleton_points = np.argwhere(skeleton > 0)
        elif args.skeletonize_mode == "kimimaro":
            skeleton = kimimaro_skeletonize(binary_mask.astype(np.int32))
            skeleton = skeleton[1]
            skeleton_points = np.array(skeleton.vertices)
            print("skeleton_points", skeleton_points.shape, flush=True)

        print("CT shape:", ct_data.shape, flush=True)
        print("CT min:", ct_data.min(), "max:", ct_data.max(), "mean:", ct_data.mean(), flush=True)
        print("Affine:", ct_affine, flush=True)
        print("Mask shape:", mask_data.shape, flush=True)

        if type(skeleton) == np.ndarray:
            print("Skeleton shape:", skeleton.shape, flush=True)
        else:
            print("Skeleton:", skeleton, flush=True)
        print("Number of skeleton points:", len(skeleton_points), flush=True)

        # Shared 3D visualization inputs for both debug and non-debug paths.
        ipa_xyzs_view = np.argwhere(IPA_mask_data_processed > 0)
        if len(ipa_xyzs_view) > 10000:
            ipa_indices = np.random.choice(ipa_xyzs_view.shape[0], 10000, replace=False)
            ipa_xyzs_view = ipa_xyzs_view[ipa_indices]
        ipa_mask_points_world = nib.affines.apply_affine(mask_affine, ipa_xyzs_view)
        del ipa_xyzs_view # free memory

        skeleton_points_world = nib.affines.apply_affine(mask_affine, skeleton_points)
        if len(skeleton_points_world) > 10000:
            skeleton_points_world = skeleton_points_world[::10]
            
        global_xyzs_view = np.argwhere(mask_data > 0)
        if len(global_xyzs_view) > 10000:
            global_indices = np.random.choice(global_xyzs_view.shape[0], 10000, replace=False)
            global_xyzs_view = global_xyzs_view[global_indices]
        mask_points_world = nib.affines.apply_affine(mask_affine, global_xyzs_view)

        # 2. Build graph from skeleton
        if args.skeletonize_mode == "kimimaro" or args.skeletonize_mode == "skeletor":
            G = build_graph_from_dict_skeleton(skeleton)
        else:
            G = build_graph(skeleton)
        print("Graph built with", G.number_of_nodes(), "nodes and", G.number_of_edges(), "edges.")

        G = collapse_junction_clusters(G, min_cluster_size=4)
        G = remove_small_cycles(G) # remove small triangles that may be caused by noise in skeletonization, which can create spurious junctions
        
        endpoints = [node for node in G.nodes if G.degree(node) == 1]
        junctions = [node for node in G.nodes if G.degree(node) > 2]
        print("Number of endpoints:", len(endpoints))
        print("Number of junctions:", len(junctions))

        # deduped_junctions = deduplicate_bifurcations_graph(junctions, G)
        ## Remove short appendages from the skeleton and update the graph
        # G_new, filtered_endpoints, filtered_junctions = remove_short_appendages(
        #     endpoints, junctions, G, min_branch_len=10
        # )
        G_new = G
        filtered_endpoints = endpoints
        filtered_junctions = junctions

        print(f"Filtered endpoints: {len(endpoints)} -> {len(filtered_endpoints)}")
        # print(f"Filtered junctions after appendage pruning: {len(deduped_junctions)} -> {len(filtered_junctions)}")
        print(f"Graph after pruning: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

        # Rebuild skeleton points from the pruned graph
        pruned_skeleton_voxels = np.array(list(G.nodes))
        pruned_skeleton_points_world = nib.affines.apply_affine(mask_affine, pruned_skeleton_voxels)

        # Downsample for visualization if needed
        if len(pruned_skeleton_points_world) > 10000:
            pruned_skeleton_points_world = pruned_skeleton_points_world[::10]
        
        if args.debug:
            print(f"Pruned skeleton: {len(pruned_skeleton_voxels)} voxels")
            print(f"Original skeleton: {len(skeleton_points)} voxels")
            print(f"Removed: {len(skeleton_points) - len(pruned_skeleton_voxels)} voxels")

            # Visualize the pruned skeleton tree with filtered endpoints and junctions
            if (len(filtered_junctions))>0:
                filtered_junctions_world = nib.affines.apply_affine(mask_affine, filtered_junctions)
            if (len(filtered_endpoints))>0:
                filtered_endpoints_world = nib.affines.apply_affine(mask_affine, filtered_endpoints)

        # 3. Path finding and smoothing-
        vessel_segments = extract_non_overlapping_segments(G_new, filtered_endpoints, filtered_junctions)
        print(f"Find {len(vessel_segments)} segments:")
        SG = build_segment_graph(vessel_segments) # to form neighbor relationships!!
        print(f"Segment graph has {SG.number_of_nodes()} nodes and {SG.number_of_edges()} edges.")

        select_threshold_ratio = args.select_threshold_ratio

        # for label_idx in largest_labels:
        for label_idx, IPA_mask_half in zip(["Left", "Right"], [left_largest, right_largest]):
            paths = []
            new_skeleton = np.zeros(binary_mask.shape)
            new_endpoints, new_junctions = set(), set()

            IPA_oneside_mask = IPA_mask_half
            print(f"Label {label_idx} size: {IPA_oneside_mask.sum()}", flush=True)
            
            selected_segments = []
            for i, segment in enumerate(vessel_segments):
                coords = segment['path']
                coords_in_IPA = []
                for coord in coords:
                    x, y, z = int(coord[0]), int(coord[1]), int(coord[2])
                    if IPA_oneside_mask[x,y,z] > 0:
                        coords_in_IPA.append(coord)
                overlap_ratio = len(coords_in_IPA) / max(len(coords),1)

                if overlap_ratio >= select_threshold_ratio:
                    selected_segments.append(i)
                    for pt in [segment['start'], segment['end']]:
                        if pt in filtered_endpoints:
                            new_endpoints.add(pt)
                        elif pt in filtered_junctions:
                            new_junctions.add(pt)
                        else:
                            print("???", pt, flush=True)

            new_vessel_segments = [vessel_segments[i] for i in selected_segments]
            new_endpoints = list(new_endpoints)
            new_junctions = list(new_junctions)
            print("New endpoints:", len(new_endpoints), flush=True)
            print("New junctions:", len(new_junctions), flush=True)

            SG = build_segment_graph(new_vessel_segments)
            print(f"Build SG with {len(SG.nodes)} nodes and {len(SG.edges)} edges from {len(new_vessel_segments)} segments for label {label_idx}", flush=True)

            paths = extract_paths_from_segments(SG, new_vessel_segments, new_endpoints, new_junctions, 
                                                mask_affine, min_path_length=args.min_path_length, smooth_path=args.smooth_path)
            # only extract endpoints to endpoints
            paths = sorted(paths, key=lambda x: len(x['path']))[::-1]
            print(f"Extract {len(paths)} paths for label {label_idx}.", flush=True)
            if len(paths) == 0:
                print(f"No paths extracted for label {label_idx}, skipping.", flush=True)
                continue
            
            paths, main_vessel = mark_path_classification(paths) # only for visualization
            # binary_mask = IPA_mask_data_processed
            # selected_vessels = paths
            # selected_vessel = paths[0]
            # main_vessel = paths[0]

            selected_vessels = select_vessels_from_mask(paths, IPA_oneside_mask, mask_affine, threshold_ratio=0.9)
            if len(selected_vessels) == 0:
                print(f"No vessels overlap the {label_idx} IPA mask after path selection, skipping.", flush=True)
                continue
            selected_vessel = max(selected_vessels, key=lambda x: len(x['path'])) # longest path among the selected vessels
            print(f"Selected {len(selected_vessels)} vessels for label {label_idx}, longest path has {len(selected_vessel['path'])} points", flush=True)

            IPA_oneside_mask, component_count, overlapping_component_count = retain_components_overlapping_path(
                IPA_oneside_mask,
                selected_vessel['path'],
            )
            print(
                f"Filtered {label_idx} segmentation components by selected path: "
                f"{overlapping_component_count}/{component_count} retained, "
                f"mask voxels={int(IPA_oneside_mask.sum())}",
                flush=True,
            )
            if overlapping_component_count == 0:
                print(f"Selected path does not overlap any {label_idx} segmentation component, skipping.", flush=True)
                continue

            # 5. Coordinate frame generation for selected vessel
            smoothed_coords_world = selected_vessel['smoothed_path_world']
            smoothed_coords_voxel = nib.affines.apply_affine(
                np.linalg.inv(mask_affine), smoothed_coords_world
            )
            if smoothed_coords_voxel[0, 2] > smoothed_coords_voxel[-1, 2]:
                smoothed_coords_world = smoothed_coords_world[::-1].copy()
            vessel_frames, max_error = generate_frames_for_vessel(
                smoothed_coords_world,
                tangent_smoothing=True, frame_smoothing=True,
                tangent_smooth_window=args.tangent_smooth_window, 
                frame_smooth_window=args.frame_smooth_window
            )
            print(f"Generate {len(vessel_frames)} frames for the selected vessel")
            print(f"Max orthogonality error (dot product): {max_error:.4f}")

            print(f"Total frames: {len(vessel_frames)}")

            # 6. Straighten vessel and generate cross-sectional planes
            resample_spacing = args.resample_spacing
            cross_section_radius = args.cross_section_radius
            output_plane_size = tuple(args.output_plane_size)
            interp_mode = args.interp_mode
            interp_order = args.interp_order

            print(f"Straightening configs:")
            print(f"    Resample spacing: {resample_spacing} mm")
            print(f"    Cross-section radius: {cross_section_radius} mm")
            print(f"    Output plane size: {output_plane_size} pixels")
            print(f"    Interpolation mode: {interp_mode}")

            if len(selected_vessel['junctions_in_path'])>0:
                junctions_in_path_world = nib.affines.apply_affine(
                    mask_affine, selected_vessel['junctions_in_path']
                )
                junction_indices = find_closest_indices(junctions_in_path_world, smoothed_coords_world)
                junction_indices = junction_indices.astype(np.float32) * resample_spacing
            else:
                junction_indices = []
            print("junction_indices", junction_indices, flush=True)
            
            ## (2) Longitudinal MPR with diameter calculation
            # Extract boundaries and compute measurements
            res = get_straightened_volume(
                smoothed_coords_world, ct_data, IPA_oneside_mask, vessel_frames, 
                args, ct_affine, junction_indices,
            )
            straightened_volume, straightened_mask = res['straightened_volume'], res['straightened_mask']
            s_top_mm, s_bot_mm, x_b, y_mm = res['s_top_mm'], res['s_bot_mm'], res['x_b'], res['y_mm']
            measured_diameter_raw = res['measured_diameter_raw']
            measured_diameter = res['measured_diameter']
            predicted_diameter = res['predicted_diameter']
            percent_stenosis = res['percent_stenosis']
            stenosis_level_masks = classify_stenosis_levels(percent_stenosis)

            print(f"Straightened volume shape: {straightened_volume.shape}, min: {straightened_volume.min()}, max: {straightened_volume.max()}", flush=True)
            print(f"Straightened mask shape: {straightened_mask.shape} with {straightened_mask.sum()} voxels", flush=True)

            # 7. Interactive visualization (save as html using pickle)
            volume = straightened_volume
            mask = straightened_mask
            axis_mm = np.linspace(-cross_section_radius[1], cross_section_radius[1], output_plane_size[1])

            # Prepare data for visualization
            init_idx = volume.shape[0] // 2
            center_point = (output_plane_size[0] // 2, output_plane_size[1] // 2)

            # Create interactive viewer (Plotly slider)
            # ct_frames = [apply_window(volume[i], level=args.window_level, width=args.window_width)
            #               for i in range(volume.shape[0])]
            # mask_frames = [mask[i] for i in range(mask.shape[0])]

            # fig = make_subplots(
            #     rows=1, cols=2,
            #     subplot_titles=(
            #         f"Straightened CT @ Slice {init_idx}",
            #         "Straightened CT + Refined Mask"
            #     )
            # )
            # fig.add_trace(go.Heatmap(z=ct_frames[init_idx], colorscale='Gray', showscale=False), row=1, col=1)
            # fig.add_trace(go.Scatter(x=[center_point[1]], y=[center_point[0]],
            #         mode='markers', marker=dict(size=6, color='red', line=dict(color='white', width=1)),
            #         showlegend=False
            #     ), row=1, col=1)
            # fig.add_trace(go.Scatter(x=[center_point[1]], y=[center_point[0]],
            #         mode='markers', marker=dict(size=6, color='red', line=dict(color='white', width=1)),
            #         showlegend=False
            #     ), row=1, col=2)
            # fig.add_trace(go.Heatmap(z=ct_frames[init_idx], colorscale='Gray', showscale=False), row=1, col=2)
            # fig.add_trace(go.Heatmap(z=mask_frames[init_idx], 
            #         colorscale='Reds', showscale=False,
            #         opacity=0.5, zmin=0, zmax=1
            #     ), row=1, col=2)

            # frames = []
            # for idx in range(volume.shape[0]):
            #     position_mm = idx * resample_spacing
            #     frames.append(go.Frame(
            #         name=str(idx),
            #         data=[
            #             go.Heatmap(z=ct_frames[idx], colorscale='Gray', showscale=False),
            #             go.Heatmap(z=ct_frames[idx], colorscale='Gray', showscale=False),
            #             go.Heatmap(z=mask_frames[idx], colorscale='Reds', showscale=False, opacity=0.5, zmin=0, zmax=1),
            #         ],
            #         traces=[0, 2, 3],
            #         layout=go.Layout(
            #             title_text=f"Slice {idx}/{volume.shape[0]-1} | Position: {position_mm:.1f} mm"
            #         )
            #     ))
            # fig.frames = frames

            # slider_steps = [
            #     {
            #         'args': [[str(idx)], {'frame': {'duration': 0, 'redraw': True}, 'mode': 'immediate'}],
            #         'label': str(idx),
            #         'method': 'animate'
            #     }
            #     for idx in range(volume.shape[0])
            # ]

            # fig.update_layout(
            #     title=f"Slice {init_idx}/{volume.shape[0]-1} | Position: {init_idx * resample_spacing:.1f} mm",
            #     sliders=[{'active': init_idx,
            #                 'currentvalue': {'prefix': 'Slice Index: '}, 'steps': slider_steps,
            #                 'x': 0.12, 'len': 0.76, 'y': 0,'pad': {'t': 40}}],
            #     margin=dict(l=20, r=20, t=60, b=80),
            #     updatemenus=[{
            #         'type': 'buttons', 'showactive': False, 'x': 1.02, 'y': 0,
            #         'buttons': [
            #             {
            #                 'label': 'Play', 'method': 'animate',
            #                 'args': [None, {'frame': {'duration': 40, 'redraw': True}, 'fromcurrent': True}]
            #             },
            #             {
            #                 'label': 'Pause', 'method': 'animate',
            #                 'args': [[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate'}]
            #             }
            #         ]
            #     }]
            # )
            # fig.update_xaxes(visible=False)
            # fig.update_yaxes(visible=False, autorange='reversed')

            # save_path_viewer = os.path.join(save_dir, f"straightened_vessel_viewer_{label_idx}.html")
            # pio.write_html(fig, save_path_viewer, auto_open=False)
            # print("Saved straightened vessel viewer to", save_path_viewer, flush=True)

            # Create visualization
            init_idx = volume.shape[0] // 2
            center_point = (output_plane_size[0] // 2, output_plane_size[1] // 2)

            fig = make_subplots(
                rows=2,
                cols=2,
                row_heights=[0.62, 0.38],
                subplot_titles=(
                    f"Axial CT @ Slice {init_idx}",
                    "Axial CT + Refined Mask",
                    "Sagittal View with Stenosis Analysis",
                    "Vessel Diameter and Stenosis Profile"
                ),
                vertical_spacing=0.16,
                horizontal_spacing=0.08
            )

            ct_frames = [apply_window(volume[i], level=args.window_level, width=args.window_width)
                          for i in range(volume.shape[0])]
            mask_frames = [mask[i] for i in range(mask.shape[0])]
            diam_ymin = float(np.nanmin(np.r_[measured_diameter, predicted_diameter]))
            diam_ymax = float(np.nanmax(np.r_[measured_diameter, predicted_diameter]))
            x_pos_init = x_b[init_idx] if init_idx < len(x_b) else x_b[-1]
            sagittal = apply_window(volume[:, :, output_plane_size[1] // 2].T, level=args.window_level, width=args.window_width)
    
            fig.add_trace(go.Heatmap(z=ct_frames[init_idx], colorscale='Gray', showscale=False), row=1, col=1)
            fig.add_trace(
                go.Scatter(x=[center_point[1]], y=[center_point[0]], mode='markers', marker=dict(size=5, color='red'), showlegend=False),
                row=1, col=1
            )
            fig.add_trace(go.Heatmap(z=ct_frames[init_idx], colorscale='Gray', showscale=False), row=1, col=2)
            fig.add_trace(
                go.Heatmap(z=mask_frames[init_idx], colorscale='Reds', opacity=0.4, showscale=False, zmin=0, zmax=1),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=[center_point[1]], y=[center_point[0]], mode='markers', marker=dict(size=5, color='red'), showlegend=False),
                row=1, col=2
            )

            fig.add_trace(
                go.Heatmap(z=sagittal, x=x_b, y=axis_mm, 
                           colorscale='Gray', showscale=False, zmin=0, zmax=1),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=[x_pos_init, x_pos_init],
                    y=[axis_mm[0], axis_mm[-1]],
                    mode='lines',
                    line=dict(color='red', width=2, dash='dash'),
                    name='Current Slice'
                ),
                row=2, col=1
            )
            add_stenosis_boundary_traces(
                fig,
                x_b,
                s_top_mm,
                s_bot_mm,
                stenosis_level_masks,
                row=2,
                col=1,
                showlegend=True,
            )

            fig.add_trace(
                go.Scatter(
                    x=x_b,
                    y=measured_diameter_raw,
                    mode='lines',
                    line=dict(color='black', width=1),
                    name='Measured Diameter (raw)'
                ),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(
                    x=x_b,
                    y=measured_diameter,
                    mode='lines',
                    line=dict(color='blue', width=2),
                    name='Measured Diameter (smoothed)'
                ),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(
                    x=x_b,
                    y=predicted_diameter,
                    mode='lines',
                    line=dict(color='green', width=2, dash='dash'),
                    name='Predicted Diameter (piecewise linear)'
                ),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(
                    x=[x_pos_init, x_pos_init],
                    y=[diam_ymin, diam_ymax],
                    mode='lines',
                    line=dict(color='red', width=2, dash='dash'),
                    showlegend=False
                ),
                row=2, col=2
            )

            for idx in np.asarray(junction_indices, dtype=float):
                fig.add_vline(x=idx, row=2, col=1, line_color='orange', line_dash='dash', opacity=0.8)
                fig.add_vline(x=idx, row=2, col=2, line_color='orange', line_dash='dash', opacity=0.8)

            frames = []
            for idx in range(volume.shape[0]):
                x_pos = x_b[idx] if idx < len(x_b) else x_b[-1]
                frames.append(go.Frame(
                    name=str(idx),
                    data=[
                        go.Heatmap(z=ct_frames[idx], colorscale='Gray', showscale=False),
                        go.Heatmap(z=ct_frames[idx], colorscale='Gray', showscale=False),
                        go.Heatmap(z=mask_frames[idx], colorscale='Reds', opacity=0.4, showscale=False, zmin=0, zmax=1),
                        go.Scatter(x=[x_pos, x_pos], y=[axis_mm[0], axis_mm[-1]], mode='lines', line=dict(color='red', width=2, dash='dash')),
                        go.Scatter(x=[x_pos, x_pos], y=[diam_ymin, diam_ymax], mode='lines', line=dict(color='red', width=2, dash='dash')),
                    ],
                    traces=[0, 2, 3, 6, 16],
                    layout=go.Layout(title_text=f'Frame: {idx + 1} / {volume.shape[0]}')
                ))

            fig.frames = frames

            slider_steps = [
                {
                    'args': [[str(idx)], {'frame': {'duration': 0, 'redraw': True}, 'mode': 'immediate'}],
                    'label': str(idx),
                    'method': 'animate'
                }
                for idx in range(volume.shape[0])
            ]

            fig.update_layout(
                title=f'Frame: {init_idx + 1} / {volume.shape[0]}',
                sliders=[{
                    'active': init_idx,
                    'currentvalue': {'prefix': 'Frame: '},
                    'steps': slider_steps,
                    'x': 0.12,
                    'len': 0.76,
                    'y': 0,
                    'pad': {'t': 38}
                }],
                margin=dict(l=30, r=20, t=80, b=90)
            )
            fig.update_xaxes(visible=False, row=1, col=1)
            fig.update_yaxes(visible=False, autorange='reversed', row=1, col=1)
            fig.update_xaxes(visible=False, row=1, col=2)
            fig.update_yaxes(visible=False, autorange='reversed', row=1, col=2)

            # Keep both square MIP panels geometrically undistorted.
            fig.update_yaxes(scaleanchor='x', scaleratio=1, constrain='domain', row=1, col=1)
            fig.update_yaxes(scaleanchor='x3', scaleratio=1, constrain='domain', row=2, col=1)
            fig.update_xaxes(title_text='Vessel Length (mm)', row=2, col=1)
            fig.update_yaxes(title_text='Radial Distance (mm)', row=2, col=1)
            fig.update_xaxes(title_text='Vessel Length (mm)', row=2, col=2)
            fig.update_yaxes(title_text='Diameter (mm)', row=2, col=2)

            # save_path_analysis = os.path.join(save_dir, f"straightened_vessel_analysis_{label_idx}.html")
            # pio.write_html(fig, save_path_analysis, auto_open=False)
            # print("Saved vessel analysis visualization to", save_path_analysis, flush=True)

            # Print summary statistics
            print("\n📊 Vessel Analysis Summary:")
            print(f"   Starting point (voxel space): {selected_vessel['start']}, ending point (voxel space): {selected_vessel['end']}")
            print(f"   Mean measured diameter: {np.nanmean(measured_diameter):.2f} ± {np.nanstd(measured_diameter):.2f} mm")
            print(f"   Mean predicted diameter: {np.nanmean(predicted_diameter):.2f} ± {np.nanstd(predicted_diameter):.2f} mm")
            print(f"   Mean diameter-wise stenosis: {np.nanmean(percent_stenosis):.1f} ± {np.nanstd(percent_stenosis):.1f}%")

            ## (3) Multiple angle analysis
            # Multi-angle analysis configuration
            angles_deg_interval = args.angles_deg_interval
            angles_deg = list(range(0, 180, angles_deg_interval))
            angles_rad = [np.deg2rad(a) for a in angles_deg]

            # Precompute inverse affines for efficiencys
            inv_ct_aff = np.linalg.inv(ct_affine)
            inv_mask_aff = np.linalg.inv(mask_affine)

            rotated_views = []
            angle_measurements = []
            cross_section_root = os.path.join(save_dir, 'cross_sections', label_idx)
            os.makedirs(cross_section_root, exist_ok=True)
            print("Processing angles:", ", ".join([f"{a}°" for a in angles_deg]), flush=True)

            for angle_idx, theta in enumerate(angles_rad):
                # if args.debug:
                #     print(f"   Processing angle {angles_deg[angle_idx]}°...")

                res = get_straightened_volume(
                    smoothed_coords_world, ct_data, IPA_oneside_mask, vessel_frames, 
                    args, ct_affine, junction_indices,
                    theta=theta
                )
                volume_rotated, mask_volume_rotated = res['straightened_volume'], res['straightened_mask']
                s_top_mm_multi, s_bot_mm_multi, x_b_multi = res['s_top_mm'], res['s_bot_mm'], res['x_b']
                measured_diameter_multi_raw = res['measured_diameter_raw']
                measured_diameter_multi = res['measured_diameter']
                predicted_diameter_multi = res['predicted_diameter']
                percent_stenosis_multi = res['percent_stenosis']
                measured_area_multi_raw = res['measured_area_raw']
                measured_area_multi = res['measured_area']
                predicted_area_multi = res['predicted_area']
                percent_area_stenosis_multi = res['percent_area_stenosis']
                
                rotated_view = volume_rotated[:, volume_rotated.shape[1] // 2, :].T
                rotated_view = apply_window(rotated_view, level=args.window_level, width=args.window_width)
                rotated_views.append(rotated_view)
                rotated_mask = mask_volume_rotated[:, mask_volume_rotated.shape[1] // 2, :].T
                cross_section_paths = []
                cross_section_mask_paths = []
                cross_section_mask_data = []
                cross_section_shape = None
                if angle_idx == 0:
                    cross_section_views = np.clip(
                        apply_window(volume_rotated, level=args.window_level, width=args.window_width)[:, ::2, ::2] * 255.0,
                        0,
                        255,
                    ).astype(np.uint8)
                    cross_section_masks = np.asarray(mask_volume_rotated[:, ::2, ::2], dtype=np.uint8)
                    cross_section_mask_data = cross_section_masks.tolist()
                    angle_dir = os.path.join(cross_section_root, 'angle_000')
                    os.makedirs(angle_dir, exist_ok=True)
                    cross_section_shape = cross_section_views.shape[1:]
                    for slice_idx, (cross_section_image, cross_section_mask) in enumerate(
                        zip(cross_section_views, cross_section_masks)
                    ):
                        image_path = os.path.join(angle_dir, f"slice_{slice_idx:04d}.png")
                        mask_path = os.path.join(angle_dir, f"slice_{slice_idx:04d}_mask.png")
                        plt.imsave(image_path, cross_section_image, cmap='gray', vmin=0, vmax=255)
                        cross_section_outline = cross_section_mask.astype(bool) & ~binary_erosion(
                            cross_section_mask.astype(bool)
                        )
                        mask_rgba = np.zeros((*cross_section_mask.shape, 4), dtype=np.float32)
                        mask_rgba[:, :, 0] = 1.0
                        mask_rgba[:, :, 1] = 0.25
                        mask_rgba[:, :, 2] = 0.25
                        mask_rgba[:, :, 3] = cross_section_outline.astype(np.float32) * 0.9
                        plt.imsave(mask_path, mask_rgba)
                        cross_section_paths.append(image_file_to_data_uri(image_path))
                        cross_section_mask_paths.append(image_file_to_data_uri(mask_path))
                normals = vessel_frames[:, 1]
                binormals = vessel_frames[:, 2]
                b_rot = -np.sin(theta) * normals + np.cos(theta) * binormals
                boundary_top_world = smoothed_coords_world + b_rot * s_top_mm_multi[:, None]
                boundary_bottom_world = smoothed_coords_world + b_rot * s_bot_mm_multi[:, None]

                angle_measurements.append({
                    'angle_deg': angles_deg[angle_idx],
                    'angle_rad': float(theta),
                    'view': rotated_view,
                    'mask_view': rotated_mask,
                    'cross_section_paths': cross_section_paths,
                    'cross_section_mask_paths': cross_section_mask_paths,
                    'cross_section_masks': cross_section_mask_data,
                    'cross_section_shape': cross_section_shape,
                    'boundary_top_world': boundary_top_world,
                    'boundary_bottom_world': boundary_bottom_world,
                    'x_b': x_b_multi,
                    's_top_mm': s_top_mm_multi,
                    's_bot_mm': s_bot_mm_multi,
                    'measured_diameter_raw': measured_diameter_multi_raw,
                    'measured_diameter': measured_diameter_multi,
                    'predicted_diameter': predicted_diameter_multi,
                    'percent_stenosis': percent_stenosis_multi,
                    'measured_area_raw': measured_area_multi_raw,
                    'measured_area': measured_area_multi,
                    'predicted_area': predicted_area_multi,
                    'percent_area_stenosis': percent_area_stenosis_multi,
                })

            print("✅ Multi-angle analysis complete!")

            straightened_dir = os.path.join(save_dir, 'straightened_views')
            os.makedirs(straightened_dir, exist_ok=True)
            straightened_radial_radius = float(args.cross_section_radius[1])
            for measurement in angle_measurements:
                view_path = os.path.join(
                    straightened_dir,
                    f"dashboard_angle_{measurement['angle_deg']:03d}_{label_idx}.png",
                )
                plt.imsave(view_path, measurement['view'], cmap='gray', vmin=0, vmax=1)
                measurement['view_path'] = image_file_to_data_uri(view_path)
            for measurement in angle_measurements:
                straightened_path = os.path.join(
                    straightened_dir,
                    f"straightened_angle_{measurement['angle_deg']:03d}_{label_idx}.jpg",
                )
                image_extent = [
                    float(measurement['x_b'][0]),
                    float(measurement['x_b'][-1]),
                    straightened_radial_radius,
                    -straightened_radial_radius,
                ]
                fig, axes = plt.subplots(2, 1, figsize=(16, 7))
                axes[0].imshow(
                    measurement['view'], cmap='gray', aspect='auto',
                    extent=image_extent, origin='upper',
                )
                axes[0].set_title(
                    f"Straightened CT | angle {measurement['angle_deg']} deg | {label_idx}"
                )
                axes[1].imshow(
                    measurement['view'], cmap='gray', aspect='auto',
                    extent=image_extent, origin='upper',
                )
                axes[1].plot(measurement['x_b'], measurement['s_top_mm'], color='red', linewidth=1.0)
                axes[1].plot(measurement['x_b'], measurement['s_bot_mm'], color='red', linewidth=1.0)
                axes[1].set_title('Straightened CT + mask outline')
                for axis in axes:
                    axis.set_xlabel('Vessel length (mm)')
                    axis.set_ylabel('Radial distance (mm)')
                fig.tight_layout()
                fig.savefig(straightened_path, bbox_inches='tight', dpi=200)
                plt.close(fig)
                print(f"Saved straightened static view to {straightened_path}", flush=True)

            stretched_res_static = get_stretched_volume(
                smoothed_coords_world, ct_data, IPA_oneside_mask,
                args, ct_affine, theta=0,
            )
            stretched_static_path = os.path.join(save_dir, f"stretched_CPR_{label_idx}.jpg")
            stretched_static_view = stretched_res_static['stretched_volume_view']
            stretched_static_mask = stretched_res_static['stretched_mask_view']
            stretched_static_points = stretched_res_static['stretched_points']
            fig, axes = plt.subplots(2, 1, figsize=(12, 16))
            axes[0].imshow(stretched_static_view, cmap='gray', aspect='equal')
            axes[0].set_title('Stretched CPR')
            axes[1].imshow(stretched_static_view, cmap='gray', aspect='equal')
            axes[1].imshow(
                np.ma.masked_where(stretched_static_mask <= 0, stretched_static_mask),
                cmap='Reds', alpha=0.35, vmin=0, vmax=1, aspect='equal',
            )
            axes[1].plot(
                stretched_static_points[:, 0],
                stretched_static_points[:, 2],
                '.-', c='limegreen', markersize=1, linewidth=0.5,
            )
            axes[1].set_title('Stretched CPR + mask')
            for axis in axes:
                axis.axis('off')
            fig.tight_layout()
            fig.savefig(stretched_static_path, bbox_inches='tight', dpi=200)
            plt.close(fig)
            print(f"Saved stretched CPR static view to {stretched_static_path}", flush=True)

            diameter_worst_view = max(
                angle_measurements,
                key=lambda measurement: np.nanmax(measurement['percent_stenosis']),
            )
            area_worst_view = max(
                angle_measurements,
                key=lambda measurement: np.nanmax(measurement['percent_area_stenosis']),
            )
            print(
                f"Maximum diameter-wise stenosis: {np.nanmax(diameter_worst_view['percent_stenosis']):.1f}% "
                f"(angle {diameter_worst_view['angle_deg']}°, "
                f"position {diameter_worst_view['x_b'][np.nanargmax(diameter_worst_view['percent_stenosis'])]:.1f} mm)",
                flush=True,
            )
            print(
                f"Maximum area-wise stenosis: {np.nanmax(area_worst_view['percent_area_stenosis']):.1f}% "
                f"(angle {area_worst_view['angle_deg']}°, "
                f"position {area_worst_view['x_b'][np.nanargmax(area_worst_view['percent_area_stenosis'])]:.1f} mm)",
                flush=True,
            )

            # Multi-angle worst stenosis per cross section (slice)
            all_stenosis = np.stack([m['percent_stenosis'] for m in angle_measurements], axis=0)
            angles_array = np.array([m['angle_deg'] for m in angle_measurements], dtype=float)
            max_stenosis_per_slice = np.nanmax(all_stenosis, axis=0)
            worst_angle_idx_per_slice = np.nanargmax(all_stenosis, axis=0)
            # Only show worst angle where there is stenosis (>0%) to avoid random scattered dots on healthy sections
            worst_angle_per_slice = np.where(
                max_stenosis_per_slice > 0.0,
                angles_array[worst_angle_idx_per_slice],
                np.nan
            )
            ref_x = angle_measurements[0]['x_b']

            projection_side = 'RAO' if label_idx.lower() == 'right' else 'LAO'
            curvature_cut_idx = find_max_curvature_index(smoothed_coords_world)
            terminal_centerline_start = curvature_cut_idx
            terminal_centerline_world = smoothed_coords_world[terminal_centerline_start:]
            terminal_mip_mask = restrict_mask_to_centerline_tail(
                IPA_mask_data_processed,
                smoothed_coords_world,
                mask_affine,
                curvature_cut_idx,
            )
            terminal_projection = make_fixed_projection_mip(
                ct_data,
                terminal_mip_mask,
                ct_affine,
                smoothed_coords_world,
                crop_mask_data=IPA_oneside_mask,
                slice_extent_mask_data=terminal_mip_mask,
                cra_cau='CRA',
                cra_cau_deg=TERMINAL_CRA_CAU_DEG,
                window_level=args.window_level,
                window_width=args.window_width,
            )
            oblique_projection = make_fixed_projection_mip(
                ct_data,
                IPA_oneside_mask,
                ct_affine,
                smoothed_coords_world,
                rao_lao=projection_side,
                rao_lao_deg=FIXED_OBLIQUE_RAO_LAO_DEGS[0],
                cra_cau='CRA',
                cra_cau_deg=FIXED_OBLIQUE_CRA_CAU_DEGS[0],
                crop_mask_data=IPA_oneside_mask,
                slice_extent_mask_data=IPA_oneside_mask,
                window_level=args.window_level,
                window_width=args.window_width,
            )
            for projection_name, projection in (
                ('terminal', terminal_projection),
                ('fixed_oblique', oblique_projection),
            ):
                print(
                    f"{label_idx} {projection_name}: "
                    f"projected={projection['projected_length_mm']:.1f} mm, "
                    f"true={projection['true_length_mm']:.1f} mm, "
                    f"foreshortening={projection['foreshortening_pct']:.1f}%",
                    flush=True,
                )
            terminal_mip, terminal_mask, terminal_coords = rotate_mip_ccw90(
                terminal_projection['mip'],
                terminal_projection['mip_mask'],
                terminal_projection['mip_coords_pixel'],
            )
            terminal_projection['mip'] = terminal_mip
            terminal_projection['mip_mask'] = terminal_mask
            terminal_projection['mip_coords_pixel'] = terminal_coords
            terminal_projection['mip_crop_mask'] = np.rot90(
                terminal_projection['mip_crop_mask'], k=1
            )
            if label_idx.lower() == 'left':
                oblique_mip, oblique_mask, oblique_coords = rotate_mip_180(
                    oblique_projection['mip'],
                    oblique_projection['mip_mask'],
                    oblique_projection['mip_coords_pixel'],
                )
                oblique_projection['mip'] = oblique_mip
                oblique_projection['mip_mask'] = oblique_mask
                oblique_projection['mip_coords_pixel'] = oblique_coords
                oblique_projection['mip_crop_mask'] = np.rot90(
                    oblique_projection['mip_crop_mask'], k=2
                )
                oblique_projection['mip_rotated_180'] = True

            crop_projection_to_mask(terminal_projection, padding_pixels=24)
            crop_projection_to_mask(oblique_projection, padding_pixels=24)
            for projection, stem in (
                (terminal_projection, f'terminal_dashboard_{label_idx}'),
                (oblique_projection, f'oblique_dashboard_{label_idx}'),
            ):
                image_path = os.path.join(save_dir, f'{stem}.png')
                mask_path = os.path.join(save_dir, f'{stem}_mask.png')
                plt.imsave(image_path, projection['mip'], cmap='gray', vmin=0, vmax=1)
                mask_rgba = np.zeros((*projection['mip_mask'].shape, 4), dtype=np.float32)
                mask_rgba[:, :, 0] = 1.0
                mask_rgba[:, :, 1] = 0.25
                mask_rgba[:, :, 2] = 0.25
                mask_rgba[:, :, 3] = (projection['mip_mask'] > 0).astype(np.float32) * 0.45
                plt.imsave(mask_path, mask_rgba)
                projection['dashboard_image_path'] = image_file_to_data_uri(image_path)
                projection['dashboard_mask_path'] = image_file_to_data_uri(mask_path)

            oblique_segments = []
            for segment_idx in range(N_SEGMENTS):
                segment_start = (segment_idx * len(smoothed_coords_world)) // N_SEGMENTS
                segment_end = ((segment_idx + 1) * len(smoothed_coords_world)) // N_SEGMENTS
                segment_mask = restrict_mask_to_centerline_range(
                    IPA_oneside_mask,
                    smoothed_coords_world,
                    mask_affine,
                    segment_start,
                    segment_end,
                )
                if args.best_fit_segments:
                    segment_projection = make_best_plane_segment_mip(
                        ct_data,
                        segment_mask,
                        ct_affine,
                        smoothed_coords_world,
                        segment_start,
                        segment_end,
                        crop_mask_data=IPA_oneside_mask,
                        slice_extent_mask_data=segment_mask,
                        window_level=args.window_level,
                        window_width=args.window_width,
                    )
                else:
                    segment_projection = make_fixed_projection_mip(
                        ct_data,
                        segment_mask,
                        ct_affine,
                        smoothed_coords_world,
                        rao_lao=projection_side,
                        rao_lao_deg=FIXED_OBLIQUE_RAO_LAO_DEGS[segment_idx],
                        cra_cau='CRA' if FIXED_OBLIQUE_CRA_CAU_DEGS[segment_idx] >= 0 else 'CAU',
                        cra_cau_deg=abs(FIXED_OBLIQUE_CRA_CAU_DEGS[segment_idx]),
                        crop_mask_data=IPA_oneside_mask,
                        slice_extent_mask_data=segment_mask,
                        window_level=args.window_level,
                        window_width=args.window_width,
                    )
                    segment_projection['angle_info'] = {
                        'rao_lao': projection_side,
                        'rao_lao_deg': FIXED_OBLIQUE_RAO_LAO_DEGS[segment_idx],
                        'cra_cau': 'CRA' if FIXED_OBLIQUE_CRA_CAU_DEGS[segment_idx] >= 0 else 'CAU',
                        'cra_cau_deg': abs(FIXED_OBLIQUE_CRA_CAU_DEGS[segment_idx]),
                    }
                segment_projection['index'] = segment_idx
                angle_info = segment_projection['angle_info']
                segment_projection['angle_label'] = (
                    f"{angle_info['rao_lao']} {angle_info['rao_lao_deg']:.1f} deg, "
                    f"{angle_info['cra_cau']} {angle_info['cra_cau_deg']:.1f} deg"
                )
                if label_idx.lower() == 'left':
                    segment_projection['mip'], segment_projection['mip_mask'], segment_projection['mip_coords_pixel'] = rotate_mip_180(
                        segment_projection['mip'],
                        segment_projection['mip_mask'],
                        segment_projection['mip_coords_pixel'],
                    )
                    segment_projection['mip_crop_mask'] = np.rot90(
                        segment_projection['mip_crop_mask'], k=2
                    )
                    segment_projection['mip_rotated_180'] = True
                crop_projection_to_mask(segment_projection, padding_pixels=24)
                segment_image_path = os.path.join(
                    save_dir,
                    f"segment_dashboard_{segment_idx + 1}_{label_idx}.png",
                )
                segment_mask_path = os.path.join(
                    save_dir,
                    f"segment_dashboard_{segment_idx + 1}_{label_idx}_mask.png",
                )
                plt.imsave(
                    segment_image_path,
                    segment_projection['mip'],
                    cmap='gray',
                    vmin=0,
                    vmax=1,
                )
                segment_mask_rgba = np.zeros((*segment_projection['mip_mask'].shape, 4), dtype=np.float32)
                segment_mask_rgba[:, :, 0] = 1.0
                segment_mask_rgba[:, :, 1] = 0.25
                segment_mask_rgba[:, :, 2] = 0.25
                segment_mask_rgba[:, :, 3] = (
                    segment_projection['mip_mask'] > 0
                ).astype(np.float32) * 0.45
                plt.imsave(segment_mask_path, segment_mask_rgba)
                segment_projection['dashboard_image_path'] = image_file_to_data_uri(segment_image_path)
                segment_projection['dashboard_mask_path'] = image_file_to_data_uri(segment_mask_path)
                oblique_segments.append(segment_projection)

            oblique_segment_slice_widths = [
                int(segment['slice_width']) for segment in oblique_segments
            ]
            for segment in oblique_segments:
                segment_static_path = os.path.join(
                    save_dir,
                    f"best_oblique_segment_{segment['index'] + 1}_{label_idx}.jpg",
                )
                segment_figure_title = (
                    f"Best oblique {segment['angle_label']} | "
                    f"segment {segment['index'] + 1}/{N_SEGMENTS} | "
                    f"slices={segment['slice_width']} | {label_idx}"
                )
                fig, axes = plt.subplots(1, 2, figsize=(16, 8))
                axes[0].imshow(segment['mip'], cmap='gray', aspect='equal')
                axes[0].set_title('MIP')
                axes[1].imshow(segment['mip'], cmap='gray', aspect='equal')
                axes[1].plot(
                    segment['mip_coords_pixel'][:, 1],
                    segment['mip_coords_pixel'][:, 0],
                    '.-', c='limegreen', markersize=0.5, linewidth=0.3,
                )
                axes[1].imshow(
                    np.ma.masked_where(segment['mip_mask'] <= 0, segment['mip_mask']),
                    cmap='Reds', alpha=0.35, vmin=0, vmax=1,
                )
                axes[1].set_title('MIP + centerline + mask')
                for axis in axes:
                    axis.axis('off')
                fig.suptitle(segment_figure_title)
                fig.tight_layout()
                fig.savefig(segment_static_path, bbox_inches='tight', dpi=300)
                plt.close(fig)
                print('Save fixed oblique segment to', segment_static_path, flush=True)

            terminal_static = np.clip(terminal_projection['mip'], 0.0, 1.0)
            terminal_static_path = os.path.join(
                save_dir,
                f'terminal_MIP_RAO_LAO{TERMINAL_RAO_LAO_DEG:.0f}_'
                f'CRA{TERMINAL_CRA_CAU_DEG:.0f}_{label_idx}.jpg',
            )
            terminal_figure_title = (
                f'Terminal MIP | RAO/LAO {TERMINAL_RAO_LAO_DEG:.0f} deg, '
                f'CRA {TERMINAL_CRA_CAU_DEG:.0f} deg | '
                f'slices={terminal_projection["slice_width"]} | {label_idx}'
            )
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            axes[0].imshow(terminal_static, cmap='gray', aspect='equal')
            axes[0].set_title('MIP')
            axes[1].imshow(terminal_static, cmap='gray', aspect='equal')
            axes[1].plot(
                terminal_projection['mip_coords_pixel'][:, 1],
                terminal_projection['mip_coords_pixel'][:, 0],
                '.-', c='limegreen', markersize=0.5, linewidth=0.3,
            )
            axes[1].imshow(
                np.ma.masked_where(terminal_projection['mip_mask'] <= 0, terminal_projection['mip_mask']),
                cmap='Reds', alpha=0.35, vmin=0, vmax=1,
            )
            axes[1].set_title('MIP + centerline + mask')
            for axis in axes:
                axis.axis('off')
            fig.suptitle(terminal_figure_title)
            fig.tight_layout()
            fig.savefig(terminal_static_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
            print('Save terminal MIP to', terminal_static_path, flush=True)

            if not args.interactive:
                print(
                    f"Interactive dashboard disabled for {label_idx}; "
                    "static projection images are complete.",
                    flush=True,
                )
                continue

            # One dashboard: the 3D context stays fixed while the dropdown changes one angle.
            analyzed_mask_voxels = np.argwhere(IPA_oneside_mask > 0)
            if len(analyzed_mask_voxels) > 10000:
                analyzed_mask_voxels = analyzed_mask_voxels[
                    np.random.choice(len(analyzed_mask_voxels), 10000, replace=False)
                ]
            analyzed_mask_world = nib.affines.apply_affine(mask_affine, analyzed_mask_voxels)
            oblique_initial = oblique_segments[0]
            terminal_x = np.arange(terminal_projection['mip_mask'].shape[1])
            oblique_global_x = np.arange(oblique_projection['mip_mask'].shape[1])
            oblique_x = np.arange(oblique_initial['mip_mask'].shape[1])

            fig = make_subplots(
                rows=7,
                cols=4,
                specs=[
                    [{'type': 'xy'}, {'type': 'xy', 'colspan': 2}, None, {'type': 'xy'}],
                    [{'type': 'scene', 'rowspan': 6}, {'type': 'xy', 'colspan': 3}, None, None],
                    [None, {'type': 'xy', 'colspan': 3}, None, None],
                    [None, {'type': 'xy', 'colspan': 3}, None, None],
                    [None, {'type': 'xy', 'colspan': 3, 'secondary_y': True}, None, None],
                    [None, {'type': 'xy', 'colspan': 3}, None, None],
                    [None, {'type': 'xy', 'colspan': 3}, None, None],
                ],
                column_widths=[0.25, 0.25, 0.25, 0.25],
                row_heights=[0.36, 0.107, 0.107, 0.107, 0.107, 0.107, 0.105],
                horizontal_spacing=0.07,
                vertical_spacing=0.04,
            )
            top_trace_indices = {}

            # Top row: terminal MIP, fixed oblique MIP, and the selected-angle cross section.
            for projection, x_axis, title, image_col in [
                (terminal_projection, terminal_x,
                 f'Terminal MIP (RAO/LAO {TERMINAL_RAO_LAO_DEG:.0f} deg, '
                 f'CRA {TERMINAL_CRA_CAU_DEG:.0f} deg) | {label_idx}', 1),
                (oblique_projection, oblique_global_x,
                 f'Fixed oblique global ({projection_side} {FIXED_OBLIQUE_RAO_LAO_DEGS[0]:.0f} deg, '
                 f'CRA {FIXED_OBLIQUE_CRA_CAU_DEGS[0]:.0f} deg)', 2),
            ]:
                top_trace_indices[f'image{image_col}'] = len(fig.data)
                fig.add_trace(
                    go.Image(source=EMPTY_IMAGE_DATA_URI, name=title),
                    row=1, col=image_col,
                )
                top_trace_indices[f'mask{image_col}'] = len(fig.data)
                fig.add_trace(
                    go.Heatmap(
                        z=np.where(projection['mip_mask'] > 0, 1.0, np.nan),
                        colorscale=[[0, 'rgba(239,68,68,0.0)'], [1, 'rgba(239,68,68,0.45)']],
                        zmin=0, zmax=1, showscale=False,
                        name=f'{title} mask',
                        showlegend=True,
                        legendgroup=f'top-mask-{image_col}',
                        hoverinfo='skip',
                    ),
                    row=1, col=image_col,
                )
                coords = projection['mip_coords_pixel']
                top_trace_indices[f'centerline{image_col}'] = len(fig.data)
                fig.add_trace(
                    go.Scatter(x=coords[:, 1], y=coords[:, 0], mode='lines+markers',
                               line=dict(color='limegreen', width=1.0),
                               marker=dict(size=1.5), name=f'{title} centerline'),
                    row=1, col=image_col
                )
                fig.add_trace(
                    go.Scatter(x=[coords[0, 1]], y=[coords[0, 0]], mode='markers',
                               marker=dict(size=6, color='magenta'),
                               name=f'{title} current point'), row=1, col=image_col
                )
                top_trace_indices[f'currentpoint{image_col}'] = len(fig.data) - 1

            oblique_segment_payload = [
                {
                    'image_path': segment['dashboard_image_path'],
                    'mask_path': segment['dashboard_mask_path'],
                    'mask': np.where(segment['mip_mask'] > 0, 1.0, np.nan).tolist(),
                    'coords': segment['mip_coords_pixel'].tolist(),
                    'height': int(segment['mip'].shape[0]),
                    'width': int(segment['mip'].shape[1]),
                    'angle_label': segment['angle_label'],
                }
                for segment in oblique_segments
            ]
            segment_initial = oblique_segments[0]
            top_trace_indices['segment_image'] = len(fig.data)
            fig.add_trace(
                go.Image(source=EMPTY_IMAGE_DATA_URI,
                         name='Segment oblique view'), row=1, col=2
            )
            top_trace_indices['segment_mask'] = len(fig.data)
            fig.add_trace(
                go.Heatmap(
                    z=np.where(segment_initial['mip_mask'] > 0, 1.0, np.nan),
                    colorscale=[[0, 'rgba(239,68,68,0.0)'], [1, 'rgba(239,68,68,0.45)']],
                    zmin=0, zmax=1, showscale=False,
                    name='Segment mask',
                    showlegend=True,
                    legendgroup='segment-mask',
                    hoverinfo='skip',
                ),
                row=1, col=2,
            )
            top_trace_indices['segment_centerline'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=segment_initial['mip_coords_pixel'][:, 1],
                    y=segment_initial['mip_coords_pixel'][:, 0],
                    mode='lines', line=dict(color='limegreen', width=1.0),
                    name='Segment-view centerline',
                ), row=1, col=2
            )
            top_trace_indices['segment_currentpoint'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[segment_initial['mip_coords_pixel'][0, 1]],
                    y=[segment_initial['mip_coords_pixel'][0, 0]],
                    mode='markers', marker=dict(size=6, color='magenta'),
                    name='Segment current point',
                ), row=1, col=2
            )

            cross_section_measurement = angle_measurements[0]
            cross_section_image_path = cross_section_measurement['cross_section_paths'][0]
            cross_section_mask_path = cross_section_measurement['cross_section_mask_paths'][0]
            cross_section_masks = cross_section_measurement['cross_section_masks']
            cross_section_mask = cross_section_masks[0]
            cross_section_height, cross_section_width = cross_section_measurement['cross_section_shape']
            cross_section_center_x = (cross_section_width - 1) / 2.0
            cross_section_center_y = (cross_section_height - 1) / 2.0
            cross_section_radius_x = (cross_section_width - 1) / 2.0
            cross_section_radius_y = (cross_section_height - 1) / 2.0
            cross_section_theta = cross_section_measurement['angle_rad']
            cross_section_x = [
                cross_section_center_x - cross_section_radius_x * np.cos(cross_section_theta),
                cross_section_center_x + cross_section_radius_x * np.cos(cross_section_theta),
            ]
            cross_section_y = [
                cross_section_center_y - cross_section_radius_y * np.sin(cross_section_theta),
                cross_section_center_y + cross_section_radius_y * np.sin(cross_section_theta),
            ]
            top_trace_indices['cross_section_image'] = len(fig.data)
            fig.add_trace(
                go.Image(source=EMPTY_IMAGE_DATA_URI, name='Cross section'),
                row=1, col=4,
            )
            top_trace_indices['cross_section_mask'] = len(fig.data)
            fig.add_trace(
                go.Contour(
                    z=cross_section_mask,
                    contours=dict(start=0.5, end=0.5, size=1, coloring='lines'),
                    line=dict(color='red', width=1.5), showscale=False,
                    name='Cross-section mask outline', hoverinfo='skip',
                    showlegend=True, legendgroup='cross-section-mask',
                ),
                row=1, col=4,
            )
            top_trace_indices['cross_section_direction'] = len(fig.data)
            fig.add_trace(
                go.Scatter(x=cross_section_x, y=cross_section_y, mode='lines',
                           line=dict(color='lightblue', width=1.5, dash='dash'),
                           name='Cross-section direction'), row=1, col=4
            )
            top_trace_indices['cross_section_point'] = len(fig.data)
            fig.add_trace(
                go.Scatter(x=[cross_section_center_x], y=[cross_section_center_y], mode='markers',
                        marker=dict(size=7, color='limegreen'),
                           name='Cross-section center'), row=1, col=4
            )

            # Trace 10: Full skeleton
            fig.add_trace(
                go.Scatter3d(
                    x=pruned_skeleton_points_world[:, 0], y=pruned_skeleton_points_world[:, 1], z=pruned_skeleton_points_world[:, 2],
                    mode='markers', marker=dict(size=0.8, color='gray', opacity=0.2),
                    name='Full skeleton (both IPAs)',
                ), row=2, col=1,
            )
            # Trace 11: Analyzed 3D mask
            fig.add_trace(
                go.Scatter3d(
                    x=analyzed_mask_world[:, 0], y=analyzed_mask_world[:, 1], z=analyzed_mask_world[:, 2],
                    mode='markers', marker=dict(size=1, color='lightgray', opacity=0.35),
                    name='Analyzed 3D mask',
                ), row=2, col=1,
            )
            # Trace 12: Selected centerline
            fig.add_trace(
                go.Scatter3d(
                    x=smoothed_coords_world[:, 0], y=smoothed_coords_world[:, 1], z=smoothed_coords_world[:, 2],
                    mode='lines', line=dict(color='limegreen', width=5), name='Selected centerline',
                ), row=2, col=1,
            )
            # Trace 13: Current slice 3D marker
            top_trace_indices['cursor3d'] = len(fig.data)
            fig.add_trace(
                go.Scatter3d(
                    x=[float(smoothed_coords_world[0, 0])],
                    y=[float(smoothed_coords_world[0, 1])],
                    z=[float(smoothed_coords_world[0, 2])],
                    mode='markers',
                    marker=dict(size=8, color='magenta', symbol='circle'),
                    name='Current slice (3D)',
                ), row=2, col=1,
            )

            # Row 4 (static across dropdown): Worst stenosis percentage & worst angle
            # Trace 4: Max stenosis line
            fig.add_trace(
                go.Scatter(
                    x=ref_x, y=max_stenosis_per_slice, mode='lines',
                    line=dict(color='crimson', width=2), name='Max stenosis across angles (%)',
                ), row=5, col=2, secondary_y=False,
            )
            # Trace 5: Worst angle scatter
            fig.add_trace(
                go.Scatter(
                    x=ref_x, y=worst_angle_per_slice, mode='markers',
                    marker=dict(size=6, color='darkviolet', symbol='circle', opacity=0.85),
                    name='Worst stenosis angle (°)',
                ), row=5, col=2, secondary_y=True,
            )

            # Vertical cursor lines across all 6 analysis rows (Traces 16..21)
            y_mm_min = float(y_mm[0])
            y_mm_max = float(y_mm[-1])
            diam_max = float(max(
                [np.nanmax(m['predicted_diameter']) for m in angle_measurements] +
                [np.nanmax(m['measured_diameter']) for m in angle_measurements] +
                [np.nanmax(m['measured_diameter_raw']) for m in angle_measurements]
            ) * 1.15)
            area_max = float(max(
                [np.nanmax(m['predicted_area']) for m in angle_measurements] +
                [np.nanmax(m['measured_area']) for m in angle_measurements] +
                [np.nanmax(m['measured_area_raw']) for m in angle_measurements]
            ) * 1.15)

            cursor_trace_indices = {}

            # Trace 6: Row 1 CT cursor
            cursor_trace_indices['row1'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[ref_x[0], ref_x[0]], y=[y_mm_min, y_mm_max], mode='lines',
                    line=dict(color='cyan', width=2, dash='dash'), name='Current slice',
                    showlegend=False,
                ), row=2, col=2,
            )
            # Trace 7: Row 2 Diameter cursor
            cursor_trace_indices['row2'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[ref_x[0], ref_x[0]], y=[0, diam_max], mode='lines',
                    line=dict(color='cyan', width=2, dash='dash'), showlegend=False,
                ), row=3, col=2,
            )
            # Trace 8: Row 3 Stenosis cursor
            cursor_trace_indices['row3'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[ref_x[0], ref_x[0]], y=[0, 100], mode='lines',
                    line=dict(color='cyan', width=2, dash='dash'), showlegend=False,
                ), row=4, col=2,
            )
            # Trace 9: Row 4 Max Stenosis cursor
            cursor_trace_indices['row4'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[ref_x[0], ref_x[0]], y=[0, 100], mode='lines',
                    line=dict(color='cyan', width=2, dash='dash'), showlegend=False,
                ), row=5, col=2, secondary_y=False,
            )
            # Trace 10: Row 5 Area cursor
            cursor_trace_indices['row5'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[ref_x[0], ref_x[0]], y=[0, area_max], mode='lines',
                    line=dict(color='cyan', width=2, dash='dash'), showlegend=False,
                ), row=6, col=2,
            )
            # Trace 11: Row 6 Area Stenosis cursor
            cursor_trace_indices['row6'] = len(fig.data)
            fig.add_trace(
                go.Scatter(
                    x=[ref_x[0], ref_x[0]], y=[0, 100], mode='lines',
                    line=dict(color='cyan', width=2, dash='dash'), showlegend=False,
                ), row=7, col=2,
            )

            num_static = len(fig.data)
            angle_trace_groups = []
            for measurement in angle_measurements:
                group_start = len(fig.data)
                x_view = measurement['x_b']
                # Row 1: Straightened CT + solid mask segmentation
                fig.add_trace(
                    go.Image(
                        source=EMPTY_IMAGE_DATA_URI,
                        x0=float(x_view[0]),
                        dx=float((x_view[-1] - x_view[0]) / max(len(x_view) - 1, 1)),
                        y0=float(y_mm[0]),
                        dy=float((y_mm[-1] - y_mm[0]) / max(len(y_mm) - 1, 1)),
                        name='Straightened CT',
                    ),
                    row=2,
                    col=2,
                )
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['s_top_mm'], mode='lines',
                    line=dict(color='red', width=1.5), name='Straightened mask outline',
                    showlegend=True, #(measurement is angle_measurements[0]),
                    legendgroup='straightened-mask-outline',
                ), row=2, col=2)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['s_bot_mm'], mode='lines',
                    line=dict(color='red', width=1.5), name='Straightened mask outline',
                    showlegend=False,
                    legendgroup='straightened-mask-outline',
                ), row=2, col=2)

                # Row 2: Diameter Profile
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['measured_diameter_raw'], mode='lines',
                    line=dict(color='black', width=1), name='Measured diameter (raw)',
                ), row=3, col=2)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['measured_diameter'], mode='lines',
                    line=dict(color='royalblue', width=2), name='Measured diameter (smoothed)',
                ), row=3, col=2)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['predicted_diameter'], mode='lines',
                    line=dict(color='seagreen', width=2, dash='dash'), name='Reference diameter',
                ), row=3, col=2)

                # Row 3: Diameter-wise Stenosis (%)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['percent_stenosis'], mode='lines',
                    line=dict(color='firebrick', width=2), name='Diameter-wise stenosis (%)',
                ), row=4, col=2)

                # Row 5: Area Profile
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['measured_area_raw'], mode='lines',
                    line=dict(color='black', width=1), name='Measured area (raw)',
                ), row=6, col=2)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['measured_area'], mode='lines',
                    line=dict(color='darkorange', width=2), name='Measured area (smoothed)',
                ), row=6, col=2)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['predicted_area'], mode='lines',
                    line=dict(color='seagreen', width=2, dash='dash'), name='Reference area',
                ), row=6, col=2)

                # Row 6: Area-wise Stenosis (%)
                fig.add_trace(go.Scatter(
                    x=x_view, y=measurement['percent_area_stenosis'], mode='lines',
                    line=dict(color='darkorange', width=2), name='Area-wise stenosis (%)',
                ), row=7, col=2)
                angle_trace_groups.append(list(range(group_start, len(fig.data))))

            visible_for_angle = []
            for group_idx, group in enumerate(angle_trace_groups):
                vis = [True] * num_static + [False] * (len(fig.data) - num_static)
                vis[top_trace_indices['segment_image']] = False
                vis[top_trace_indices['segment_mask']] = False
                vis[top_trace_indices['segment_centerline']] = False
                vis[top_trace_indices['segment_currentpoint']] = False
                for trace_idx in group:
                    vis[trace_idx] = True
                visible_for_angle.append(vis)

            # External Image traces use their native dimensions; avoid scaleanchor
            # constraints here because older Plotly versions can create negative
            # margin-pusher rectangles when image domains are constrained.
            for image_col in (1, 2, 4):
                fig.update_xaxes(constrain='domain', row=1, col=image_col)
                fig.update_yaxes(autorange='reversed', row=1, col=image_col)

            fig.update_xaxes(visible=False, row=2, col=2)
            fig.update_yaxes(visible=False, autorange='reversed', row=2, col=2)

            fig.update_xaxes(title_text='Length (mm)', row=3, col=2)
            fig.update_yaxes(title_text='Diameter (mm)', row=3, col=2)

            fig.update_xaxes(title_text='Length (mm)', row=4, col=2)
            fig.update_yaxes(title_text='Stenosis (%)', range=[0, 100], row=4, col=2)

            fig.update_xaxes(title_text='Length (mm)', row=5, col=2)
            fig.update_yaxes(title_text='Max Stenosis (%)', range=[0, 100], row=5, col=2, secondary_y=False)
            fig.update_yaxes(
                title_text='Worst Angle (°)',
                range=[-5, max(angles_deg) + 15],
                dtick=30,
                row=5,
                col=2,
                secondary_y=True,
                showgrid=False,
            )

            fig.update_xaxes(title_text='Length (mm)', row=6, col=2)
            fig.update_yaxes(title_text='Area (mm²)', row=6, col=2)

            fig.update_xaxes(title_text='Length (mm)', row=7, col=2)
            fig.update_yaxes(title_text='Stenosis (%)', range=[0, 100], row=7, col=2)
            for analysis_row in range(1, 7):
                fig.update_xaxes(
                    range=[float(ref_x[0]), float(ref_x[-1])],
                    row=analysis_row + 1,
                    col=2,
                )

            max_len = len(smoothed_coords_world)
            initial_idx = 0
            point_indices = list(range(max_len))
            analysis_x_domain = fig.layout.xaxis5.domain
            initial_measurement = angle_measurements[0]

            def slice_info_text(measurement, slice_idx):
                return (
                    f"<b>Slice {slice_idx} | {measurement['x_b'][slice_idx]:.1f} mm</b><br>"
                    f"Diameter: raw {measurement['measured_diameter_raw'][slice_idx]:.2f} mm | "
                    f"smooth {measurement['measured_diameter'][slice_idx]:.2f} mm | "
                    f"ref {measurement['predicted_diameter'][slice_idx]:.2f} mm | "
                    f"stenosis {measurement['percent_stenosis'][slice_idx]:.1f}%<br>"
                    f"Area: raw {measurement['measured_area_raw'][slice_idx]:.2f} mm2 | "
                    f"smooth {measurement['measured_area'][slice_idx]:.2f} mm2 | "
                    f"ref {measurement['predicted_area'][slice_idx]:.2f} mm2 | "
                    f"stenosis {measurement['percent_area_stenosis'][slice_idx]:.1f}%"
                )

            sliders = [
                {
                    'active': 0,
                    'currentvalue': {'prefix': 'Angle: ', 'visible': True, 'xanchor': 'left'},
                    'steps': [
                        {
                            'args': [[]],
                            'label': f"{idx} ({measurement['angle_deg']:.0f} deg)",
                            'method': 'skip',
                        }
                        for idx, measurement in enumerate(angle_measurements)
                    ],
                    'x': float(analysis_x_domain[0]),
                    'len': float(analysis_x_domain[1] - analysis_x_domain[0]),
                    'y': 1.18,
                    'pad': {'t': 20, 'b': 10},
                },
                {
                    'active': initial_idx,
                    'currentvalue': {'prefix': 'Slice point: ', 'visible': True, 'xanchor': 'left'},
                    'steps': [
                        {
                            'args': [[]],
                            'label': f"{idx} ({ref_x[idx]:.1f} mm)" if idx < len(ref_x) else str(idx),
                            'method': 'skip',
                        }
                        for idx in point_indices
                    ],
                    'x': float(analysis_x_domain[0]),
                    'len': float(analysis_x_domain[1] - analysis_x_domain[0]),
                    'y': 1.13,
                    'pad': {'t': 20, 'b': 10},
                }
            ]

            arrow_updatemenus = [
                dict(
                    type='buttons',
                    direction='left',
                    x=float(analysis_x_domain[0] - 0.055),
                    y=1.18,
                    xanchor='right',
                    yanchor='middle',
                    showactive=False,
                    buttons=[dict(label='angle ◀', method='relayout', args=[{}])],
                ),
                dict(
                    type='buttons',
                    direction='right',
                    x=float(analysis_x_domain[1] + 0.012),
                    y=1.18,
                    xanchor='left',
                    yanchor='middle',
                    showactive=False,
                    buttons=[dict(label='angle ▶', method='relayout', args=[{}])],
                ),
                dict(
                    type='buttons',
                    direction='left',
                    x=float(analysis_x_domain[0] - 0.055),
                    y=1.13,
                    xanchor='right',
                    yanchor='middle',
                    showactive=False,
                    buttons=[dict(label='◀', method='relayout', args=[{}])],
                ),
                dict(
                    type='buttons',
                    direction='right',
                    x=float(analysis_x_domain[1] + 0.012),
                    y=1.13,
                    xanchor='left',
                    yanchor='middle',
                    showactive=False,
                    buttons=[dict(label='▶', method='relayout', args=[{}])],
                ),
            ]
            arrow_updatemenus.append(
                dict(
                    type='buttons',
                    direction='right',
                    x=float(analysis_x_domain[1] + 0.03),
                    y=1.08,
                    xanchor='left',
                    yanchor='middle',
                    showactive=False,
                    buttons=[dict(label='Toggle segment view', method='relayout', args=[{}])],
                )
            )

            fig.update_layout(
                title=dict(
                    text=(
                        f"Stenosis analysis | diameter max {np.nanmax(diameter_worst_view['percent_stenosis']):.1f}% | "
                        f"area max {np.nanmax(area_worst_view['percent_area_stenosis']):.1f}% | "
                        f"Terminal slices={int(terminal_projection['slice_width'])} | "
                        f"Fixed oblique slices={int(oblique_projection['slice_width'])} | "
                        f"Segments={oblique_segment_slice_widths}"
                    ),
                    font=dict(size=14),
                    y=0.99,
                    yanchor='top',
                ),
                height=1680,
                updatemenus=arrow_updatemenus,
                sliders=sliders,
                margin=dict(l=40, r=300, t=225, b=90),
            )
            fig.update_layout(scene=dict(xaxis_title='X (mm)', yaxis_title='Y (mm)', zaxis_title='Z (mm)'))
            fig.update_layout(
                showlegend=True,
                legend=dict(groupclick='togglegroup', x=1.03, y=1.0, xanchor='left', yanchor='top'),
            )
            for trace_idx in range(len(fig.data)):
                fig.data[trace_idx].visible = visible_for_angle[0][trace_idx]

            centerline_list = smoothed_coords_world.tolist()
            x_ref_list = ref_x.tolist()
            angle_payload = [
                {
                    'angle_deg': measurement['angle_deg'],
                    'angle_rad': measurement['angle_rad'],
                    'view_path': measurement['view_path'],
                    'cross_section_paths': measurement['cross_section_paths'],
                    'cross_section_mask_paths': measurement['cross_section_mask_paths'],
                    'cross_section_masks': measurement['cross_section_masks'],
                    'measured_diameter_raw': measurement['measured_diameter_raw'].tolist(),
                    'measured_diameter': measurement['measured_diameter'].tolist(),
                    'predicted_diameter': measurement['predicted_diameter'].tolist(),
                    'percent_stenosis': measurement['percent_stenosis'].tolist(),
                    'measured_area_raw': measurement['measured_area_raw'].tolist(),
                    'measured_area': measurement['measured_area'].tolist(),
                    'predicted_area': measurement['predicted_area'].tolist(),
                    'percent_area_stenosis': measurement['percent_area_stenosis'].tolist(),
                }
                for measurement in angle_measurements
            ]
            angle_image_trace_indices = [group[0] for group in angle_trace_groups]
            top_image_paths = [
                terminal_projection['dashboard_image_path'],
                oblique_projection['dashboard_image_path'],
            ]
            top_mask_paths = [
                terminal_projection['dashboard_mask_path'],
                oblique_projection['dashboard_mask_path'],
            ]

            post_script = f"""
            (function() {{
                var gd = document.getElementById('{{plot_id}}');
                if (!gd) return;

                var centerline = {json.dumps(centerline_list, separators=(',', ':'))};
                var xRef = {json.dumps(x_ref_list, separators=(',', ':'))};
                var angleData = {json.dumps(angle_payload, separators=(',', ':'))};
                var angleVisibility = {json.dumps(visible_for_angle, separators=(',', ':'))};
                var angleImageTraceIndices = {json.dumps(angle_image_trace_indices, separators=(',', ':'))};
                var topImagePaths = {json.dumps(top_image_paths, separators=(',', ':'))};
                var topMaskPaths = {json.dumps(top_mask_paths, separators=(',', ':'))};
                var segmentData = {json.dumps(oblique_segment_payload, separators=(',', ':'))};
                var terminalCoords = {json.dumps(terminal_projection['mip_coords_pixel'].tolist(), separators=(',', ':'))};
                var globalObliqueCoords = {json.dumps(oblique_projection['mip_coords_pixel'].tolist(), separators=(',', ':'))};
                var fixedMiddleViewSize = {{
                    height: {int(oblique_projection['mip'].shape[0])},
                    width: {int(oblique_projection['mip'].shape[1])}
                }};
                var terminalStart = 0;
                var maxLen = {max_len};
                var cursorTraceIdx = {json.dumps(cursor_trace_indices, separators=(',', ':'))};
                var topTraceIdx = {json.dumps(top_trace_indices, separators=(',', ':'))};
                var crossSectionCenterX = {cross_section_center_x};
                var crossSectionCenterY = {cross_section_center_y};
                var crossSectionRadiusX = {cross_section_radius_x};
                var crossSectionRadiusY = {cross_section_radius_y};
                var currentAngleIndex = 0;
                var middleViewIsSegment = false;
                var imageSourceCache = {{}};
                function setImageSource(traceIndex, path) {{
                    if (!path || traceIndex === undefined) return;
                    if (path.indexOf('data:') === 0) {{
                        Plotly.restyle(gd, {{ source: [path] }}, [traceIndex]);
                        return;
                    }}
                    if (imageSourceCache[path]) {{
                        Plotly.restyle(gd, {{ source: [imageSourceCache[path]] }}, [traceIndex]);
                        return;
                    }}
                    fetch(path)
                        .then(function(response) {{
                            if (!response.ok) throw new Error('Image load failed: ' + path);
                            return response.blob();
                        }})
                        .then(function(blob) {{
                            return new Promise(function(resolve, reject) {{
                                var reader = new FileReader();
                                reader.onloadend = function() {{
                                    if (reader.error) reject(reader.error);
                                    else resolve(reader.result);
                                }};
                                reader.readAsDataURL(blob);
                            }});
                        }})
                        .then(function(dataUrl) {{
                            return new Promise(function(resolve, reject) {{
                                var image = new Image();
                                image.onload = function() {{ resolve(dataUrl); }};
                                image.onerror = function() {{ reject(new Error('Image decode failed: ' + path)); }};
                                image.src = dataUrl;
                            }});
                        }})
                        .then(function(dataUrl) {{
                            imageSourceCache[path] = dataUrl;
                            Plotly.restyle(gd, {{ source: [dataUrl] }}, [traceIndex]);
                        }})
                        .catch(function(error) {{ console.warn(error); }});
                }}
                var infoBox = document.createElement('div');
                infoBox.style.position = 'fixed';
                infoBox.style.left = '24px';
                infoBox.style.top = '180px';
                infoBox.style.zIndex = '10000';
                infoBox.style.maxWidth = '420px';
                infoBox.style.padding = '8px 10px';
                infoBox.style.background = 'rgba(255,255,255,0.94)';
                infoBox.style.border = '1px solid rgba(80,80,80,0.7)';
                infoBox.style.borderRadius = '3px';
                infoBox.style.boxShadow = '0 2px 8px rgba(0,0,0,0.25)';
                infoBox.style.color = '#111';
                infoBox.style.font = '12px Arial, sans-serif';
                infoBox.style.cursor = 'move';
                infoBox.style.userSelect = 'none';
                document.body.appendChild(infoBox);
                var draggingInfo = false;
                var dragOffsetX = 0;
                var dragOffsetY = 0;
                infoBox.addEventListener('pointerdown', function(e) {{
                    draggingInfo = true;
                    var rect = infoBox.getBoundingClientRect();
                    dragOffsetX = e.clientX - rect.left;
                    dragOffsetY = e.clientY - rect.top;
                    infoBox.setPointerCapture(e.pointerId);
                }});
                infoBox.addEventListener('pointermove', function(e) {{
                    if (!draggingInfo) return;
                    infoBox.style.left = Math.max(0, e.clientX - dragOffsetX) + 'px';
                    infoBox.style.top = Math.max(0, e.clientY - dragOffsetY) + 'px';
                }});
                infoBox.addEventListener('pointerup', function(e) {{
                    draggingInfo = false;
                    infoBox.releasePointerCapture(e.pointerId);
                }});

                var terminalPointIdx = topTraceIdx.currentpoint1;
                var cursor3dIdx = topTraceIdx.cursor3d;
                var lastSegmentIdx = -1;
                var lastCursorIdx = -1;

                var yRanges = {{
                    row1: [{y_mm_min}, {y_mm_max}],
                    row2: [0, {diam_max}],
                    row3: [0, 100],
                    row4: [0, 100],
                    row5: [0, {area_max}],
                    row6: [0, 100]
                }};

                function updateAngle(angleIndex) {{
                    currentAngleIndex = Math.max(0, Math.min(angleData.length - 1, angleIndex));
                    Plotly.restyle(gd, {{ visible: angleVisibility[currentAngleIndex] }});
                    updateMiddleView();
                    setImageSource(
                        angleImageTraceIndices[currentAngleIndex],
                        angleData[currentAngleIndex].view_path,
                    );
                    updateCrossSection(Math.max(0, lastCursorIdx), currentAngleIndex);
                    updateInfoBox(Math.max(0, lastCursorIdx), currentAngleIndex);
                }}

                function setMiddleViewAxes(size) {{
                    if (!size || !size.width || !size.height) return;
                    Plotly.relayout(gd, {{
                        'xaxis2.autorange': false,
                        'xaxis2.range': [0, size.width],
                        'yaxis2.autorange': false,
                        'yaxis2.range': [size.height, 0],
                    }});
                }}

                function updateMiddleView() {{
                    var fixedVisible = !middleViewIsSegment;
                    var segmentVisible = middleViewIsSegment;
                    Plotly.restyle(gd, {{ visible: fixedVisible }}, [
                        topTraceIdx.image2,
                        topTraceIdx.mask2,
                        topTraceIdx.centerline2,
                        topTraceIdx.currentpoint2,
                    ]);
                    Plotly.restyle(gd, {{ visible: segmentVisible }}, [
                        topTraceIdx.segment_image,
                        topTraceIdx.segment_mask,
                        topTraceIdx.segment_centerline,
                        topTraceIdx.segment_currentpoint,
                    ]);
                    if (middleViewIsSegment) {{
                        var segmentIndex = lastCursorIdx < 0
                            ? 0
                            : Math.min(
                                segmentData.length - 1,
                                Math.floor(lastCursorIdx * segmentData.length / maxLen),
                            );
                        setMiddleViewAxes(segmentData[segmentIndex]);
                    }} else {{
                        setMiddleViewAxes(fixedMiddleViewSize);
                    }}
                }}

                function updateCrossSection(idx, angleIndex) {{
                    var measurement = angleData[angleIndex];
                    var fixedMeasurement = angleData[0];
                    var image = fixedMeasurement.cross_section_paths[Math.max(0, Math.min(fixedMeasurement.cross_section_paths.length - 1, idx))];
                    var mask = fixedMeasurement.cross_section_masks[Math.max(0, Math.min(fixedMeasurement.cross_section_masks.length - 1, idx))];
                    var theta = measurement.angle_rad;
                    var x = [
                        crossSectionCenterX - crossSectionRadiusX * Math.cos(theta),
                        crossSectionCenterX + crossSectionRadiusX * Math.cos(theta)
                    ];
                    var y = [
                        crossSectionCenterY - crossSectionRadiusY * Math.sin(theta),
                        crossSectionCenterY + crossSectionRadiusY * Math.sin(theta)
                    ];
                    setImageSource(topTraceIdx.cross_section_image, image);
                    Plotly.restyle(gd, {{ z: [mask] }}, [topTraceIdx.cross_section_mask]);
                    Plotly.restyle(gd, {{ x: [x], y: [y] }}, [topTraceIdx.cross_section_direction]);
                }}

                function updateSegmentView(idx) {{
                    if (!segmentData.length || idx < 0) return;
                    var segmentIndex = Math.min(segmentData.length - 1, Math.floor(idx * segmentData.length / maxLen));
                    var segment = segmentData[segmentIndex];
                    var coords = segment.coords;
                    var pointIndex = Math.max(0, Math.min(coords.length - 1, idx));
                    setImageSource(topTraceIdx.segment_image, segment.image_path);
                    Plotly.restyle(gd, {{ z: [segment.mask] }}, [topTraceIdx.segment_mask]);
                    Plotly.restyle(gd, {{ x: [coords.map(function(point) {{ return point[1]; }})], y: [coords.map(function(point) {{ return point[0]; }})] }}, [topTraceIdx.segment_centerline]);
                    Plotly.restyle(gd, {{ x: [[coords[pointIndex][1]]], y: [[coords[pointIndex][0]]] }}, [topTraceIdx.segment_currentpoint]);
                    if (middleViewIsSegment) setMiddleViewAxes(segment);
                }}

                function updateInfoBox(idx, angleIndex) {{
                    var measurement = angleData[angleIndex];
                    var html = '<b>Slice ' + idx + ' | ' + xRef[idx].toFixed(1) + ' mm</b><br>' +
                        'Diameter: raw ' + measurement.measured_diameter_raw[idx].toFixed(2) +
                        ' | smooth ' + measurement.measured_diameter[idx].toFixed(2) +
                        ' | ref ' + measurement.predicted_diameter[idx].toFixed(2) +
                        ' | stenosis ' + measurement.percent_stenosis[idx].toFixed(1) + '%<br>' +
                        'Area: raw ' + measurement.measured_area_raw[idx].toFixed(2) +
                        ' | smooth ' + measurement.measured_area[idx].toFixed(2) +
                        ' | ref ' + measurement.predicted_area[idx].toFixed(2) +
                        ' | stenosis ' + measurement.percent_area_stenosis[idx].toFixed(1) + '%';
                    infoBox.innerHTML = html;
                }}

                function updateCursor(idx) {{
                    if (idx < 0 || idx >= maxLen) return;
                    if (idx === lastCursorIdx) return;
                    lastCursorIdx = idx;
                    var pt = centerline[idx];
                    var x = (idx < xRef.length) ? xRef[idx] : xRef[xRef.length - 1];

                    Plotly.restyle(gd, {{
                        x: [[pt[0]]],
                        y: [[pt[1]]],
                        z: [[pt[2]]]
                    }}, [cursor3dIdx]);

                    var terminalIndex = Math.max(0, Math.min(terminalCoords.length - 1, idx - terminalStart));
                    var terminalPt = terminalCoords[terminalIndex];
                    Plotly.restyle(gd, {{ x: [[terminalPt[1]]], y: [[terminalPt[0]]] }}, [terminalPointIdx]);

                    var globalObliquePt = globalObliqueCoords[idx];
                    Plotly.restyle(gd, {{ x: [[globalObliquePt[1]]], y: [[globalObliquePt[0]]] }}, [topTraceIdx.currentpoint2]);
                    updateSegmentView(idx);
                    updateCrossSection(idx, currentAngleIndex);
                    updateInfoBox(idx, currentAngleIndex);

                    Plotly.restyle(gd, {{ x: [[x, x]], y: [[yRanges.row1[0], yRanges.row1[1]]] }}, [cursorTraceIdx.row1]);
                    Plotly.restyle(gd, {{ x: [[x, x]], y: [[yRanges.row2[0], yRanges.row2[1]]] }}, [cursorTraceIdx.row2]);
                    Plotly.restyle(gd, {{ x: [[x, x]], y: [[yRanges.row3[0], yRanges.row3[1]]] }}, [cursorTraceIdx.row3]);
                    Plotly.restyle(gd, {{ x: [[x, x]], y: [[yRanges.row4[0], yRanges.row4[1]]] }}, [cursorTraceIdx.row4]);
                    Plotly.restyle(gd, {{ x: [[x, x]], y: [[yRanges.row5[0], yRanges.row5[1]]] }}, [cursorTraceIdx.row5]);
                    Plotly.restyle(gd, {{ x: [[x, x]], y: [[yRanges.row6[0], yRanges.row6[1]]] }}, [cursorTraceIdx.row6]);
                }}

                gd.on('plotly_sliderchange', function(e) {{
                    if (!e || !e.step) return;
                    var label = String(e.step.label);
                    var idx = parseInt(label, 10);
                    if (!Number.isNaN(idx)) {{
                        var labelText = String(e.step.label || '');
                        if (labelText.indexOf('mm)') < 0) {{
                            updateAngle(idx);
                        }} else {{
                            updateCursor(idx);
                            if (gd.layout.sliders[1].active !== idx) {{
                                Plotly.relayout(gd, {{'sliders[1].active': idx}});
                            }}
                        }}
                    }}
                }});

                gd.on('plotly_buttonclicked', function(e) {{
                    if (!e || !e.button) return;
                    var label = String(e.button.label || '');
                    if (label.indexOf('angle') === 0) {{
                        var nextAngle = currentAngleIndex + (label.indexOf('◀') >= 0 ? -1 : 1);
                        nextAngle = Math.max(0, Math.min(angleData.length - 1, nextAngle));
                        Plotly.relayout(gd, {{'sliders[0].active': nextAngle}});
                        updateAngle(nextAngle);
                        return;
                    }}
                    if (label.indexOf('Toggle segment view') === 0) {{
                        middleViewIsSegment = !middleViewIsSegment;
                        updateMiddleView();
                        return;
                    }}
                    var nextIdx = lastCursorIdx;
                    if (label === '◀') nextIdx -= 1;
                    if (label === '▶') nextIdx += 1;
                    nextIdx = Math.max(0, Math.min(maxLen - 1, nextIdx));
                    Plotly.relayout(gd, {{'sliders[1].active': nextIdx}});
                    updateCursor(nextIdx);
                }});

                setImageSource(topTraceIdx.image1, topImagePaths[0]);
                setImageSource(topTraceIdx.image2, topImagePaths[1]);
                setImageSource(topTraceIdx.segment_image, segmentData[0].image_path);
                updateMiddleView();
                updateAngle(0);
                updateCursor({initial_idx});
            }})();
            """

            out_path = os.path.join(save_dir, f"multi_angle_stenosis_analysis_{label_idx}.html")
            pio.write_html(fig, out_path, auto_open=False, include_plotlyjs='cdn', full_html=True, post_script=post_script)
            print("Saved angle dropdown stenosis analysis to", out_path, flush=True)
            # continue

        # break
            
