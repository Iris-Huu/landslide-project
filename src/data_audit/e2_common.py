"""Shared E2 hashing, CSV and relative-grid coverage utilities."""
import csv
import hashlib


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def coverage(rows):
    """Union of 512px squares on established 256px relative grid; no cross-group union."""
    cells = set()
    positions = set()
    for row in rows:
        pos = (row['component'], int(row['grid_row']), int(row['grid_col']))
        if pos in positions:
            raise ValueError(f'duplicate grid position: {pos}')
        positions.add(pos)
        component, y, x = pos
        cells.update((component, y+dy, x+dx) for dy in (0, 1) for dx in (0, 1))
    return {'tiles': len(rows), 'component_count': len({r['component'] for r in rows}),
            'sum_tile_pixels': len(rows)*512*512, 'relative_grid_union_pixels': len(cells)*256*256,
            'union_over_sum': len(cells)/(4*len(rows)) if rows else None,
            'assumption': '512 tile, 256 step; union only within each relative component; no absolute area'}



GRIDS = {
    "Moxitaidi_UAV_0.6m":
        "data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv",
    "Moxitaidi_SAT":
        "data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv",
    "Jiuzhai_UAV_0.5m":
        "data/interim/reconstructed_grids/jiuzhai_uav_05_grid_coordinates_v1.csv",
    "Longxi_UAV":
        "data/interim/reconstructed_grids/longxi_uav_grid_coordinates_v1.csv",
    "Mengdong": "data/interim/reconstructed_grids/e2_mengdong_grid_coordinates_v1.csv",
    "Hokkaido": "data/interim/reconstructed_grids/e2_hokkaido_grid_coordinates_v1.csv",
    "Palu": "data/interim/reconstructed_grids/e2_palu_grid_coordinates_v1.csv",
    "Lombok": "data/interim/reconstructed_grids/e2_lombok_grid_coordinates_v1.csv",
    "Longxi_SAT":
        "data/interim/reconstructed_grids/longxi_sat_grid_coordinates_v1.csv",
}


def stratified_source_sample(rows, quota, unit, source, strata, seed):
    """Original E2 largest-remainder allocation and per-stratum SHA-derived RNG."""
    import random
    rows = sorted(rows, key=lambda r: r['filename'])
    if not rows or not 0 <= quota <= len(rows):
        raise ValueError(f'Insufficient capacity: {source}')
    groups = [[r for r in rows if r['stratum'] == s] for s in strata]
    counts = [len(g) for g in groups]
    if sum(counts) != len(rows):
        raise ValueError('Unrecognized stratum')
    allocation = [quota * count // len(rows) for count in counts]
    order = sorted(range(len(strata)), key=lambda i: (-(quota * counts[i] % len(rows)), i))
    for i in order[:quota - sum(allocation)]: allocation[i] += 1
    selected, records = [], []
    for i, (group, count) in enumerate(zip(groups, allocation)):
        material = f'{seed}|{unit}|{source}|{strata[i]}'
        subseed = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], 'big')
        selected.extend(random.Random(subseed).sample(group, count))
        records.append(dict(unit=unit, source=source, stratum=strata[i], pool_count=len(group), selected_count=count, derived_sampling_seed=subseed))
    return selected, records
