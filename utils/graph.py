import numpy as np
from collections import deque
import re

TRYPTOPHAN_EDGES = [
    # Serotonin branch
    ("TRYPTOPHAN", "5-HTP"), ("5-HTP", "SEROTONIN"),
    ("SEROTONIN", "5-HIAA"), ("SEROTONIN", "N-ACETYLSEROTONIN"),
    ("N-ACETYLSEROTONIN", "MELATONIN"),
    # Kynurenine / IDO branch
    ("TRYPTOPHAN", "KYNURENINE"), ("KYNURENINE", "KYNURENIC ACID"),
    ("KYNURENINE", "3H-KYN"), ("3H-KYN", "XANTHURENIC ACID"),
    ("3H-KYN", "3-HAA"), ("3-HAA", "PICOLINIC ACID"),
    ("3-HAA", "QUINOLINIC ACID"), ("QUINOLINIC ACID", "NAD"),
    # Indole / AhR branch
    ("TRYPTOPHAN", "IPYA"), ("IPYA", "ILA"), ("ILA", "IA"), ("IA", "IPA"),
    ("IPYA", "IAAld"), ("TRYPTOPHAN", "INDOLE"), ("INDOLE", "INDOLE-SULFONIC ACID"),
    ("TRYPTOPHAN", "IAM"), ("IAM", "IAA"), ("IAA", "IAld"),
    ("TRYPTOPHAN", "TRYPTAMINE"), ("TRYPTAMINE", "IAAld"),
    ("IAAld", "IAA"), ("IAAld", "TRYPTOPHOL"),
]

_ALIASES = {
    "TRYPTOPHAN": ["tryptophan", "tryptophane", "trp"],
    "5-HTP": ["5-htp", "5-oh-tryptophane", "5-oh-tryptophan", "5-hydroxytryptophan"],
    "SEROTONIN": ["serotonin", "serotonine", "5-ht"],
    "5-HIAA": ["5-hiaa", "5-oh-indole acetic acid", "5-hydroxyindoleacetic acid"],
    "N-ACETYLSEROTONIN": ["n-acetylserotonin", "n-acetyl-serotonine", "n-acetyl-serotonin"],
    "MELATONIN": ["melatonin", "melatonine"],
    "KYNURENINE": ["kynurenine", "kyn"],
    "KYNURENIC ACID": ["kynurenic acid", "kyna"],
    "3H-KYN": ["3h-kyn", "3-oh-kynurenine", "3-hydroxykynurenine", "3-hk"],
    "XANTHURENIC ACID": ["xanthurenic acid", "xa"],
    "3-HAA": ["3-haa", "3-oh-anthranilic acid", "3-hydroxyanthranilic acid"],
    "PICOLINIC ACID": ["picolinic acid"],
    "QUINOLINIC ACID": ["quinolinic acid", "quin"],
    "NAD": ["nad", "nad+"],
    "IPYA": ["ipya", "indole-3-pyruvic acid", "indolepyruvic acid"],
    "ILA": ["ila", "indole-3-lactic acid", "indolelactic acid"],
    "IA": ["ia", "indole-3-acrylic acid", "indoleacrylic acid"],
    "IPA": ["ipa", "indole-3-propionic acid", "indolepropionic acid"],
    "INDOLE": ["indole"],
    "INDOLE-SULFONIC ACID": ["indole-sulfonic acid", "indole-3-sulfate", "indoxyl sulfate"],
    "IAM": ["iam", "indole-3-acetamide", "indoleacetamide"],
    "TRYPTAMINE": ["tryptamine"],
    "IAAld": ["iaald", "indole-3-acetaldehyde", "indoleacetaldehyde"],
    "IAA": ["iaa", "indole-3-acetic acid", "indoleacetic acid"],
    "IAld": ["iald", "indole-3-aldehyde", "indole-3-carboxaldehyde"],
    "TRYPTOPHOL": ["tryptophol", "indole-3-ethanol"],
}

_NORM = lambda s: re.sub(r"[\s_\-]+", "", s.strip().lower())
_ALIAS_MAP = {_NORM(a): canon for canon, names in _ALIASES.items() for a in [canon, *names]}


def _full_graph_matrices(edges=TRYPTOPHAN_EDGES):
    nodes = list(dict.fromkeys(v for e in edges for v in e))
    idx = {n: i for i, n in enumerate(nodes)}
    B = np.zeros((len(nodes), len(edges)), dtype=np.float64)
    for k, (u, v) in enumerate(edges):
        B[idx[u], k], B[idx[v], k] = -1.0, 1.0
    return nodes, idx, B


def _directed_reach(adj, start):
    dist, q = {start: 0}, deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def build_tryptophan_incidence(metabolites, reduction="kron", tol=1e-10):
    """Build incidence matrix B_G (d x m) aligned with `metabolites`.

    Returns:
        B_G: np.ndarray of shape (len(metabolites), m) with entries in {-1, 0, +1}.
        edges: list of (u_name, v_name) tuples using the caller's metabolite names.
        resistances: np.ndarray of shape (m,) giving effective edge resistances.
    """
    nodes, idx, B_full = _full_graph_matrices()
    canon = []
    for name in metabolites:
        key = _NORM(name)
        if key not in _ALIAS_MAP:
            raise ValueError(f"Unrecognized metabolite: '{name}'")
        canon.append(_ALIAS_MAP[key])
    if len(set(canon)) != len(canon):
        raise ValueError("Duplicate metabolites detected after name normalization.")

    obs_idx = [idx[c] for c in canon]
    obs_set = set(obs_idx)
    unobs_idx = [i for i in range(len(nodes)) if i not in obs_set]

    adj = {}
    for u, v in TRYPTOPHAN_EDGES:
        adj.setdefault(u, []).append(v)
    depth = _directed_reach(adj, "TRYPTOPHAN")
    reach = {c: _directed_reach(adj, c) for c in canon}
    edge_set = set(TRYPTOPHAN_EDGES)

    edges, resistances = [], []

    if reduction == "kron":
        L = B_full @ B_full.T
        L_oo = L[np.ix_(obs_idx, obs_idx)]
        if unobs_idx:
            L_ou = L[np.ix_(obs_idx, unobs_idx)]
            L_uu = L[np.ix_(unobs_idx, unobs_idx)]
            L_red = L_oo - L_ou @ np.linalg.solve(L_uu, L_ou.T)
        else:
            L_red = L_oo

        for i in range(len(canon)):
            for j in range(i + 1, len(canon)):
                g = -L_red[i, j]
                if g > tol:
                    ci, cj = canon[i], canon[j]
                    # Orient along biochemical direction when available
                    if (ci, cj) in edge_set or (cj in reach[ci] and ci not in reach[cj]):
                        u_i, v_i = i, j
                    elif (cj, ci) in edge_set or (ci in reach[cj] and cj not in reach[ci]):
                        u_i, v_i = j, i
                    else:
                        u_i, v_i = (i, j) if depth.get(ci, 99) <= depth.get(cj, 99) else (j, i)
                    edges.append((u_i, v_i))
                    resistances.append(1.0 / g)

    elif reduction == "directed":
        obs_by_canon = {c: i for i, c in enumerate(canon)}
        for i, ci in enumerate(canon):
            dist, q = {ci: 0}, deque([ci])
            while q:
                u = q.popleft()
                for v in adj.get(u, ()):
                    if v in dist:
                        continue
                    dist[v] = dist[u] + 1
                    if v in obs_by_canon:
                        edges.append((i, obs_by_canon[v]))
                        resistances.append(float(dist[v]))
                    else:
                        q.append(v)  # only traverse through unobserved intermediates
    else:
        raise ValueError("reduction must be 'kron' or 'directed'.")

    B_G = np.zeros((len(metabolites), len(edges)), dtype=np.float64)
    for k, (u_i, v_i) in enumerate(edges):
        B_G[u_i, k], B_G[v_i, k] = -1.0, 1.0

    named_edges = [(metabolites[u_i], metabolites[v_i]) for u_i, v_i in edges]
    return B_G, named_edges, np.asarray(resistances, dtype=np.float64)


def lift_to_full_tryptophan_graph(theta_obs, metabolites):
    """Lift fitted zero-sum theta_obs onto all 27 reactions of the full pathway."""
    nodes, idx, B_full = _full_graph_matrices()
    theta_full = np.zeros(len(nodes), dtype=np.float64)
    for val, name in zip(theta_obs, metabolites):
        theta_full[idx[_ALIAS_MAP[_NORM(name)]]] = val
    w_full = B_full.T @ np.linalg.pinv(B_full @ B_full.T) @ theta_full
    return list(zip(TRYPTOPHAN_EDGES, w_full))


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


TRYPTOPHAN_POS = {
    "TRYPTOPHAN": (0.0, 0.0),
    # Serotonin branch (top)
    "5-HTP": (0.0, 1.3), "SEROTONIN": (0.0, 2.6),
    "5-HIAA": (2.2, 2.6), "N-ACETYLSEROTONIN": (-2.2, 2.6), "MELATONIN": (-4.4, 2.6),
    # Kynurenine / IDO branch (bottom-left)
    "KYNURENINE": (-2.2, -0.5), "KYNURENIC ACID": (-4.6, 0.3),
    "3H-KYN": (-3.6, -1.6), "XANTHURENIC ACID": (-5.6, -1.0),
    "3-HAA": (-3.6, -2.8), "PICOLINIC ACID": (-1.5, -2.8),
    "QUINOLINIC ACID": (-3.6, -3.9), "NAD": (-3.6, -4.9),
    # Indole / AhR branch (right / bottom-right)
    "IPYA": (1.9, 0.0), "ILA": (3.0, 0.0), "IA": (4.1, 0.0), "IPA": (5.2, 0.0),
    "INDOLE": (6.6, -1.5), "INDOLE-SULFONIC ACID": (6.6, -3.1),
    "IAM": (0.1, -1.5), "IAA": (0.1, -2.9), "IAld": (0.1, -4.3),
    "TRYPTAMINE": (1.6, -1.5), "IAAld": (2.1, -2.9), "TRYPTOPHOL": (2.1, -4.3),
}

_EDGE_RAD = {
    ("TRYPTOPHAN", "INDOLE"): -0.65,
    ("IPYA", "IAAld"): -0.35,
}

_LABEL_OFFSETS = {
    "TRYPTOPHAN": (-0.15, 0.36), "5-HTP": (0.30, 0.0), "SEROTONIN": (0.0, 0.36),
    "5-HIAA": (0.0, 0.36), "N-ACETYLSEROTONIN": (0.0, 0.36), "MELATONIN": (0.0, 0.36),
    "KYNURENINE": (0.0, 0.36), "KYNURENIC ACID": (0.0, 0.36),
    "3H-KYN": (0.32, 0.0), "XANTHURENIC ACID": (0.0, 0.36),
    "3-HAA": (-0.34, 0.0), "PICOLINIC ACID": (0.0, -0.38),
    "QUINOLINIC ACID": (0.34, 0.0), "NAD": (0.0, -0.38),
    "IPYA": (0.0, -0.38), "ILA": (0.0, -0.38), "IA": (0.0, -0.38), "IPA": (0.0, -0.38),
    "INDOLE": (0.0, 0.36), "INDOLE-SULFONIC ACID": (0.0, -0.42),
    "IAM": (-0.30, 0.0), "IAA": (-0.30, 0.0), "IAld": (0.0, -0.38),
    "TRYPTAMINE": (-0.05, 0.34), "IAAld": (0.32, 0.0), "TRYPTOPHOL": (0.0, -0.38),
}

_SHORT_NAMES = {
    "N-ACETYLSEROTONIN": "N-acetyl-\nserotonin",
    "KYNURENIC ACID": "Kynurenic\nacid",
    "XANTHURENIC ACID": "Xanthurenic\nacid",
    "PICOLINIC ACID": "Picolinic\nacid",
    "QUINOLINIC ACID": "Quinolinic\nacid",
    "INDOLE-SULFONIC ACID": "Indole-sulfonic\nacid",
}


def edge_cycle_ambiguity(B_G, edge_resistances=None):
    """Return a_e = 1 - R_eff(e) / r_e in [0, 1] (0 = strictly identifiable bridge)."""
    r = np.ones(B_G.shape[1]) if edge_resistances is None else np.asarray(edge_resistances, float)
    L_w = B_G @ ((1.0 / r)[:, None] * B_G.T)
    eff_res = np.sum(B_G * (np.linalg.pinv(L_w) @ B_G), axis=0)
    return np.clip(1.0 - eff_res / r, 0.0, 1.0)


def plot_tryptophan_hodge(
    theta_obs,
    metabolites,
    ax=None,
    title="Hodge Pathway Flow (Log-Odds Sensitivity)",
    annotate_edges=True,
    edge_label_thresh=0.05,
    cmap="RdBu_r",
    backdrops= ("#d8ead9", "#d6e5f3", "#f5dfd1"),
):
    """Plot lifted Hodge flows on the Tryptophan pathway with identifiability styling.

    - Arrow direction: fixed biochemical direction u -> v, representing log(X_v / X_u).
    - Arrow color / width: signed Hodge weight w_e (red = higher relapse log-odds).
    - Arrow linestyle: solid = identifiable bridge (a_e = 0); dashed = cyclic edge (a_e > 0).
    - Nodes: filled = observed metabolite (colored by theta_v); hollow dashed = unmeasured conduit.
    """
    nodes, idx, B_full = _full_graph_matrices()
    obs_canon = {_ALIAS_MAP[_NORM(m)] for m in metabolites}

    theta_full = np.zeros(len(nodes), dtype=np.float64)
    for val, name in zip(theta_obs, metabolites):
        theta_full[idx[_ALIAS_MAP[_NORM(name)]]] = val

    w_full = np.array([w for _, w in lift_to_full_tryptophan_graph(theta_obs, metabolites)])
    ambiguity = edge_cycle_ambiguity(B_full)

    vmax = max(np.max(np.abs(w_full)), np.max(np.abs(theta_full)), 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cm = plt.get_cmap(cmap)

    if ax is None:
        _, ax = plt.subplots(figsize=(14, 9))

    # Subtle pathway backdrops
    for (x, y, w, h, color, label, lx, ly) in [
        (-5.2, 0.85, 8.3, 2.55, backdrops[0], "SEROTONIN", 2.1, 3.15),
        (-6.4, -5.45, 5.8, 6.25, backdrops[1], "KYNURENINE / IDO", -5.0, -5.2),
        (-0.6, -4.95, 8.1, 5.55, backdrops[2], "INDOLE / AhR", 5.8, -4.65),
    ]:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.45",
            facecolor=color, edgecolor="none", alpha=0.45, zorder=0,
        ))
        ax.text(lx, ly, label, fontsize=9, fontweight="bold", color="#444444", ha="center", zorder=1)

    # Edges (arrows)
    for (u, v), w_e, amb in zip(TRYPTOPHAN_EDGES, w_full, ambiguity):
        p_u, p_v = np.array(TRYPTOPHAN_POS[u]), np.array(TRYPTOPHAN_POS[v])
        rad = _EDGE_RAD.get((u, v), 0.0)
        is_cyclic = amb > 1e-6
        rel = abs(w_e) / vmax
        inactive = rel < 1e-3

        color = "#b0b0b0" if inactive else cm(norm(w_e))
        lw = 1.0 if inactive else 1.2 + 4.8 * rel
        ls = (0, (4, 3)) if is_cyclic else "-"

        arrow = FancyArrowPatch(
            p_u, p_v,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            linewidth=lw, linestyle=ls, color=color,
            shrinkA=14, shrinkB=14, zorder=3,
        )
        ax.add_patch(arrow)

        if annotate_edges and rel >= edge_label_thresh:
            dx, dy = p_v - p_u
            mid = 0.5 * (p_u + p_v) + 0.5 * rad * np.array([dy, -dx])
            tag = f"{w_e:+.2f}" + (f"\n(a={amb:.2f})" if is_cyclic else "")
            ax.text(
                mid[0], mid[1], tag, fontsize=7.5, ha="center", va="center",
                color="#222222", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82),
            )

    # Nodes (observed vs unmeasured Kirchhoff conduits)
    for name in nodes:
        x, y = TRYPTOPHAN_POS[name]
        obs = name in obs_canon
        fc = cm(norm(theta_full[idx[name]])) if obs else "white"
        ax.scatter(
            x, y, s=260, facecolor=fc,
            edgecolor="#222222" if obs else "#777777",
            linewidth=1.5 if obs else 1.2,
            linestyle="-" if obs else "--",
            zorder=4,
        )
        ox, oy = _LABEL_OFFSETS.get(name, (0.0, 0.35))
        ha = "left" if ox > 0.1 else ("right" if ox < -0.1 else "center")
        label = _SHORT_NAMES.get(name, name)
        ax.text(
            x + ox, y + oy, label, fontsize=8,
            fontweight="bold" if obs else "normal",
            color="#111111" if obs else "#666666",
            ha=ha, va="center", zorder=6,
        )

    # Colorbar & legend
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"Hodge flow $\hat{w}_e$ & node contrast $\hat{\theta}_v$ (+ = relapse risk)", fontsize=9)

    legend_items = [
        Line2D([0], [0], color="#333333", lw=2.2, ls="-", label="Identifiable bridge ($a_e = 0$)"),
        Line2D([0], [0], color="#333333", lw=2.2, ls=(0, (4, 3)), label="Cycle-dependent ($a_e > 0$, Hodge prior)"),
        Line2D([0], [0], marker="o", ls="none", ms=8, mfc="#dddddd", mec="#222222", label="Measured metabolite"),
        Line2D([0], [0], marker="o", ls="none", ms=8, mfc="white", mec="#777777", mew=1.2, label="Unmeasured conduit ($\\theta_v = 0$)"),
    ]
    ax.legend(handles=legend_items, loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    ax.set_aspect("equal")
    ax.set_xlim(-6.6, 7.8)
    ax.set_ylim(-5.6, 3.6)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    return ax