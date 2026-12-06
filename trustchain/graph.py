import networkx as nx
import plotly.graph_objects as go

COLORS = {
    "document": "#6b7280",
    "evidence": "#3b82f6",
    "conflict": "#ef4444",
    "finding": "#f59e0b",
    "policy_pass": "#22c55e",
    "policy_fail": "#dc2626",
    "risk": "#8b5cf6",
    "decision": "#0ea5e9",
    "outcome": "#14b8a6",
}
LAYER_X = {"document": 0, "evidence": 1, "conflict": 2, "finding": 2, "risk": 3, "policy_pass": 3, "policy_fail": 3, "decision": 4, "outcome": 5}


def build_graph(trace):
    g = nx.DiGraph()
    docs = {}
    for e in trace["evidence"]:
        d = e["source"]["document"]
        if d not in docs:
            docs[d] = f"doc:{d}"
            g.add_node(docs[d], kind="document", label=d, hover=f"Source: {e['source']['type']}")
        g.add_node(
            e["id"],
            kind="evidence",
            label=f"{e['claim']}={e['value']}",
            hover=f"{e['id']} | {e['claim']} = {e['value']}<br>source: {e['source']['type']}<br>extraction: {e['source']['extraction_method']} ({e['source']['extraction_confidence']:.2f})",
        )
        g.add_edge(docs[d], e["id"], rel="provides")

    g.add_node("risk", kind="risk", label=f"Risk {trace['uncertainty']['risk_mean']:.2f}", hover=f"90% interval {trace['uncertainty']['risk_interval_90']}")
    for c in trace["conflicts"]:
        g.add_node(c["id"], kind="conflict", label=c["rule"], hover=f"{c['description']}<br>strength {c['effective_strength']:.2f}")
        for ev in c["evidence_ids"]:
            g.add_edge(ev, c["id"], rel="conflicts")
        g.add_edge(c["id"], "risk", rel="raises risk")
    for f in trace.get("other_findings", []):
        g.add_node(f["id"], kind="finding", label=f["rule"], hover=f["description"])
        g.add_edge(f["id"], "risk", rel="raises risk")

    g.add_node("decision", kind="decision", label=trace["decision"]["label"], hover=f"{trace['decision']['basis']}<br>confidence {trace['decision']['confidence']:.2f}")
    g.add_edge("risk", "decision", rel="informs")
    for p in trace["policy"]["constraints"]:
        nid = f"pol:{p['id']}"
        g.add_node(nid, kind="policy_pass" if p["status"] == "PASS" else "policy_fail", label=p["id"], hover=f"{p['description']}<br>{p['status']}")
        for ev in p.get("evidence_ids", []):
            if ev in g:
                g.add_edge(ev, nid, rel="checked")
        g.add_edge(nid, "decision", rel="constrains")

    if trace.get("outcome"):
        g.add_node("outcome", kind="outcome", label=trace["outcome"]["actual_outcome"], hover=f"Result: {trace['attribution']['result']}")
        g.add_edge("decision", "outcome", rel="verified by")
    return g


def figure(trace):
    g = build_graph(trace)
    layers = {}
    for n, d in g.nodes(data=True):
        layers.setdefault(LAYER_X[d["kind"]], []).append(n)
    pos = {}
    for x, nodes in layers.items():
        for i, n in enumerate(nodes):
            pos[n] = (x, -(i - (len(nodes) - 1) / 2))

    edge_traces = []
    for u, v, d in g.edges(data=True):
        bad = d["rel"] == "conflicts"
        edge_traces.append(
            go.Scatter(
                x=[pos[u][0], pos[v][0]],
                y=[pos[u][1], pos[v][1]],
                mode="lines",
                line=dict(width=2.5 if bad else 1, color="#ef4444" if bad else "#9ca3af"),
                hoverinfo="none",
                showlegend=False,
            )
        )
    node_traces = []
    for kind, color in COLORS.items():
        nodes = [n for n, d in g.nodes(data=True) if d["kind"] == kind]
        if not nodes:
            continue
        node_traces.append(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                text=[g.nodes[n]["label"] for n in nodes],
                textposition="bottom center",
                hovertext=[g.nodes[n]["hover"] for n in nodes],
                hoverinfo="text",
                marker=dict(size=26, color=color, line=dict(width=1, color="white")),
                name=kind.replace("_", " "),
            )
        )
    fig = go.Figure(edge_traces + node_traces)
    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False, range=[-0.5, 5.6]),
        yaxis=dict(visible=False),
        legend=dict(orientation="h", y=-0.05),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
