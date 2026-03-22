import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from agent import agent, get_application_nodes, get_neighbors, get_layer_nodes
import os, tempfile
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Banking Control Tower", page_icon="🏦", layout="wide")

# ---------------------------------------------------
# COLORS
# ---------------------------------------------------
LAYER_COLORS = {
    "IT_Asset": "#4A90D9", "IT_ASSET": "#4A90D9",
    "Application": "#7B68EE", "APPLICATION": "#7B68EE",
    "Capability": "#20B2AA", "CAPABILITY": "#20B2AA",
    "Process": "#FFA500", "PROCESS": "#FFA500",
    "Service": "#32CD32", "SERVICE": "#32CD32",
    "SLA": "#FFD700",
    "Customer": "#FF69B4", "CUSTOMER": "#FF69B4",
    "RegulatoryObligation": "#DC143C", "REG_OB": "#DC143C",
    "Regulator": "#8B0000", "REGULATOR": "#8B0000",
    "TransactionType": "#00CED1", "TXN_TYPE": "#00CED1",
    "RevenueStream": "#2E8B57", "REVENUE": "#2E8B57",
}
DEFAULT_COLOR = "#AAAAAA"
ROOT_COLOR    = "#FF2200"

def get_color(layer, is_root=False):
    if is_root: return ROOT_COLOR
    return LAYER_COLORS.get(layer or "", DEFAULT_COLOR)

# ---------------------------------------------------
# GRAPH BUILDER
# ---------------------------------------------------
def build_graph(edges, root_label=None, height="600px"):
    net = Network(height=height, width="100%", directed=True,
                  bgcolor="#ffffff", font_color="#111111")
    net.set_options("""{
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -12000,
          "centralGravity": 0.1,
          "springLength": 200,
          "damping": 0.1
        },
        "stabilization": {"iterations": 200, "fit": true}
      },
      "interaction": {"hover": true, "zoomView": true},
      "nodes": {
        "shape": "dot",
        "font": {"size": 14, "strokeWidth": 3, "strokeColor": "#ffffff"}
      },
      "edges": {
        "font": {"size": 11, "strokeWidth": 2, "strokeColor": "#ffffff"},
        "color": {"color": "#cccccc"},
        "smooth": {"type": "dynamic"}
      }
    }""")

    seen_nodes = set()
    seen_edges = set()

    for row in edges:
        s  = row.get("source") or row.get("label")
        sl = row.get("source_layer") or row.get("layer", "")
        t  = row.get("target")
        tl = row.get("target_layer", "")
        r  = row.get("relation", "")

        if not s:
            continue

        if s not in seen_nodes:
            is_root = (s == root_label)
            net.add_node(s, label=s,
                         size=40 if is_root else 18,
                         color=get_color(sl, is_root),
                         title=f"{s} | {sl}",
                         borderWidth=4 if is_root else 2,
                         font={"size": 16 if is_root else 13,
                               "bold": is_root,
                               "strokeWidth": 3,
                               "strokeColor": "#ffffff"})
            seen_nodes.add(s)

        if t and t not in seen_nodes:
            net.add_node(t, label=t, size=16,
                         color=get_color(tl),
                         title=f"{t} | {tl}",
                         font={"size": 12, "strokeWidth": 3,
                               "strokeColor": "#ffffff"})
            seen_nodes.add(t)

        if t and (s, t) not in seen_edges:
            net.add_edge(s, t, label=r, arrows="to")
            seen_edges.add((s, t))

    tmp = os.path.join(tempfile.gettempdir(), "ct_graph.html")
    net.save_graph(tmp)
    return open(tmp, encoding="utf-8").read()

# ---------------------------------------------------
# APP
# ---------------------------------------------------
st.markdown("## 🏦 Banking Control Tower")

# Legend
LEGEND = [
    ("Application","#7B68EE"), ("IT Asset","#4A90D9"), ("Capability","#20B2AA"),
    ("Process","#FFA500"),     ("Service","#32CD32"),  ("SLA","#FFD700"),
    ("Customer","#FF69B4"),    ("Reg Oblg","#DC143C"), ("Regulator","#8B0000"),
    ("Txn Type","#00CED1"),    ("Revenue","#2E8B57"),  ("Failure","#FF2200"),
]
legend_html = '<div style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:10px;font-size:11px">'
for name, color in LEGEND:
    legend_html += f'<span style="background:{color};color:#fff;padding:2px 8px;border-radius:3px">{name}</span>'
legend_html += '</div>'
st.markdown(legend_html, unsafe_allow_html=True)

# Search bar
col_q, col_a, col_r = st.columns([7, 1, 1])
with col_q:
    question = st.text_input("q", placeholder="e.g. 'show UPI relations'  or  'simulate core banking failure'",
                             label_visibility="collapsed")
with col_a:
    analyze = st.button("Analyze", use_container_width=True)
with col_r:
    reset = st.button("Reset", use_container_width=True)

# ---------------------------------------------------
# STATE
# ---------------------------------------------------
if "graph_html" not in st.session_state:
    # Default: Core Banking Application expanded with all direct neighbors
    apps = get_application_nodes()
    if apps:
        app       = apps[0]
        neighbors = get_neighbors(app["id"])
        if neighbors:
            st.session_state.graph_html = build_graph(
                neighbors, root_label=app["label"])
            st.session_state.status = (
                f"'{app['label']}' and its direct connections — "
                "type to explore further or simulate a failure"
            )
        else:
            app_rows = [{"source": app["label"],
                         "source_layer": app.get("layer","APPLICATION"),
                         "target": None}]
            st.session_state.graph_html = build_graph(app_rows)
            st.session_state.status = "Core Banking Application loaded — type to explore"
    st.session_state.mode         = "explore"
    st.session_state.blast_report = None

if reset:
    del st.session_state["graph_html"]
    st.rerun()

if analyze and question.strip():
    with st.spinner("Thinking..."):
        result = agent(question.strip())

    if result["mode"] == "error":
        st.warning(result["message"])

    elif result["mode"] == "simulation":
        st.session_state.graph_html   = build_graph(
            result["edges"], root_label=result["node_label"])
        st.session_state.mode         = "simulation"
        st.session_state.status       = (
            f"Simulating failure: {result['node_label']} "
            f"— {result['report']['total']} nodes affected")
        st.session_state.blast_report = result["report"]
        st.rerun()

    elif result["mode"] == "explore":
        st.session_state.graph_html   = build_graph(result["neighbors"])
        st.session_state.mode         = "explore"
        st.session_state.status       = (
            f"Showing relations for '{result['node_label']}' "
            f"— {len(result['neighbors'])} connections")
        st.session_state.blast_report = None
        st.rerun()

# Status
mode_color = "#FF2200" if st.session_state.mode == "simulation" else "#20B2AA"
mode_label = "🔴 SIMULATION" if st.session_state.mode == "simulation" else "🟢 EXPLORE"
st.markdown(
    f'<span style="background:{mode_color};color:#fff;padding:2px 10px;'
    f'border-radius:4px;font-size:11px;font-weight:600">{mode_label}</span>'
    f'&nbsp;&nbsp;<span style="font-size:12px;color:#555">{st.session_state.status}</span>',
    unsafe_allow_html=True)
st.markdown("")

# Layout
if st.session_state.blast_report:
    graph_col, report_col = st.columns([3, 1])
else:
    graph_col = st.columns([1])[0]
    report_col = None

with graph_col:
    components.html(st.session_state.graph_html, height=620, scrolling=False)

if report_col:
    with report_col:
        r = st.session_state.blast_report
        st.error(f"🔥 **{r['source']}**")
        st.metric("Nodes Affected", r["total"])
        if r["risks"]:
            st.markdown("**⚠️ Risks**")
            for x in r["risks"]: st.markdown(f"- {x}")
        if r["services"]:
            st.markdown("**🚨 Services**")
            for x in r["services"][:8]: st.caption(x)
            if len(r["services"]) > 8:
                st.caption(f"...+{len(r['services'])-8} more")
        if r["customers"]:
            st.markdown("**👥 Customers**")
            for x in r["customers"]: st.caption(x)
        if r["revenue"]:
            st.markdown("**💰 Revenue**")
            for x in r["revenue"]: st.caption(x)
        if r["sla"]:
            st.markdown("**📉 SLA / Reg**")
            for x in r["sla"][:5]: st.caption(x)