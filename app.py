import streamlit as st
from agent import agent
from neo4j import GraphDatabase
import os
from dotenv import load_dotenv
from pyvis.network import Network
import streamlit.components.v1 as components

# ---------------------------------------------------
# 🔧 LOAD ENV
# ---------------------------------------------------
load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

# ---------------------------------------------------
# 🧠 KEYWORD EXTRACTOR (FOR DEMO)
# ---------------------------------------------------
def extract_keyword(question):
    q = question.lower()

    if "upi" in q:
        return "UPI"
    if "core banking" in q:
        return "Core Banking"
    
    return None


# ---------------------------------------------------
# 🔥 FETCH GRAPH DATA FROM NEO4J
# ---------------------------------------------------
def get_graph_data(failure_keyword):
    query = """
    MATCH (f:CBSNode:FailureEvent)
    WHERE f.label CONTAINS $failure

    MATCH (f)-[:IMPACTS_SERVICE]->(s:CBSNode:Service)

    OPTIONAL MATCH (s)-[r]->(n)

    RETURN f.label AS failure,
           s.label AS service,
           type(r) AS relation,
           n.label AS target
    """

    with driver.session(database="hsbckg") as session:
        result = session.run(query, {"failure": failure_keyword})
        return [record.data() for record in result]


# ---------------------------------------------------
# 🔗 PYVIS GRAPH VISUALIZATION
# ---------------------------------------------------
def show_pyvis_graph(graph_data):
    net = Network(
        height="700px",
        width="100%",
        directed=True,
        bgcolor="#0f172a",   # dark background 🔥
        font_color="white"
    )

    added_nodes = set()
    added_edges = set()

    for row in graph_data:
        failure = row["failure"]
        service = row["service"]
        relation = row["relation"]
        target = row["target"]

        # 🔴 FAILURE NODE
        if failure not in added_nodes:
            net.add_node(
                failure,
                label=failure,
                color="#ef4444",
                size=40,
                title="Failure Event",
                shape="dot"
            )
            added_nodes.add(failure)

        # 🟠 SERVICE NODE
        if service and service not in added_nodes:
            net.add_node(
                service,
                label=service,
                color="#f59e0b",
                size=30,
                title="Service",
                shape="dot"
            )
            added_nodes.add(service)

        # 🔵 TARGET NODE
        if target and target not in added_nodes:
            net.add_node(
                target,
                label=target,
                color="#38bdf8",
                size=22,
                title="Impacted Entity",
                shape="dot"
            )
            added_nodes.add(target)

        # 🔗 FAILURE → SERVICE
        if (failure, service) not in added_edges:
            net.add_edge(
                failure,
                service,
                label="FAILS",
                color="#ef4444",
                width=3
            )
            added_edges.add((failure, service))

        # 🔗 SERVICE → TARGET
        if target and (service, target) not in added_edges:
            net.add_edge(
                service,
                target,
                label=relation,
                color="#94a3b8",
                width=1.5
            )
            added_edges.add((service, target))

    # 🔥 ADVANCED VISUAL SETTINGS
    net.set_options("""
    var options = {
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "UD",
          "levelSeparation": 150,
          "nodeSpacing": 180,
          "treeSpacing": 200
        }
      },
      "physics": {
        "enabled": false
      },
      "nodes": {
        "font": {
          "size": 14,
          "face": "Inter"
        }
      },
      "edges": {
        "smooth": {
          "type": "cubicBezier"
        },
        "font": {
          "size": 10
        }
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 200
      }
    }
    """)

    net.save_graph("graph.html")

    with open("graph.html", "r", encoding="utf-8") as f:
        components.html(f.read(), height=700)


# ---------------------------------------------------
# 🎯 STREAMLIT UI
# ---------------------------------------------------
st.set_page_config(page_title="Banking Control Tower", layout="wide")

st.title("🏦 Banking Control Tower — Failure Impact")

st.markdown("Ask about failures, blast radius, or service dependencies.")

question = st.text_input("💬 Ask a question (e.g. UPI failure impact)")

if st.button("Analyze"):

    if not question:
        st.warning("Please enter a question")
    else:
        # -----------------------------
        # 🤖 AGENT RESPONSE
        # -----------------------------
        with st.spinner("Analyzing..."):
            answer = agent(question)

        st.subheader("💡 Answer")
        st.write(answer)

        # -----------------------------
        # 🔍 KEYWORD EXTRACTION
        # -----------------------------
        keyword = extract_keyword(question)

        # -----------------------------
        # 🔗 GRAPH VISUALIZATION
        # -----------------------------
        if keyword:
            st.subheader("🔗 Interactive Blast Radius Graph")

            try:
                graph_data = get_graph_data(keyword)
                show_pyvis_graph(graph_data)
            except Exception as e:
                st.error(f"Graph rendering failed: {e}")
        else:
            st.info("No failure keyword detected for graph visualization.")