import streamlit as st
from agent import agent, get_node_relations
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os
from pyvis.network import Network
import streamlit.components.v1 as components

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
)

# ---------------------------------------------------
# 🌐 DEFAULT GRAPH
# ---------------------------------------------------
def get_initial_graph():
    query = """
    MATCH (a:Application)
    OPTIONAL MATCH (a)-[r]->(n)
    RETURN a.label AS source, n.label AS target, type(r) AS relation
    LIMIT 50
    """
    with driver.session(database="kgrag") as session:
        return [r.data() for r in session.run(query)]

# ---------------------------------------------------
# 🎨 GRAPH VISUAL
# ---------------------------------------------------
def show_graph(data):
    net = Network(height="650px", width="100%", directed=True)

    for row in data:
        s = row.get("source")
        t = row.get("target")
        r = row.get("relation")

        net.add_node(s, label=s, color="lightblue")
        if t:
            net.add_node(t, label=t, color="orange")
            net.add_edge(s, t, label=r)

    net.save_graph("graph.html")

    HtmlFile = open("graph.html", "r", encoding="utf-8")
    components.html(HtmlFile.read(), height=700)

# ---------------------------------------------------
# 🎯 UI
# ---------------------------------------------------
st.title("🏦 Banking Control Tower")

question = st.text_input("Ask something...")

if st.button("Analyze"):
    ans = agent(question)
    st.write(ans)

    if "show" in question.lower():
        keyword = question.split()[-1]
        graph_data = get_node_relations(keyword)
        show_graph(graph_data)

# ---------------------------------------------------
# 🔄 RESET BUTTON
# ---------------------------------------------------
if st.button("Reset"):
    agent("reset graph")

# ---------------------------------------------------
# 🌐 DEFAULT GRAPH LOAD
# ---------------------------------------------------
st.subheader("System Overview")
show_graph(get_initial_graph())