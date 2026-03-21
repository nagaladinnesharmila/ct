import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ---------------------------------------------------
# 🔧 ENV
# ---------------------------------------------------
load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=OPENAI_API_KEY)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY
)

# ---------------------------------------------------
# 🧠 INTENT DETECTION
# ---------------------------------------------------
def detect_intent(q):
    q = q.lower()

    if "fail" in q:
        return "FAIL"

    if "reset" in q:
        return "RESET"

    if "impact" in q or "blast" in q:
        return "FAILURE_ANALYSIS"

    if "show" in q or "relations" in q:
        return "RELATION"

    if "capabilities" in q:
        return "LIST_CAPABILITIES"

    return "GENERAL"

# ---------------------------------------------------
# 🔍 KEYWORD EXTRACTION
# ---------------------------------------------------
def extract_keyword(question):
    prompt = f"Extract main entity from: {question}. Return only keyword."
    return llm.invoke(prompt).content.strip()

# ---------------------------------------------------
# 🔎 FIND NODE
# ---------------------------------------------------
def find_node(keyword):
    query = """
    MATCH (n:CBSNode)
    WHERE toLower(n.label) CONTAINS toLower($kw)
    RETURN n.nodeId AS id, n.label AS label
    LIMIT 1
    """
    with driver.session(database="kgrag") as session:
        return session.run(query, {"kw": keyword}).single()

# ---------------------------------------------------
# 🔁 VECTOR SEARCH (FALLBACK)
# ---------------------------------------------------
def vector_search(query_text):
    emb = embeddings.embed_query(query_text)

    query = """
    CALL db.index.vector.queryNodes('cbs_node_embeddings', 3, $embedding)
    YIELD node, score
    RETURN node.nodeId AS id, node.label AS label
    """

    with driver.session(database="kgrag") as session:
        return session.run(query, {"embedding": emb}).single()

# ---------------------------------------------------
# 🔥 BLAST RADIUS
# ---------------------------------------------------
def get_blast_radius(node_id):
    query = """
    MATCH (start:CBSNode {nodeId: $id})
    MATCH path = (start)-[*1..5]->(n)
    RETURN collect(DISTINCT n.label) AS impacted
    """
    with driver.session(database="kgrag") as session:
        return session.run(query, {"id": node_id}).single()

# ---------------------------------------------------
# 🔗 RELATIONS
# ---------------------------------------------------
def get_node_relations(keyword):
    query = """
    MATCH (n:CBSNode)
    WHERE toLower(n.label) CONTAINS toLower($kw)
    OPTIONAL MATCH (n)-[r]->(m)
    RETURN n.label AS source, m.label AS target, type(r) AS relation
    LIMIT 50
    """
    with driver.session(database="kgrag") as session:
        return [r.data() for r in session.run(query, {"kw": keyword})]

# ---------------------------------------------------
# 📊 LIST CAPABILITIES
# ---------------------------------------------------
def get_capabilities():
    query = "MATCH (n:Capability) RETURN n.label AS name"
    with driver.session(database="kgrag") as session:
        return [r["name"] for r in session.run(query)]

# ---------------------------------------------------
# 🔴 FAIL NODE
# ---------------------------------------------------
def mark_failed(keyword):
    query = """
    MATCH (n:CBSNode)
    WHERE toLower(n.label) CONTAINS toLower($kw)
    SET n.status = 'FAILED'
    RETURN n.label
    """
    with driver.session(database="kgrag") as session:
        return session.run(query, {"kw": keyword}).single()

# ---------------------------------------------------
# 🔄 RESET
# ---------------------------------------------------
def reset_graph():
    with driver.session(database="kgrag") as session:
        session.run("MATCH (n) REMOVE n.status")

# ---------------------------------------------------
# 🤖 MAIN AGENT
# ---------------------------------------------------
def agent(question):
    intent = detect_intent(question)

    keyword = extract_keyword(question)

    node = find_node(keyword)

    if not node:
        node = vector_search(question)

    if intent == "FAIL":
        mark_failed(keyword)
        return f"🔴 {keyword} marked as FAILED"

    if intent == "RESET":
        reset_graph()
        return "🔄 Graph reset"

    if intent == "LIST_CAPABILITIES":
        return "\n".join(get_capabilities())

    if intent == "RELATION":
        return "Showing relationships graph"

    if not node:
        return "❌ No node found"

    blast = get_blast_radius(node["id"])
    impacted = blast["impacted"]

    return f"""
🔥 Failure Detected: {node['label']}

📊 Impact: {len(impacted)} nodes

{chr(10).join("- " + i for i in impacted)}
"""