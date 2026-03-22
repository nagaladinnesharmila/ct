import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ---------------------------------------------------
# LOAD ENV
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

llm = ChatOpenAI(
    model="gpt-4o-mini",
    openai_api_key=OPENAI_API_KEY,
    temperature=0
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY
)

# ---------------------------------------------------
# FAILURE INTENT DETECTION
# Keywords that indicate a simulation/failure query
# vs a plain explore/relations query
# ---------------------------------------------------
FAILURE_KEYWORDS = [
    "fail", "failure", "down", "unavailable", "simulate",
    "crash", "outage", "what if", "impact of", "goes down",
    "not working", "breaks", "disrupted", "offline"
]

def is_simulation_query(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in FAILURE_KEYWORDS)


# ---------------------------------------------------
# STEP 1 — PARSE INTENT FROM QUESTION
# Returns: {type: "node"|"layer", value: str}
# ---------------------------------------------------

LAYER_ALIASES = {
    "it asset": "IT_ASSET", "it assets": "IT_ASSET", "infrastructure": "IT_ASSET",
    "server": "IT_ASSET", "hardware": "IT_ASSET",
    "application": "APPLICATION", "applications": "APPLICATION", "app": "APPLICATION",
    "capability": "CAPABILITY", "capabilities": "CAPABILITY",
    "process": "PROCESS", "processes": "PROCESS",
    "service": "SERVICE", "services": "SERVICE",
    "sla": "SLA", "slas": "SLA",
    "customer": "CUSTOMER", "customers": "CUSTOMER",
    "regulatory": "REG_OB", "regulation": "REG_OB", "compliance": "REG_OB",
    "regulator": "REGULATOR", "regulators": "REGULATOR",
    "transaction": "TXN_TYPE", "transactions": "TXN_TYPE",
    "revenue": "REVENUE", "revenue stream": "REVENUE",
}

def parse_intent(question: str) -> dict:
    q = question.lower()
    # Check if question is asking for a layer/type of nodes
    for alias, layer in LAYER_ALIASES.items():
        if alias in q and any(w in q for w in ["show", "list", "all", "available", "what", "which"]):
            return {"type": "layer", "value": layer}
    # Otherwise treat as node search
    prompt = f"""
You are helping search a banking knowledge graph.
Extract the main system, process, or service being asked about.

Return a descriptive phrase that would match a node in a Core Banking System graph.
Use full names, not abbreviations. Examples:
- "UPI" → "Instant Payment Processing"
- "core banking" → "Core Banking Application"
- "ATM" → "ATM Cash Dispensing"
- "loan" → "Loan Appraisal and Underwriting"
- "database" → "Core Banking Database Primary Node"

Question: {question}

Return ONLY the descriptive phrase, nothing else.
    """
    response = llm.invoke(prompt)
    return {"type": "node", "value": response.content.strip()}

def extract_keyword(question: str) -> str:
    return parse_intent(question)["value"]


# ---------------------------------------------------
# STEP 2 — FIND NODE via vector similarity
# ---------------------------------------------------
VECTOR_SCORE_THRESHOLD = 0.78

def find_node(keyword: str):
    # --- Primary: vector similarity ---
    vector = embeddings.embed_query(keyword)
    vector_query = """
    CALL db.index.vector.queryNodes('cbs_node_embeddings', 10, $vector)
    YIELD node, score
    RETURN node.nodeId      AS id,
           node.label       AS label,
           node.layer       AS layer,
           node.description AS description,
           score
    ORDER BY score DESC
    LIMIT 1
    """
    with driver.session(database="kgrag") as session:
        result = session.run(vector_query, {"vector": vector}).single()

    if result and result["score"] >= VECTOR_SCORE_THRESHOLD:
        print(f"  Vector match: {result['label']} (score: {result['score']:.3f})")
        return result

    # --- Fallback: text CONTAINS search ---
    low_score = result["score"] if result else 0
    print(f"  Vector score too low ({low_score:.3f}), trying text search...")
    # Use first meaningful word from keyword for CONTAINS
    words = [w for w in keyword.split() if len(w) > 3]
    fallback_query = """
    MATCH (n:CBSNode)
    WHERE ANY(word IN $words WHERE toLower(n.label) CONTAINS toLower(word))
    RETURN n.nodeId      AS id,
           n.label       AS label,
           n.layer       AS layer,
           n.description AS description,
           1.0           AS score
    ORDER BY size(n.label) ASC
    LIMIT 1
    """
    with driver.session(database="kgrag") as session:
        fallback = session.run(fallback_query, {"words": words}).single()

    if fallback:
        print(f"  Text fallback match: {fallback['label']}")
        return fallback

    # --- Last resort: return best vector result even if low score ---
    print(f"  Using low-confidence vector match: {result['label'] if result else None}")
    return result


# ---------------------------------------------------
# STEP 3 — GET DIRECT NEIGHBORS (explore mode)
# Returns each edge as (source, source_layer, relation, target, target_layer)
# ---------------------------------------------------
def get_neighbors(node_id: str):
    query = """
    MATCH (n:CBSNode {nodeId: $id})
    OPTIONAL MATCH (n)-[r]-(m)
    RETURN n.label   AS source,
           n.layer   AS source_layer,
           n.nodeId  AS source_id,
           type(r)   AS relation,
           m.label   AS target,
           m.layer   AS target_layer,
           m.nodeId  AS target_id
    LIMIT 80
    """
    with driver.session(database="kgrag") as session:
        return [row.data() for row in session.run(query, {"id": node_id})]


# ---------------------------------------------------
# STEP 3b — GET ALL NODES OF A LAYER
# ---------------------------------------------------
def get_layer_nodes(layer: str):
    query = """
    MATCH (n:CBSNode)
    WHERE n.layer = $layer
    OPTIONAL MATCH (n)-[r]->(m)
    RETURN n.label  AS source,
           n.layer  AS source_layer,
           n.nodeId AS source_id,
           type(r)  AS relation,
           m.label  AS target,
           m.layer  AS target_layer,
           m.nodeId AS target_id
    LIMIT 100
    """
    with driver.session(database="kgrag") as session:
        return [row.data() for row in session.run(query, {"layer": layer})]


# ---------------------------------------------------
# STEP 4 — GET BLAST RADIUS (simulation mode)
# Undirected traversal up to 5 hops, returns each
# edge as a row so graph can render full path
# ---------------------------------------------------
def get_blast_radius_edges(node_id: str):
    query = """
    MATCH (root:CBSNode {nodeId: $id})
    MATCH path = (root)-[*1..3]->(n)
    WHERE n <> root
    WITH root, relationships(path) AS rels, nodes(path) AS nds
    UNWIND range(0, size(rels)-1) AS i
    WITH nds[i]   AS src,
         rels[i]  AS rel,
         nds[i+1] AS tgt
    RETURN DISTINCT
           src.label  AS source,
           src.layer  AS source_layer,
           src.nodeId AS source_id,
           type(rel)  AS relation,
           tgt.label  AS target,
           tgt.layer  AS target_layer,
           tgt.nodeId AS target_id
    LIMIT 150
    """
    with driver.session(database="kgrag") as session:
        return [row.data() for row in session.run(query, {"id": node_id})]


# ---------------------------------------------------
# STEP 5 — BLAST RADIUS IMPACT SUMMARY
# ---------------------------------------------------
def get_blast_radius_summary(node_id: str):
    query = """
    MATCH (start:CBSNode {nodeId: $id})
    MATCH path = (start)-[*1..5]->(n)
    WHERE n <> start
    RETURN start.label AS source,
           collect(DISTINCT n.label) AS impacted
    """
    with driver.session(database="kgrag") as session:
        return session.run(query, {"id": node_id}).single()


# ---------------------------------------------------
# FORMAT BLAST RADIUS REPORT
# ---------------------------------------------------
def format_blast_report(source: str, impacted_list: list) -> str:
    services, customers, revenue, sla, risks = [], [], [], [], []

    for item in impacted_list:
        name = item.lower()
        if "service" in name or "process" in name:
            services.append(item)
        elif "customer" in name or "clients" in name or "holders" in name:
            customers.append(item)
        elif "revenue" in name or "income" in name or "fee" in name:
            revenue.append(item)
        elif "sla" in name or "obligation" in name:
            sla.append(item)

    if services:
        risks.append("Service disruption and transaction failures")
    if customers:
        risks.append("Customer dissatisfaction and churn risk")
    if sla:
        risks.append("SLA breach and regulatory penalties")
    if revenue:
        risks.append("Revenue loss due to failed transactions")

    return {
        "source":    source,
        "total":     len(impacted_list),
        "services":  services,
        "customers": customers,
        "revenue":   revenue,
        "sla":       sla,
        "risks":     risks,
    }


# ---------------------------------------------------
# LOAD INITIAL APPLICATION NODES
# Called on app start and after Reset
# ---------------------------------------------------
def get_application_nodes():
    query = """
    MATCH (n:CBSNode)
    WHERE n.layer = 'APPLICATION'
       OR n.layer = 'Application'
       OR 'Application' IN labels(n)
    RETURN n.nodeId AS id,
           n.label  AS label,
           n.layer  AS layer
    LIMIT 20
    """
    with driver.session(database="kgrag") as session:
        return [row.data() for row in session.run(query)]


# ---------------------------------------------------
# MAIN AGENT — returns mode + data for streamlit
# ---------------------------------------------------
def agent(question: str):
    try:
        print(f"\n🤖 Question: {question}")

        intent = parse_intent(question)
        print(f"🔍 Intent: {intent}")

        # --- LAYER BROWSE MODE ---
        if intent["type"] == "layer" and not is_simulation_query(question):
            layer = intent["value"]
            rows  = get_layer_nodes(layer)
            return {
                "mode":       "explore",
                "node_id":    None,
                "node_label": layer,
                "node_layer": layer,
                "neighbors":  rows,
            }

        # --- NODE SEARCH (explore or simulation) ---
        keyword = intent["value"]
        node = find_node(keyword)
        if not node:
            return {
                "mode":    "error",
                "message": f"No node found for '{keyword}'"
            }

        print(f"✅ Node: {node['label']} | Layer: {node['layer']} | Score: {node['score']:.3f}")

        # --- SIMULATION MODE ---
        if is_simulation_query(question):
            edges   = get_blast_radius_edges(node["id"])
            summary = get_blast_radius_summary(node["id"])
            impacted = summary["impacted"] if summary else []
            report  = format_blast_report(node["label"], impacted)
            return {
                "mode":        "simulation",
                "node_id":     node["id"],
                "node_label":  node["label"],
                "node_layer":  node["layer"],
                "edges":       edges,
                "report":      report,
            }

        # --- EXPLORE MODE ---
        else:
            neighbors = get_neighbors(node["id"])
            return {
                "mode":       "explore",
                "node_id":    node["id"],
                "node_label": node["label"],
                "node_layer": node["layer"],
                "neighbors":  neighbors,
            }

    except Exception as e:
        return {"mode": "error", "message": str(e)}