import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
llm        = ChatOpenAI(model="gpt-4o-mini", openai_api_key=OPENAI_API_KEY, temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)

# ---------------------------------------------------
# LAYER ALIASES — detect layer mention in question
# ---------------------------------------------------
LAYER_ALIASES = {
    "it asset": "IT_ASSET", "it assets": "IT_ASSET",
    "infrastructure": "IT_ASSET", "server": "IT_ASSET", "hardware": "IT_ASSET",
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

# Maps alias layer key → actual n.layer values in Neo4j
LAYER_DB_VALUES = {
    "IT_ASSET":    ["IT_Asset", "IT_ASSET"],
    "APPLICATION": ["Application", "APPLICATION"],
    "CAPABILITY":  ["Capability", "CAPABILITY"],
    "PROCESS":     ["Process", "PROCESS"],
    "SERVICE":     ["Service", "SERVICE"],
    "SLA":         ["SLA"],
    "CUSTOMER":    ["Customer", "CUSTOMER"],
    "REG_OB":      ["RegulatoryObligation", "REG_OB"],
    "REGULATOR":   ["Regulator", "REGULATOR"],
    "TXN_TYPE":    ["TransactionType", "TXN_TYPE"],
    "REVENUE":     ["RevenueStream", "REVENUE"],
}

# ---------------------------------------------------
# FAILURE INTENT
# ---------------------------------------------------
FAILURE_KEYWORDS = [
    "fail", "failure", "down", "unavailable", "simulate",
    "crash", "outage", "what if", "impact of", "goes down",
    "not working", "breaks", "disrupted", "offline"
]

def is_simulation_query(question: str) -> bool:
    return any(kw in question.lower() for kw in FAILURE_KEYWORDS)

def detect_layer(question: str):
    """Return layer key if question mentions a layer type, else None."""
    q = question.lower()
    for alias, layer in LAYER_ALIASES.items():
        if alias in q:
            return layer
    return None

# ---------------------------------------------------
# STEP 1 — EXTRACT KEYWORD
# ---------------------------------------------------
def extract_keyword(question: str) -> str:
    prompt = f"""
You are helping search a Core Banking System knowledge graph.
Extract the main system, process, or service being asked about.

Return a descriptive phrase matching a node label. Examples:
- "UPI" → "Instant Payment Processing"
- "core banking" → "Core Banking Application"
- "ATM" → "ATM Cash Dispensing"
- "loan" → "Loan Appraisal and Underwriting"
- "database" → "Core Banking Database Primary Node"
- "IT asset" → "Core Banking Application Server Farm"
- "server" → "Core Banking Application Server Farm"

Question: {question}

Return ONLY the descriptive phrase, nothing else.
"""
    return llm.invoke(prompt).content.strip()


# ---------------------------------------------------
# STEP 2 — FIND NODE
# If question mentions a layer, restrict search to that layer.
# Otherwise search all nodes.
# ---------------------------------------------------
VECTOR_SCORE_THRESHOLD = 0.75

def find_node(keyword: str, layer_filter: str = None):
    vector = embeddings.embed_query(keyword)
    db_layers = LAYER_DB_VALUES.get(layer_filter, []) if layer_filter else []

    # --- Vector search (with optional layer filter) ---
    if db_layers:
        vector_query = """
        CALL db.index.vector.queryNodes('cbs_node_embeddings', 20, $vector)
        YIELD node, score
        WHERE node.layer IN $layers
        RETURN node.nodeId AS id, node.label AS label,
               node.layer AS layer, node.description AS description, score
        ORDER BY score DESC LIMIT 1
        """
        params = {"vector": vector, "layers": db_layers}
    else:
        vector_query = """
        CALL db.index.vector.queryNodes('cbs_node_embeddings', 10, $vector)
        YIELD node, score
        RETURN node.nodeId AS id, node.label AS label,
               node.layer AS layer, node.description AS description, score
        ORDER BY score DESC LIMIT 1
        """
        params = {"vector": vector}

    with driver.session(database="kgrag") as session:
        result = session.run(vector_query, params).single()
        result = dict(result) if result else None

    if result and result["score"] >= VECTOR_SCORE_THRESHOLD:
        print(f"  ✅ Vector match: {result['label']} (score: {result['score']:.3f})")
        return result

    low_score = result["score"] if result else 0
    print(f"  ⚠️ Score low ({low_score:.3f}), trying text fallback...")

    # --- Text fallback (with optional layer filter) ---
    words = [w for w in keyword.split() if len(w) > 3]
    if db_layers:
        fallback_query = """
        MATCH (n:CBSNode)
        WHERE n.layer IN $layers
          AND ANY(word IN $words WHERE toLower(n.label) CONTAINS toLower(word))
        RETURN n.nodeId AS id, n.label AS label,
               n.layer AS layer, n.description AS description, 1.0 AS score
        ORDER BY size([w IN $words WHERE toLower(n.label) CONTAINS toLower(w)]) DESC,
                 size(n.label) ASC
        LIMIT 1
        """
        fb_params = {"layers": db_layers, "words": words}
    else:
        fallback_query = """
        MATCH (n:CBSNode)
        WHERE ANY(word IN $words WHERE toLower(n.label) CONTAINS toLower(word))
        RETURN n.nodeId AS id, n.label AS label,
               n.layer AS layer, n.description AS description, 1.0 AS score
        ORDER BY size([w IN $words WHERE toLower(n.label) CONTAINS toLower(w)]) DESC,
                 size(n.label) ASC
        LIMIT 1
        """
        fb_params = {"words": words}

    with driver.session(database="kgrag") as session:
        fallback = session.run(fallback_query, fb_params).single()
        fallback = dict(fallback) if fallback else None

    if fallback:
        print(f"  ✅ Text fallback: {fallback['label']}")
        return fallback

    print(f"  ⚠️ Low-confidence result: {result['label'] if result else 'None'}")
    return result


# ---------------------------------------------------
# STEP 3 — GET DIRECT NEIGHBORS
# ---------------------------------------------------
def get_neighbors(node_id: str):
    query = """
    MATCH (n:CBSNode {nodeId: $id})
    OPTIONAL MATCH (n)-[r]-(m)
    RETURN n.label  AS source, n.layer  AS source_layer, n.nodeId AS source_id,
           type(r)  AS relation,
           m.label  AS target, m.layer  AS target_layer, m.nodeId AS target_id
    LIMIT 80
    """
    with driver.session(database="kgrag") as session:
        return [dict(row) for row in session.run(query, {"id": node_id})]


# ---------------------------------------------------
# STEP 3b — GET ALL NODES OF A LAYER
# ---------------------------------------------------
def get_layer_nodes(layer: str):
    db_layers = LAYER_DB_VALUES.get(layer, [layer])
    query = """
    MATCH (n:CBSNode)
    WHERE n.layer IN $layers
    OPTIONAL MATCH (n)-[r]->(m)
    RETURN n.label  AS source, n.layer  AS source_layer, n.nodeId AS source_id,
           type(r)  AS relation,
           m.label  AS target, m.layer  AS target_layer, m.nodeId AS target_id
    LIMIT 100
    """
    with driver.session(database="kgrag") as session:
        return [dict(row) for row in session.run(query, {"layers": db_layers})]


# ---------------------------------------------------
# STEP 4 — BLAST RADIUS EDGES
# ---------------------------------------------------
def get_blast_radius_edges(node_id: str):
    query = """
    MATCH (root:CBSNode {nodeId: $id})
    MATCH path = (root)-[*1..3]->(n)
    WHERE n <> root
    WITH root, relationships(path) AS rels, nodes(path) AS nds
    UNWIND range(0, size(rels)-1) AS i
    WITH nds[i] AS src, rels[i] AS rel, nds[i+1] AS tgt
    RETURN DISTINCT
           src.label  AS source, src.layer  AS source_layer, src.nodeId AS source_id,
           type(rel)  AS relation,
           tgt.label  AS target, tgt.layer  AS target_layer, tgt.nodeId AS target_id
    LIMIT 150
    """
    with driver.session(database="kgrag") as session:
        return [dict(row) for row in session.run(query, {"id": node_id})]


# ---------------------------------------------------
# STEP 5 — BLAST RADIUS SUMMARY
# ---------------------------------------------------
def get_blast_radius_summary(node_id: str):
    query = """
    MATCH (start:CBSNode {nodeId: $id})
    MATCH path = (start)-[*1..5]->(n)
    WHERE n <> start
    RETURN start.label AS source, collect(DISTINCT n.label) AS impacted
    """
    with driver.session(database="kgrag") as session:
        result = session.run(query, {"id": node_id}).single()
        return dict(result) if result else None


# ---------------------------------------------------
# FORMAT BLAST REPORT
# ---------------------------------------------------
def format_blast_report(source: str, impacted_list: list) -> dict:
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
    if services:  risks.append("Service disruption and transaction failures")
    if customers: risks.append("Customer dissatisfaction and churn risk")
    if sla:       risks.append("SLA breach and regulatory penalties")
    if revenue:   risks.append("Revenue loss due to failed transactions")
    return {"source": source, "total": len(impacted_list),
            "services": services, "customers": customers,
            "revenue": revenue, "sla": sla, "risks": risks}


# ---------------------------------------------------
# GET APPLICATION NODES
# ---------------------------------------------------
def get_application_nodes():
    query = """
    MATCH (n:CBSNode)
    WHERE n.layer IN ['APPLICATION', 'Application']
       OR 'Application' IN labels(n)
    RETURN n.nodeId AS id, n.label AS label, n.layer AS layer
    LIMIT 20
    """
    with driver.session(database="kgrag") as session:
        return [dict(row) for row in session.run(query)]


# ---------------------------------------------------
# MAIN AGENT
# ---------------------------------------------------
def agent(question: str):
    try:
        print(f"\n🤖 Question: {question}")
        q = question.lower()

        # Detect if question mentions a specific layer
        layer_mentioned = detect_layer(question)

        # --- LAYER BROWSE (non-simulation) ---
        if layer_mentioned and not is_simulation_query(question):
            if any(w in q for w in ["show", "list", "all", "available", "what", "which"]):
                rows = get_layer_nodes(layer_mentioned)
                print(f"  📂 Layer browse: {layer_mentioned} → {len(rows)} rows")
                return {"mode": "explore", "node_id": None,
                        "node_label": layer_mentioned, "node_layer": layer_mentioned,
                        "neighbors": rows}

        # --- NODE SEARCH ---
        keyword = extract_keyword(question)
        print(f"  🔍 Keyword: {keyword}")

        # Pass layer filter so search stays within the right node type
        node = find_node(keyword, layer_filter=layer_mentioned if is_simulation_query(question) else None)

        if not node:
            return {"mode": "error", "message": f"No node found for '{keyword}'"}

        print(f"  ✅ Node: {node['label']} | Layer: {node['layer']} | Score: {node['score']:.3f}")

        # --- SIMULATION ---
        if is_simulation_query(question):
            edges    = get_blast_radius_edges(node["id"])
            summary  = get_blast_radius_summary(node["id"])
            impacted = summary["impacted"] if summary else []
            report   = format_blast_report(node["label"], impacted)
            return {"mode": "simulation", "node_id": node["id"],
                    "node_label": node["label"], "node_layer": node["layer"],
                    "edges": edges, "report": report}

        # --- EXPLORE ---
        neighbors = get_neighbors(node["id"])
        return {"mode": "explore", "node_id": node["id"],
                "node_label": node["label"], "node_layer": node["layer"],
                "neighbors": neighbors}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"mode": "error", "message": str(e)}