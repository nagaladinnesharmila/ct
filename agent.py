import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI

# ---------------------------------------------------
# 🔧 LOAD ENV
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

# ---------------------------------------------------
# 🧠 STEP 1 — EXTRACT KEYWORD (LLM BASED)
# ---------------------------------------------------
def extract_keyword(question):
    prompt = f"""
    Extract the main entity (like UPI, Database, Server, Core Banking, etc.)
    from the question.

    Question: {question}

    Return ONLY the keyword.
    """

    response = llm.invoke(prompt)
    return response.content.strip()


# ---------------------------------------------------
# 🔍 STEP 2 — FIND NODE DYNAMICALLY
# ---------------------------------------------------
def find_node(keyword):
    query = """
    MATCH (n:CBSNode)
    WHERE toLower(n.label) CONTAINS toLower($kw)
    RETURN n.nodeId AS id,
           n.label AS label,
           labels(n) AS labels
    LIMIT 1
    """

    with driver.session(database="hsbckg") as session:
        result = session.run(query, {"kw": keyword})
        return result.single()


# ---------------------------------------------------
# 🔥 STEP 3 — GENERIC BLAST RADIUS
# ---------------------------------------------------
def get_blast_radius(node_id):
    query = """
    MATCH (start:CBSNode {nodeId: $id})
    MATCH path = (start)-[*1..5]->(n)

    RETURN start.label AS source,
           collect(DISTINCT n.label) AS impacted
    """

    with driver.session(database="hsbckg") as session:
        result = session.run(query, {"id": node_id})
        return result.single()


# ---------------------------------------------------
# 🧾 STEP 4 — STRUCTURED OUTPUT
# ---------------------------------------------------
def format_answer(source, impacted_list):
    services = []
    customers = []
    revenue = []
    sla = []
    risks = []

    for item in impacted_list:
        name = item.lower()

        if "service" in name:
            services.append(item)

        elif "customer" in name or "clients" in name or "holders" in name:
            customers.append(item)

        elif "revenue" in name or "income" in name or "fee" in name:
            revenue.append(item)

        elif "sla" in name:
            sla.append(item)

    # 🔥 Business Risks (derived, not from graph)
    if services:
        risks.append("Service disruption and transaction failures")
    if customers:
        risks.append("Customer dissatisfaction and churn risk")
    if sla:
        risks.append("SLA breach and regulatory penalties")
    if revenue:
        risks.append("Revenue loss due to failed transactions")

    return f"""
### 🔥 Failure Detected
**{source}**

---

### 📊 Total Impact
**{len(impacted_list)} nodes affected**

---

### 🚨 Services Disrupted
{chr(10).join(f"- {s}" for s in services) if services else "None"}

---

### 👥 Customers Impacted
{chr(10).join(f"- {c}" for c in customers) if customers else "None"}

---

### 💰 Revenue Impact
{chr(10).join(f"- {r}" for r in revenue) if revenue else "None"}

---

### 📉 SLA Impact
{chr(10).join(f"- {s}" for s in sla) if sla else "None"}

---

### ⚠️ Business Risks
{chr(10).join(f"- {r}" for r in risks) if risks else "None"}
"""


# ---------------------------------------------------
# 🤖 MAIN AGENT FUNCTION
# ---------------------------------------------------
def agent(question):
    try:
        print(f"\n🤖 Processing Question: {question}")

        # 1. Extract keyword dynamically
        keyword = extract_keyword(question)
        print(f"🔍 Extracted Keyword: {keyword}")

        # 2. Find node
        node = find_node(keyword)

        if not node:
            return f"❌ No node found for '{keyword}'"

        print(f"✅ Found Node: {node['label']}")

        # 3. Get blast radius
        blast = get_blast_radius(node["id"])

        impacted = blast["impacted"] if blast else []

        # 4. Format response
        return format_answer(node["label"], impacted)

    except Exception as e:
        return f"❌ Error: {str(e)}"