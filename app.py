
import io
import json
import re
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer

MODEL_ID = "google/embeddinggemma-2"
DIMENSIONS = [128, 256, 512, 768]
DATA_DIR = Path("local_indexes") / "embeddinggemma2"
SAMPLE_DOC = Path(__file__).parent / "sample_multitopic_document.txt"

st.set_page_config(page_title="EmbeddingGemma 2 Dimension Lab", page_icon="🧪", layout="wide")
st.title("🧪 EmbeddingGemma 2 — Dimension Benchmark Lab")
st.caption("Compare 128 / 256 / 512 / 768-dimensional text embeddings on identical chunks and queries.")

with st.sidebar:
    st.header("Experiment settings")
    dimension = st.selectbox("Embedding dimension", DIMENSIONS, index=1)
    chunk_size = st.slider("Chunk size (characters)", 500, 1800, 1000, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 25)
    batch_size = st.selectbox("Embedding batch size", [1, 2, 4, 8], index=2)
    top_k = st.slider("Top-K results", 1, 10, 5)
    st.caption("This app runs text-only inference on CPU to reduce memory use. Video/audio/image extraction is outside this text benchmark.")

@st.cache_resource(show_spinner="Loading text-only EmbeddingGemma 2 on CPU...")
def load_model():
    # This experiment embeds text. Disable unused image/audio encoders to reduce RAM.
    return SentenceTransformer(
        MODEL_ID,
        device="cpu",
        config_kwargs={"vision_config": None, "audio_config": None},
    )

def read_upload(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".txt") or name.endswith(".md"):
        return raw.decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(raw))
        return "\n\n".join(p.text for p in doc.paragraphs)
    raise ValueError("Supported formats: TXT, MD, PDF, DOCX.")

def split_into_chunks(text, size=1000, overlap_chars=150):
    """Paragraph-aware, sentence-aware character chunker with bounded overlap."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""
    current_heading = "General"
    for para in paragraphs:
        if len(para) < 100 and (para.isupper() or para.endswith(":")):
            if current:
                chunks.append((current_heading, current.strip()))
                current = ""
            current_heading = para[:120]
            continue
        # Split oversized paragraphs at sentence boundaries where possible.
        pieces = re.split(r"(?<=[.!?])\s+", para)
        for piece in pieces:
            if not piece:
                continue
            if len(piece) > size:
                # Hard split unusually long sentences.
                pieces2 = [piece[i:i+size] for i in range(0, len(piece), size)]
            else:
                pieces2 = [piece]
            for part in pieces2:
                candidate = (current + " " + part).strip()
                if current and len(candidate) > size:
                    chunks.append((current_heading, current.strip()))
                    tail = current[-overlap_chars:] if overlap_chars else ""
                    current = (tail + " " + part).strip()
                else:
                    current = candidate
    if current.strip():
        chunks.append((current_heading, current.strip()))
    # Remove very short fragments and duplicate chunks.
    output, seen = [], set()
    for heading, chunk in chunks:
        if len(chunk) < 40:
            continue
        key = hashlib.sha1(chunk.encode("utf-8")).hexdigest()
        if key not in seen:
            seen.add(key)
            output.append({"heading": heading, "text": chunk})
    return output

def index_paths(dim):
    folder = DATA_DIR / f"{dim}d"
    return folder, folder / "vectors.npy", folder / "chunks.json"

def save_index(dim, vectors, chunks, source_name):
    folder, vector_path, chunks_path = index_paths(dim)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(vector_path, np.asarray(vectors, dtype=np.float32))
    payload = {
        "dimension": dim,
        "model": MODEL_ID,
        "source": source_name,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chunks": chunks,
    }
    chunks_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

def load_index(dim):
    folder, vector_path, chunks_path = index_paths(dim)
    if not vector_path.exists() or not chunks_path.exists():
        return None
    vectors = np.load(vector_path, mmap_mode="r")
    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    return vectors, payload

def embed_chunks(chunks, dim, batch):
    model = load_model()
    texts = [f"title: {c['heading']} | text: {c['text']}" for c in chunks]
    vectors = model.encode(
        texts,
        prompt_name="Document",
        truncate_dim=dim,
        normalize_embeddings=True,
        batch_size=batch,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)

def search_index(query, dim, k):
    loaded = load_index(dim)
    if loaded is None:
        return None, 0.0
    vectors, payload = loaded
    model = load_model()
    start = time.perf_counter()
    qv = model.encode(
        [query],
        prompt_name="SearchQuery",
        truncate_dim=dim,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0].astype(np.float32)
    # Unit-normalized vectors: dot product is cosine similarity.
    scores = np.asarray(vectors, dtype=np.float32) @ qv
    elapsed = (time.perf_counter() - start) * 1000
    best = np.argsort(scores)[::-1][:k]
    results = []
    for idx in best:
        item = payload["chunks"][int(idx)]
        results.append({
            "Rank": len(results) + 1,
            "Score": float(scores[idx]),
            "Section": item.get("heading", "General"),
            "Chunk": item["text"],
        })
    return results, elapsed

def sample_queries():
    return [
        {"query": "How do solar panels convert sunlight into electricity?", "topic": "Renewable Energy"},
        {"query": "What is the difference between supervised and unsupervised machine learning?", "topic": "Artificial Intelligence"},
        {"query": "How does a central bank use interest rates to control inflation?", "topic": "Economics and Finance"},
        {"query": "What causes ocean currents and how do they affect climate?", "topic": "Climate and Oceanography"},
        {"query": "Explain how vaccines train the immune system.", "topic": "Biology and Public Health"},
        {"query": "What are the main stages in a secure software development lifecycle?", "topic": "Cybersecurity"},
        {"query": "How do lithium-ion batteries store and release energy?", "topic": "Energy Storage"},
        {"query": "What is the role of DNS when a browser opens a website?", "topic": "Computer Networks"},
        {"query": "How can urban planning reduce traffic congestion?", "topic": "Urban Planning"},
        {"query": "What is the purpose of supply chain inventory safety stock?", "topic": "Supply Chain Management"},
    ]

def sample_corpus():
    return r"""A PRACTICAL MULTI-DISCIPLINARY KNOWLEDGE HANDBOOK

RENEWABLE ENERGY
Renewable energy comes from sources that are naturally replenished, including sunlight, wind, moving water, geothermal heat and sustainably managed biomass. Solar photovoltaic panels use semiconductor materials to convert incoming photons into electrical energy. When light is absorbed, charge carriers are created and an electric field in the cell helps separate them, producing direct current. An inverter converts this electricity into alternating current for homes and businesses. Panel output depends on irradiance, orientation, shading, temperature, equipment efficiency and maintenance. Solar systems may be grid connected, paired with batteries, or designed for isolated sites.
Wind turbines convert the kinetic energy of moving air into rotational mechanical energy. Blades create lift, turning a rotor connected to a generator. Wind farms are planned around wind-resource measurements, grid access, ecological constraints and community impacts. Hydroelectric plants use the potential energy of elevated water, while geothermal facilities use heat from underground reservoirs. Renewable sources can reduce lifecycle greenhouse gas emissions, but planning must consider land use, mineral supply, recycling, intermittency and transmission infrastructure. A reliable electricity system combines generation diversity, flexible demand, storage, forecasting and stronger grids.

ARTIFICIAL INTELLIGENCE
Artificial intelligence is a broad field concerned with systems that perform tasks associated with perception, reasoning, language and decision-making. Machine learning is a subset of AI in which models learn statistical patterns from examples. In supervised learning, training data contains input-output pairs. Classification predicts categories, such as whether a transaction is fraudulent, while regression predicts numerical values, such as next month's demand. Unsupervised learning uses data without target labels to discover structure. Clustering groups similar observations, and dimensionality reduction creates compact representations of complex data.
Neural networks contain layers of connected computational units. Deep learning uses networks with many layers to learn hierarchical features. Transformers use attention mechanisms to relate tokens across a sequence and are widely used for language, vision and multimodal tasks. An embedding model maps text or other content into a numerical vector space where semantically related items can be close together. Evaluation should use held-out data and task-relevant measures. Accuracy alone can hide class imbalance; precision, recall, F1, calibration and error analysis may be necessary. Responsible AI also considers privacy, fairness, explainability, robustness, security and human oversight.

ECONOMICS AND FINANCE
Inflation is a sustained increase in the general price level, reducing the purchasing power of money. It can arise from strong aggregate demand, supply disruptions, rising input costs, expectations or monetary conditions. A central bank may raise policy interest rates to make borrowing more expensive, moderate spending and investment, and influence expectations. Monetary policy operates with delays and affects households and firms unevenly. Lower rates can encourage credit and economic activity but may also increase inflationary pressure if demand exceeds productive capacity.
Gross domestic product measures the market value of final goods and services produced within an economy during a period. It can be measured through production, expenditure or income approaches. Fiscal policy uses government spending and taxation to influence economic activity and public services. Financial markets connect savers and borrowers through instruments such as bonds, shares and loans. A bond represents debt and generally specifies payments, while equity represents an ownership claim. Risk and return are related but not identical: diversification can reduce exposure to individual assets, but it cannot eliminate all market risk. Financial decisions should account for time horizon, liquidity, costs, uncertainty and personal circumstances.

CLIMATE AND OCEANOGRAPHY
Earth's climate system includes the atmosphere, oceans, land, ice and living organisms. Greenhouse gases such as carbon dioxide and methane absorb and re-emit infrared radiation, affecting the planet's energy balance. Human activities, especially fossil-fuel combustion, deforestation and industrial processes, have increased atmospheric greenhouse gas concentrations. Climate change influences heat extremes, precipitation patterns, sea level, ecosystems and risks to infrastructure. Adaptation reduces harm from actual or expected impacts, while mitigation reduces the sources of greenhouse gas emissions or increases their sinks.
Ocean circulation redistributes heat, salt, nutrients and carbon. Surface currents are influenced by wind, Earth's rotation and the shape of ocean basins. Deep circulation is driven partly by differences in water density related to temperature and salinity, a process often called thermohaline circulation. The ocean absorbs much of the excess heat in the climate system and also takes up carbon dioxide, which changes seawater chemistry and contributes to ocean acidification. El Niño and La Niña are phases of the El Niño–Southern Oscillation, a coupled ocean-atmosphere pattern in the tropical Pacific that affects weather in many regions.

BIOLOGY AND PUBLIC HEALTH
The human immune system protects the body through coordinated innate and adaptive responses. Innate immunity provides rapid, broad protection through barriers, immune cells and inflammatory signals. Adaptive immunity involves B cells, which can produce antibodies, and T cells, which coordinate responses or destroy infected cells. Immunological memory allows the body to respond more rapidly after a later encounter with a pathogen. Vaccines safely expose the immune system to an antigen or instructions for producing an antigen, training immune responses without requiring the person to experience the full disease.
Public health focuses on protecting and improving the health of populations through prevention, surveillance, policy and community action. Epidemiology studies the distribution and determinants of health-related events. Incidence measures new cases over a period, while prevalence measures existing cases in a population at a point or over a period. Clinical trials assess safety and effectiveness using defined protocols, comparison groups and statistical analysis. Good health communication explains benefits, limitations and uncertainty clearly. Clean water, sanitation, nutrition, vaccination, education and accessible healthcare are important determinants of population health.

CYBERSECURITY
Cybersecurity protects systems, networks, applications and information from unauthorized access, disruption or damage. The confidentiality, integrity and availability model is a foundational way to describe security objectives. Confidentiality limits information access to authorized parties. Integrity protects information against unauthorized modification. Availability ensures that systems and data can be accessed when needed. Common threats include phishing, credential theft, ransomware, software vulnerabilities, misconfiguration and denial-of-service attacks.
A secure software development lifecycle integrates security activities into requirements, design, implementation, testing, deployment and maintenance. Threat modeling identifies valuable assets, trust boundaries, possible attackers and abuse cases before implementation. Secure coding practices include input validation, output encoding, parameterized database queries, dependency management and careful error handling. Multi-factor authentication combines independent evidence such as something a person knows, has or is. Backups should be protected and restoration should be tested. Incident response includes preparation, detection, containment, eradication, recovery and lessons learned. Security is an ongoing risk-management process rather than a one-time product feature.

ENERGY STORAGE
Energy storage helps balance differences between when electricity is generated and when it is consumed. Lithium-ion batteries move lithium ions between electrodes during charging and discharging. During discharge, electrochemical reactions drive electrons through an external circuit, supplying electrical power. Battery performance depends on chemistry, cell design, temperature, charge rate, depth of discharge and age. A battery management system monitors voltage, current and temperature, estimates state of charge and helps protect cells from unsafe operating conditions.
Pumped hydro storage moves water to an elevated reservoir when electricity is abundant and releases it through turbines when power is needed. Thermal storage stores energy as heat or cold, while compressed-air systems store energy using pressurized air. Each technology has different response times, duration, efficiency, geographic requirements, costs and material needs. Selecting storage requires matching the application: frequency regulation may need fast response, while shifting solar energy into evening hours may require several hours of discharge. Recycling, safety, supply chains and end-of-life management are important parts of storage planning.

COMPUTER NETWORKS
A computer network connects devices so they can exchange data and share resources. The Internet is a network of networks that uses a suite of protocols, including the Internet Protocol. IP addresses identify interfaces for routing packets. The Domain Name System translates human-readable domain names into records such as IP addresses. When a browser opens a website, it commonly performs DNS resolution, establishes a transport connection, negotiates encryption with TLS for HTTPS, sends an HTTP request and receives a response.
Routers forward packets between networks, while switches connect devices within local networks. TCP provides ordered, reliable byte-stream delivery using acknowledgements and retransmission. UDP provides datagrams without the same built-in reliability guarantees and is useful for applications that value low latency or implement their own recovery. HTTP defines request and response semantics for web communication. Caching can reduce latency and network load by reusing previously retrieved content. Network troubleshooting often checks physical connectivity, IP configuration, DNS resolution, routing, firewall rules, transport ports and application behavior in a layered sequence.

URBAN PLANNING
Urban planning coordinates land use, transport, housing, public space, infrastructure and environmental protection. Compact mixed-use neighborhoods place homes, jobs, shops and services closer together, making walking, cycling and public transport more practical. Transit-oriented development concentrates activity around high-quality public transport. A connected street network offers multiple routes and can distribute traffic more effectively than a layout dominated by disconnected cul-de-sacs.
Traffic congestion occurs when travel demand approaches or exceeds available road capacity. Road widening can temporarily increase capacity, but induced demand may attract additional driving. Demand management includes reliable public transport, safe walking and cycling routes, parking policy, congestion pricing and flexible work arrangements. Urban green infrastructure, including trees, parks, wetlands and permeable surfaces, can reduce heat exposure and manage stormwater. Effective planning uses demographic data, accessibility measures, public consultation, safety analysis and long-term maintenance budgets.

SUPPLY CHAIN MANAGEMENT
A supply chain coordinates suppliers, manufacturers, warehouses, transport providers, retailers and customers. Supply chain management aims to deliver the right product, in the right quantity, at the right time and cost while maintaining quality and resilience. Forecasting estimates future demand using historical sales, seasonality, promotions, market conditions and other signals. Forecast errors create costs through excess inventory, stockouts, expediting and lost sales.
Safety stock is additional inventory held to protect against uncertainty in demand or replenishment lead time. Reorder point policies trigger replenishment when inventory position reaches a defined threshold. The reorder point often combines expected demand during lead time with safety stock. The economic order quantity model balances ordering costs and holding costs under simplifying assumptions. Supplier diversification, visibility, contingency planning and flexible logistics can improve resilience. Performance measures include on-time delivery, order cycle time, inventory turns, fill rate, forecast accuracy and total landed cost. Sustainability considerations include packaging, transport emissions, labor practices and product circularity.

DATA ENGINEERING AND DATABASES
Data engineering builds systems that collect, validate, transform, store and deliver data for operational applications and analysis. A relational database organizes information into tables with rows, columns, keys and constraints. SQL is used to define, query and manipulate relational data. Indexes can accelerate lookups but require storage and can slow writes. Transactions group operations so they satisfy properties commonly summarized as ACID: atomicity, consistency, isolation and durability.
A data warehouse is designed for analytical queries across integrated historical data. A data lake stores data in varied formats, often before a fixed schema is applied. ETL extracts, transforms and loads data, while ELT loads data before transformations are performed in the target platform. Data quality includes completeness, validity, consistency, uniqueness and timeliness. A vector database stores vector representations and supports similarity search, often alongside metadata filters. Retrieval-augmented generation combines retrieval of relevant source material with a language model that uses that material to formulate a response. Chunking, embedding quality, metadata, retrieval evaluation and source-grounded answer generation all affect RAG performance.

PROJECT MANAGEMENT
Project management applies methods and tools to deliver a defined outcome within constraints such as scope, schedule, budget, quality and risk. A project charter explains purpose, objectives, stakeholders, authority and high-level constraints. Work breakdown structures divide deliverables into manageable components. A schedule links activities, dependencies, durations and milestones. The critical path is the longest dependency path that determines the earliest possible project completion under the schedule assumptions.
Risk management identifies uncertain events, estimates likelihood and impact, assigns owners and plans responses. Agile approaches deliver work iteratively, gather feedback and adapt priorities. A sprint is a time-boxed period in which a team aims to complete a selected set of work. Kanban visualizes workflow and limits work in progress to improve flow. Project reporting should communicate progress, blockers, decisions, changes and forecast outcomes. Successful delivery also depends on stakeholder alignment, clear acceptance criteria, change control and learning from retrospectives.
"""

st.markdown("""
**How this benchmark works:** one source document → one shared chunk set → separate vector indexes for each selected dimension. The app uses the model's text encoder only, because this experiment compares text retrieval. Image/audio/video embeddings need a separate multimodal ingestion workflow.
""")

tab1, tab2, tab3 = st.tabs(["1 · Build index", "2 · Search", "3 · Compare dimensions"])

with tab1:
    st.subheader("Choose a document")
    source_choice = st.radio("Source", ["Built-in multi-topic sample document", "Upload my document"], horizontal=True)
    source_name = "sample_multitopic_document.txt"
    if source_choice == "Built-in multi-topic sample document":
        document_text = sample_corpus()
        st.info(f"Built-in benchmark corpus: {len(document_text):,} characters across 12 subject areas.")
        with st.expander("Preview sample document"):
            st.text(document_text[:5000] + "\n\n[Preview truncated]")
    else:
        upload = st.file_uploader("Upload TXT, MD, PDF or DOCX", type=["txt", "md", "pdf", "docx"])
        document_text = ""
        if upload:
            try:
                document_text = read_upload(upload)
                source_name = upload.name
                st.success(f"Extracted {len(document_text):,} characters from {upload.name}")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

    if document_text:
        chunks = split_into_chunks(document_text, chunk_size, overlap)
        st.write(f"**Chunk preview:** {len(chunks)} chunks generated using the current chunk settings.")
        if chunks:
            with st.expander("Inspect first five chunks"):
                for i, c in enumerate(chunks[:5], 1):
                    st.markdown(f"**Chunk {i} · {c['heading']}**")
                    st.write(c["text"])
        col1, col2 = st.columns([1, 2])
        with col1:
            if st.button(f"Embed and save {dimension}-D index", type="primary", use_container_width=True):
                if not chunks:
                    st.error("No usable chunks were created.")
                else:
                    try:
                        with st.spinner(f"Embedding {len(chunks)} chunks at {dimension} dimensions..."):
                            start = time.perf_counter()
                            vectors = embed_chunks(chunks, dimension, batch_size)
                            elapsed = time.perf_counter() - start
                            save_index(dimension, vectors, chunks, source_name)
                            st.session_state["active_source"] = source_name
                            st.session_state["active_chunks"] = chunks
                            st.success(f"Saved {len(chunks)} vectors in {elapsed:.1f}s.")
                            st.metric("Vector matrix", f"{vectors.shape[0]} × {vectors.shape[1]}")
                            st.metric("Raw float32 vector size", f"{vectors.nbytes / (1024**2):.2f} MB")
                    except Exception as exc:
                        st.exception(exc)
        with col2:
            st.caption(f"Local storage path: `{(DATA_DIR / f'{dimension}d').as_posix()}/`")
            st.caption("The index survives app reruns and server restarts as long as the local filesystem is persistent. Streamlit session state is temporary and resets when the session ends.")

with tab2:
    st.subheader("Semantic search")
    available = {d: load_index(d) is not None for d in DIMENSIONS}
    ready = [d for d, ok in available.items() if ok]
    if not ready:
        st.warning("Build an index first in the Build index tab.")
    else:
        selected_dim = st.selectbox("Search index dimension", ready, index=ready.index(dimension) if dimension in ready else 0)
        q_examples = sample_queries()
        chosen_query = st.selectbox("Sample query", ["Type my own query"] + [q["query"] for q in q_examples])
        query = st.text_input("Search query", value="" if chosen_query == "Type my own query" else chosen_query)
        if st.button("Search", type="primary"):
            if not query.strip():
                st.warning("Enter a query.")
            else:
                try:
                    with st.spinner("Searching local vectors..."):
                        results, elapsed = search_index(query, selected_dim, top_k)
                    st.metric("Search + query-embedding time", f"{elapsed:.1f} ms")
                    for result in results:
                        with st.container(border=True):
                            st.markdown(f"**#{result['Rank']} · {result['Section']}**")
                            st.caption(f"Cosine similarity: {result['Score']:.4f}")
                            st.write(result["Chunk"])
                except Exception as exc:
                    st.exception(exc)

with tab3:
    st.subheader("Run the same benchmark at all four dimensions")
    st.write("The app builds or refreshes each dimension's index from the same chunks, then tests the same ten labelled sample queries. Hit@5 means at least one chunk from the expected topic appears in the top five.")
    st.warning("This benchmark's topic labels are ground truth for the built-in sample corpus. For your own uploaded document, use the Search tab or add your own labelled evaluation queries.")
    if st.button("Build all dimensions + run benchmark", type="primary"):
        if source_choice == "Built-in multi-topic sample document":
            bench_text = sample_corpus()
            bench_name = "sample_multitopic_document.txt"
        elif 'document_text' in locals() and document_text:
            bench_text = document_text
            bench_name = source_name
        else:
            bench_text = ""
            bench_name = "uploaded_document"
        if not bench_text:
            st.error("Select or upload a document in the Build index tab first.")
        else:
            bench_chunks = split_into_chunks(bench_text, chunk_size, overlap)
            if not bench_chunks:
                st.error("No chunks available.")
            else:
                model = load_model()
                queries = sample_queries()
                rows = []
                progress = st.progress(0)
                status = st.empty()
                for ix, dim in enumerate(DIMENSIONS):
                    status.write(f"Embedding and evaluating {dim}-D...")
                    try:
                        vecs = embed_chunks(bench_chunks, dim, batch_size)
                        save_index(dim, vecs, bench_chunks, bench_name)
                        hit_count, reciprocal_ranks, latencies = 0, [], []
                        for q in queries:
                            results, elapsed = search_index(q["query"], dim, 5)
                            latencies.append(elapsed)
                            first_relevant_rank = None
                            for r in results:
                                if r["Section"].strip().lower() == q["topic"].lower():
                                    first_relevant_rank = r["Rank"]
                                    break
                            if first_relevant_rank:
                                hit_count += 1
                                reciprocal_ranks.append(1.0 / first_relevant_rank)
                            else:
                                reciprocal_ranks.append(0.0)
                        rows.append({
                            "Dimension": dim,
                            "Hit@5": hit_count / len(queries),
                            "MRR@5": float(np.mean(reciprocal_ranks)),
                            "Avg query time (ms)": float(np.mean(latencies)),
                            "Vector size (MB)": float(vecs.nbytes / (1024**2)),
                            "Chunks": len(bench_chunks),
                        })
                    except Exception as exc:
                        st.error(f"{dim}-D failed: {exc}")
                    progress.progress((ix + 1) / len(DIMENSIONS))
                status.success("Benchmark finished.")
                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    best = max(rows, key=lambda r: (r["Hit@5"], r["MRR@5"], -r["Avg query time (ms)"]))
                    st.success(f"Best result by Hit@5, then MRR@5, then latency: {best['Dimension']}-D.")
                    st.bar_chart(df.set_index("Dimension")[["Hit@5", "MRR@5"]])
                    st.download_button("Download benchmark CSV", df.to_csv(index=False), "embeddinggemma2_dimension_benchmark.csv", "text/csv")
    st.caption("Timing includes query embedding and in-memory dot-product search; it excludes model download and initial model loading. Results depend on CPU, thread settings, chunking and source content.")

st.divider()
st.caption("Local index files are stored under ./local_indexes/embeddinggemma2/. Keep this folder private if your documents are sensitive. Do not deploy sensitive documents to a public app without authentication and appropriate storage controls.")
