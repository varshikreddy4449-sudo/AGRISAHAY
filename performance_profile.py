"""
Performance Profiling Script for AgriSahai AI
Measures startup time and component loading time
"""
import time
import streamlit as st

st.set_page_config(page_title="Performance Profiler", layout="wide")

st.title("AgriSahai AI - Performance Profiler")

col1, col2 = st.columns(2)

# Profiling metrics
with col1:
    st.header("⏱️ Load Times")
    
    with st.spinner("Measuring component loading times..."):
        # Measure imports
        start = time.time()
        from backend.embedding import load_embedding_model, create_faiss_index
        from backend.llm import initialize_groq_client
        import_time = time.time() - start
        
        # Measure embedding model load
        start = time.time()
        model = load_embedding_model()
        embed_time = time.time() - start
        
        # Measure FAISS creation (default docs)
        default_docs = tuple([
            "For wheat crop, irrigation should be done every 20 to 25 days depending on soil moisture.",
            "If tomato leaves are curling, it may be due to viral infection or overwatering.",
            "To control aphids in cotton, use neem oil spray or recommended insecticides.",
            "DAP fertilizer is usually applied during sowing stage for better root growth.",
            "Yellow leaves in rice may indicate nitrogen deficiency.",
            "If pests are attacking chilli plants, use neem-based pesticides or consult agricultural officer for recommended spray.",
            "For improving soil fertility, farmers should use organic compost and rotate crops regularly.",
            "If sugarcane crop shows red rot disease symptoms, remove infected plants and use resistant varieties.",
            "If brinjal has fruit borer problem, use pheromone traps and recommended pesticide spray."
        ])
        
        start = time.time()
        index, _, _ = create_faiss_index(default_docs)
        faiss_time = time.time() - start
        
        # Measure LLM client init
        start = time.time()
        try:
            client = initialize_groq_client()
            llm_time = time.time() - start
        except:
            llm_time = 0
    
    st.metric("Import Modules", f"{import_time:.2f}s", delta="Baseline")
    st.metric("Load Embedding Model", f"{embed_time:.2f}s ⚠️" if embed_time > 2 else f"{embed_time:.2f}s ✓")
    st.metric("FAISS Index Creation", f"{faiss_time:.2f}s ⚙️" if faiss_time > 1 else f"{faiss_time:.2f}s ✓")
    if llm_time > 0:
        st.metric("Initialize Groq Client", f"{llm_time:.2f}s ✓")
    
    total = import_time + embed_time + faiss_time + (llm_time or 0)
    st.metric("**Total Startup Time**", f"**{total:.2f}s**", delta="Target: <3s")

with col2:
    st.header("💡 Optimization Tips")
    
    if embed_time > 2:
        st.warning("⚠️ **Embedding model load is slow (>2s)**\n- Consider using a smaller model\n- Enable GPU if available")
    else:
        st.success("✓ Embedding model optimized")
    
    if faiss_time > 1:
        st.info("ℹ️ **FAISS caching enabled**\n- Should only run once per session")
    
    if import_time > 0.5:
        st.warning("⚠️ **Import time is significant**\n- Consider lazy imports for non-essential modules")
    
    st.markdown("---")
    st.subheader("Next Steps")
    st.markdown("""
    1. **CSS caching:** ✓ Enabled via `@st.cache_resource`
    2. **FAISS caching:** ✓ Enabled via `@st.cache_resource`
    3. **Background image:** ✓ Optimized (w=800, q=70)
    4. **Animations:** ⚠️ Consider disabling on low-end devices
    5. **Lazy imports:** TODO - Defer heavy imports until needed
    """)

st.markdown("---")
st.info("**Performance Goal:** < 3 seconds startup on localhost\n\n**Recommended optimizations completed:**\n- FAISS index caching\n- CSS caching\n- Background image optimization")
