import re
import torch
import torch.nn.functional as F
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModel
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

st.set_page_config(
    page_title="MedRec | NLP Medicine Recommender",
    page_icon="💊",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading BioBERT model... (first run only)")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.2")
    model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.2")
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="Loading precomputed medicine embeddings...")
def load_data():
    train_df = pd.read_csv("train_df.csv")
    train_embeddings = torch.load("train_embeddings.pt", map_location="cpu")
    return train_df, train_embeddings


@st.cache_resource(show_spinner="Downloading NLTK resources...")
def load_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()


tokenizer, model = load_model()
train_df, train_embeddings = load_data()
stop_words, lemmatizer = load_nltk()

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(
        input_mask_expanded.sum(dim=1), min=1e-9
    )


def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = mean_pooling(outputs, inputs["attention_mask"])
    embedding = F.normalize(embedding, p=2, dim=1)
    return embedding


def get_cosine_similarity(query_embedding, train_embeddings):
    return (train_embeddings @ query_embedding.T).squeeze(dim=1)


def preprocess_query(query):
    query = query.lower()
    query = query.replace("covid-19", "covid19")
    query = re.sub(r"type\s+2", "type2", query)
    query = re.sub(r"([^a-zA-Z0-9\s])", r" ", query)
    query = re.sub(r"[^a-zA-Z0-9\s]", " ", query)
    query = re.sub(r"\s+", " ", query).strip()

    tokens = word_tokenize(query)
    filtered_tokens = [t for t in tokens if t not in stop_words]
    query = " ".join([lemmatizer.lemmatize(t) for t in filtered_tokens])
    return query


def recommend_medicines_biobert(query, top_n=5):
    cleaned_query = preprocess_query(query)
    query_embedding = get_embedding(cleaned_query)
    similarities = get_cosine_similarity(query_embedding, train_embeddings)
    scores, top_indices = torch.topk(similarities, k=top_n)

    cols = ["Medicine Name", "Uses", "Average Review %"]
    if "Image URL" in train_df.columns:
        cols.append("Image URL")
    if "Composition" in train_df.columns:
        cols.append("Composition")
    if "Side_effects" in train_df.columns:
        cols.append("Side_effects")
    if "Manufacturer" in train_df.columns:
        cols.append("Manufacturer")

    results = train_df.iloc[top_indices.cpu().numpy()][cols].copy()
    results["Similarity Score"] = scores.cpu().numpy()
    results = results.reset_index(drop=True)
    return results

st.title("💊 NLP-Based Medicine Recommendation System")
st.caption("BUiD · CSAI411 — Introduction to NLP | BioBERT embeddings + Cosine Similarity")

st.markdown(
    "Describe a medical condition or symptom in plain English, and the system "
    "will recommend the most relevant medicines using BioBERT semantic search."
)
st.info(
    "⚠️ **Disclaimer:** This tool is for informational purposes only and is not "
    "a substitute for professional medical advice. Please consult a licensed "
    "doctor or pharmacist before taking any medication."
)

col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input(
        "Search by condition or symptom",
        placeholder="e.g. treatment for type 2 diabetes, medicine for headache...",
        label_visibility="collapsed",
    )
with col2:
    top_n = st.selectbox("Results", [3, 5, 10], index=1, label_visibility="collapsed")

search_clicked = st.button("🔍 Search", type="primary", use_container_width=False)

# Example quick-pick queries
st.markdown("**Try an example:**")
example_cols = st.columns(4)
examples = [
    "treatment for type 2 diabetes",
    "medicine for headache",
    "relief from nausea and vomiting",
    "antibiotic for bacterial infection",
]
clicked_example = None
for c, ex in zip(example_cols, examples):
    if c.button(ex, use_container_width=True):
        clicked_example = ex

final_query = clicked_example if clicked_example else query

if (search_clicked or clicked_example) and final_query.strip():
    with st.spinner("Searching with BioBERT..."):
        results = recommend_medicines_biobert(final_query, top_n=top_n)

    st.success(f"Top {len(results)} recommendations for: \"{final_query}\"")

    for i, row in results.iterrows():
        with st.container(border=True):
            img_col, info_col = st.columns([1, 4])

            with img_col:
                if "Image URL" in row and isinstance(row["Image URL"], str) and row["Image URL"].startswith("http"):
                    st.image(row["Image URL"], width=110)
                else:
                    st.markdown("🖼️ *No image*")

            with info_col:
                st.markdown(f"### #{i+1}  {row['Medicine Name']}")
                st.markdown(f"**Uses:** {row['Uses']}")

                meta_cols = st.columns(3)
                meta_cols[0].metric("Similarity Score", f"{row['Similarity Score']:.3f}")
                if "Average Review %" in row:
                    meta_cols[1].metric("Average Review %", f"{row['Average Review %']}%")
                if "Manufacturer" in row and pd.notna(row.get("Manufacturer")):
                    meta_cols[2].metric("Manufacturer", str(row["Manufacturer"])[:20])

                if "Composition" in row and pd.notna(row.get("Composition")):
                    with st.expander("Composition"):
                        st.write(row["Composition"])

                if "Side_effects" in row and pd.notna(row.get("Side_effects")):
                    with st.expander("Side Effects"):
                        st.write(row["Side_effects"])

elif search_clicked and not final_query.strip():
    st.warning("Please enter a query first.")

with st.sidebar:
    st.header("About this system")
    st.markdown("""
    This application recommends medicines based on symptoms or medical conditions
    using BioBERT embeddings and cosine similarity.
    """)
    st.divider()
    st.caption("CSAI411 — Introduction to NLP\nBUiD")