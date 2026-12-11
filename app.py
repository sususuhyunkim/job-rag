"""간단한 데모 화면:  streamlit run app.py"""
import streamlit as st
import simple_rag as S

st.set_page_config(page_title="IT 채용공고 기술 Q&A (일반 RAG)", layout="wide")
st.title("IT 채용공고 기술 트렌드 Q&A — 일반 RAG")


@st.cache_resource
def get_retriever():
    return S.Retriever()


r = get_retriever()
with st.sidebar:
    use_filter = st.checkbox("기술 사전 필터 사용", value=True)
    mode = st.radio("검색 방식", ["hybrid", "dense", "bm25"], index=0)
    k = st.slider("근거 공고 수", 3, 15, 8)

q = st.text_input("질문", placeholder="예) 토스 백엔드 공고에서 가장 많이 요구하는 언어는?")
if q:
    with st.spinner("검색하고 답변을 만드는 중..."):
        ans, ctx = S.answer(q, r, k=k, use_filter=use_filter, mode=mode, return_context=True)
    st.markdown(ans)
    with st.expander("검색 조건과 근거 공고 보기"):
        st.write("질문에서 찾은 조건:", ctx["filters"])
        if ctx["stats"]:
            st.text(ctx["stats"])
        for h in ctx["hits"]:
            st.markdown(f"**[{h['company']}] {h['title']}** — {h['role']} / {h['section']}")
