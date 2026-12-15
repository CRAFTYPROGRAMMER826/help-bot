from pathlib import Path
import pandas as pd
import streamlit as st
from main import RAGPipeline
from ingestion import QUESTIONS_PATH

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'answers.csv'

st.set_page_config(page_title='Hearth Fibre | Help Centre', page_icon='📡', layout='wide')

@st.cache_resource
def get_pipeline():
    return RAGPipeline()

st.title('Hearth Fibre | Help Centre')
st.caption('Answers grounded in the help centre, with article citations.')
try:
    pipeline = get_pipeline()
except Exception as exc:
    st.error(f'Pipeline initialization failed: {exc}')
    st.stop()

cols = st.columns(3)
cols[0].metric('Articles', len(pipeline.articles))
cols[1].metric('Active policies', len(pipeline.active_articles))
cols[2].metric('Superseded', len(pipeline.articles)-len(pipeline.active_articles))
chat, batch = st.tabs(['Ask a question', 'Batch results'])


def show_answer(result):
    st.write(result['answer'])
    ids = result.get('article_ids', [])
    st.caption('Status: ' + result.get('status', 'Unknown') + ' | Sources: ' + (', '.join(ids) or 'None'))
    sources = result.get('retrieved_articles', [])
    for a in sources:
        if a['id'] in ids:
            with st.expander(f"{a['id']} — {a['title']} ({a['date']})"):
                st.markdown(a['content'])
    if sources:
        with st.expander('Retrieval diagnostics'):
            st.dataframe(pd.DataFrame([{k: a.get(k) for k in ('id','title','cosine_score','bm25_score','rrf_score')} for a in sources]), hide_index=True)

with chat:
    if 'history' not in st.session_state:
        st.session_state.history = []
    if st.button('Clear chat'):
        st.session_state.history = []
    for item in st.session_state.history:
        with st.chat_message('user'):
            st.write(item['question'])
        with st.chat_message('assistant'):
            show_answer(item['result'])
    question = st.chat_input('Ask about your broadband')
    if question and question.strip():
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Searching policies and generating an answer...'):
                    result = pipeline.answer_question(question)
                show_answer(result)
                st.session_state.history.append({'question': question, 'result': result})
            except Exception as exc:
                st.error(f'Unable to process this request: {exc}')

with batch:
    st.subheader('60-question assessment')
    st.caption('Run uv run main.py in a separate terminal to generate the required CSV. Refresh below to see completed rows. Do not start a second batch while one is running.')
    st.button('Refresh results')
    if OUTPUT.exists():
        try:
            raw = OUTPUT.read_bytes()
            from io import BytesIO
            results = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
            questions = pd.read_csv(QUESTIONS_PATH, dtype=str, keep_default_na=False)
            cited = results['article_ids'].str.strip().ne('')
            cards = st.columns(3)
            cards[0].metric('Rows produced', f'{len(results)}/{len(questions)}')
            cards[1].metric('With citations', int(cited.sum()))
            cards[2].metric('Without citations', int((~cited).sum()))
            st.caption('Citation counts are not answer accuracy or answer-status counts; see the terminal report for statuses.')
            st.dataframe(questions.merge(results, on='id', how='inner'), hide_index=True, use_container_width=True)
            st.download_button('Download answers.csv', raw, file_name='answers.csv', mime='text/csv')
        except Exception as exc:
            st.warning(f'CSV is not ready or could not be read: {exc}')
    else:
        st.info('No batch output yet. Run uv run main.py to generate it.')
