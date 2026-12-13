import streamlit as st
from rag import pages, chunks, index, retrieve, whole_document, answer
st.set_page_config(page_title='AskMyPDF',page_icon='📚')
st.title('AskMyPDF')
st.caption('Codegnan | Open Saturday | Episode 06')
st.sidebar.info('Retrieved PDF passages and questions are sent to the LLM provider (Groq or Gemini). Use public or synthetic documents only for this demo.')
files=st.sidebar.file_uploader('Upload text-based PDFs',type=['pdf'],accept_multiple_files=True)
if st.sidebar.button('Build knowledge base',disabled=not files):
    st.session_state.pop('collection',None)
    st.session_state.messages=[]
    try:
        with st.spinner('Extracting, chunking and embedding...'):
            page_records=[p for f in files for p in pages(f,f.name)]
            blank=sum(1 for p in page_records if len(p['text'])<20)
            records=chunks(page_records)
            st.session_state.collection=index(records)
        st.sidebar.success(f'Indexed {len(page_records)} pages as {len(records)} chunks')
        if blank: st.sidebar.warning(f'{blank} of {len(page_records)} pages have no readable text (scanned images?). Those pages cannot be searched.')
    except Exception as e: st.error(str(e))
if 'collection' not in st.session_state:
    st.info('Upload PDFs and build your knowledge base to begin.')
    st.stop()
kb=st.session_state.collection
whole=whole_document(kb)
if whole:
    st.sidebar.caption('Short document: every question uses the entire PDF.')
    k=None
else:
    k=st.sidebar.slider('Top-K passages',1,10,5)
    st.sidebar.caption('Long document: each question uses the Top-K most relevant passages. Ask specific questions; whole-book summaries are not supported.')
for role,content,sources in st.session_state.get('messages',[]):
    with st.chat_message(role):
        st.markdown(content)
        if sources:
            with st.expander('Retrieved evidence'):
                for i,h in enumerate(sources,1): st.write(f'[{i}] {h["source"]}, page {h["page"]}',h['text'])
if q:=st.chat_input('Ask a question about your PDFs'):
    st.session_state.messages.append(('user',q,[]))
    with st.chat_message('user'): st.write(q)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Retrieving evidence and generating answer...'):
                hits=whole or retrieve(kb,q,k)
                result=answer(q,hits)
            st.markdown(result)
            with st.expander('Retrieved evidence'):
                for i,h in enumerate(hits,1): st.write(f'[{i}] {h["source"]}, page {h["page"]}',h['text'])
            st.session_state.messages.append(('assistant',result,hits))
        except Exception as e: st.error(str(e))