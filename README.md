# Document-Assistant-AI



* Used prompt to create the Document assistant

_ 1. Create a simple Streamlit AI Document Assistant. Use one app.py and requirements.txt and readme.md file. 

Start with PDF, DOCX, TXT and MD upload. Extract text and show the extracted document information. Keep the code simple and easy to explain.

Add document extraction for PDF, DOCX, TXT and MD. Create separate extraction functions and preserve filename and page number where available. 

Add text chunking to the app. Split extracted text into manageable overlapping chunks and keep filename and page metadata with every chunk. Show the number of created chunks.

Add Sentence Transformers embeddings for all document chunks. Store the embeddings and their metadata so they can be reused for questions without creating them again.

Add FAISS vector search. Convert the user's question into an embedding and retrieve the most semantically relevant document chunks.

Add simple keyword search over the document chunks. Score chunks based on matching important words from the user's question.

Combine semantic search and keyword search into one hybrid search function. Rank and return the most relevant chunks using both scores. Keep the metadata.

Connect Groq to the existing app. Send the user's question together with the retrieved document chunks as context. 

Make the model answer only from the provided context and say when the information is not available.

After every answer, show the retrieved sources below it. Display filename, page number when available, and the retrieved text chunk.

Add Google Drive as another document source. Let the user paste a Drive file or folder link and load supported PDF, DOCX, TXT and MD files.

Send the loaded files through the same extraction, chunking, embedding and hybrid-search pipeline. Keep local upload working.

Optimize the app so documents are processed and embedded once. Do not recreate embeddings for every question.

Use Streamlit session state and cache where appropriate.

Move the Groq API key to Streamlit secrets using GROQ_API_KEY. Never hardcode the API key in app.py.

Make sure the app does not give any error.. recheck the model versions and requirements.
