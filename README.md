# Document-Assistant-AI



* Used prompt to create the Document assistant

1. Create a simple Streamlit AI Document Assistant. Use one app.py and requirements.txt and readme.md file. 

2. Start with PDF, DOCX, TXT and MD upload. Extract text and show the extracted document information. Keep the code simple and easy to explain.

3. Add document extraction for PDF, DOCX, TXT and MD. Create separate extraction functions and preserve filename and page number where available. 

4. Add text chunking to the app. Split extracted text into manageable overlapping chunks and keep filename and page metadata with every chunk. Show the number of created chunks.

5. Add Sentence Transformers embeddings for all document chunks. Store the embeddings and their metadata so they can be reused for questions without creating them again.

6. Add FAISS vector search. Convert the user's question into an embedding and retrieve the most semantically relevant document chunks.

7. Add simple keyword search over the document chunks. Score chunks based on matching important words from the user's question.

8. Combine semantic search and keyword search into one hybrid search function. Rank and return the most relevant chunks using both scores. Keep the metadata.

9. Connect Groq to the existing app. Send the user's question together with the retrieved document chunks as context. 

10. Make the model answer only from the provided context and say when the information is not available.

11. After every answer, show the retrieved sources below it. Display filename, page number when available, and the retrieved text chunk.

12. Add Google Drive as another document source. Let the user paste a Drive file or folder link and load supported PDF, DOCX, TXT and MD files.

13. Send the loaded files through the same extraction, chunking, embedding and hybrid-search pipeline. Keep local upload working.

14. Optimize the app so documents are processed and embedded once. Do not recreate embeddings for every question.

15. Use Streamlit session state and cache where appropriate.

16. Move the Groq API key to Streamlit secrets using GROQ_API_KEY. Never hardcode the API key in app.py.

17. Make sure the app does not give any error.. recheck the model versions and requirements.



Screen of the created Document Assistant Application

<img width="1902" height="991" alt="image" src="https://github.com/user-attachments/assets/a6960b9d-231c-4405-82e3-f8e24eab7f0f" />


<img width="1494" height="1025" alt="image" src="https://github.com/user-attachments/assets/759a6fd0-d6ad-4ff8-8179-4379ef98b074" />



Below are the sample question can be asked in the application?

1.What is the maximum staff car loan?
2.When is a medical certificate needed?
3.What rating is needed for promotion?



week 4  2026-12-21 Session
