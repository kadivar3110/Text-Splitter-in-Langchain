from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader , PyPDFLoader
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader(file_path="D:\LangChain 2.0\Chapter 11\Chapter2-Regression-SimpleLinearRegressionAnalysis.pdf")

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0, 
    separator = " "

)

# result = splitter.split_text(text)

result = splitter.split_documents(docs)
## here the result is 100 size's of chunks 
print(result[11])
