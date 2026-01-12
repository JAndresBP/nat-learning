
import logging

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from nat.data_models.component_ref import EmbedderRef
import os

logger = logging.getLogger(__name__)


class TextFileIngestFunctionConfig(FunctionBaseConfig, name="text_file_ingest"):
    """
    Configuration for the text file ingestion function.
    """
    ingest_glob: str
    description: str
    chunk_size: int = 1024
    embedder_name: EmbedderRef = "nvidia/nv-embedqa-e5-v5"

@register_function(config_type=TextFileIngestFunctionConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def text_file_ingest_function(config: TextFileIngestFunctionConfig, builder: Builder):
    """
    Registers a function (addressable via `text_file_ingest` in the configuration).
    This registration ensures a static mapping of the function type, `text_file_ingest`, to the `TextFileIngestFunctionConfig` configuration object.

    Args:
        config (TextFileIngestFunctionConfig): The configuration for the function.
        builder (Builder): The builder object.

    Returns:
        FunctionInfo: The function info object for the function.
    """
    from langchain_classic.tools.retriever import create_retriever_tool
    from langchain_community.document_loaders import DirectoryLoader
    from langchain_community.document_loaders.pdf import PyPDFLoader 
    from langchain_community.vectorstores import USearch
    from langchain_core.embeddings import Embeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    logger.info("Generating docs for the directory: %s", config.ingest_glob)
    embeddings: Embeddings = await builder.get_embedder(config.embedder_name, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    (ingest_dir, ingest_glob) = os.path.split(config.ingest_glob)

    logger.info("Ingesting files from directory: %s with glob: %s", ingest_dir, ingest_glob)

    ##test glob pattern
    

    loader = DirectoryLoader(ingest_dir, glob=ingest_glob, loader_cls=PyPDFLoader)

    docs = [document async for document in loader.alazy_load()]

    logger.info("raw docs: %d", len(docs))
    
    if docs:
        logger.debug("first doc preview: %s", docs[0].page_content[:200])

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=config.chunk_size)
    
    documents = text_splitter.split_documents(docs)
    logger.info("split docs: %d", len(documents))

    vector = await USearch.afrom_documents(documents, embeddings)

    retriever = vector.as_retriever()

    retriever_tool = create_retriever_tool(
        retriever=retriever,
        name="text_file_ingest",
        description=config.description,
    )

    # Define the function that will be registered.
    async def _inner(query: str) -> str:
        """
        Takes a query and returns the result from the retriever.

        Args:
            query (str): The query to search for.
        Returns:
            str: The text with the prefix.
        """
        return await retriever_tool.arun(query)

    # The callable is wrapped in a FunctionInfo object.
    # The description parameter is used to describe the function.
    yield FunctionInfo.from_fn(_inner, description=config.description)
