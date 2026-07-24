# Proyecto: Agente de IA que responde consultas, relacionadas con un modelo de negocio e-commerce
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader
from transformers import AutoTokenizer
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

# Carga las variables del archivo .env
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")



# Inicializa el modelo Qwen 3.6 27B en Groq.
llm = ChatGroq(
    # Clave de acceso a la API de Groq.
    groq_api_key=GROQ_API_KEY,
    # Modelo a utilizar.
    model_name="llama-3.3-70b-versatile",
    # Define el nivel de aleatoriedad en las respuestas del modelo.
    # Un valor de 0 produce respuestas más deterministas y consistentes,
    # siendo adecuado para aplicaciones como asistentes, RAG o generación de código.
    temperature=0
)

# path = r"C:\Users\mili\PycharmProjects\Project_e_commerce\documents"
# pdfs = DirectoryLoader(path,glob='*.pdf').load()

PROMPT_TRIAJE = """
	Eres un especialista en triaje del Service Desk para políticas internas de un e-commerce.
	Dado el mensaje del usuario, devuelve SÓLO un JSON con:\n
	{\n
	 "decision": "AUTO_RESOLVER" | "PEDIR_INFO",\n
	 "campos_faltantes": ["..."]\n
	}\n
	Reglas:\n
	- **AUTO_RESOLVER**: Preguntas claras sobre las reglas o procedimientos descritos en las políticas (Ej.: "¿Puedo devolver un producto?", "¿Cúales son los métodos de pagos aceptados?").\n
	- **PEDIR_INFO**: Mensajes imprecisos o sin información para identificar el tema o el contexto (Ej.: "Necesito ayuda con una política", "Tengo una pregunta general").\n
	Analiza el mensaje y decide la acción más adecuada.
	Siempre respondes en castellano.
"""
# Importa tipos de datos para definir anotaciones y restringir valores permitidos en los modelos.
from typing import Literal, List, Dict
# Importa las clases base de Pydantic para crear modelos con validación de datos.
from pydantic import BaseModel, Field

# Define el modelo de salida utilizado para representar el resultado del proceso de triaje.
class TriajeOut(BaseModel):
    # Define la decisión tomada por el sistema: resolver automáticamente o solicitar más información.
    decision: Literal["AUTO_RESOLVER", "PEDIR_INFO"]
    # Define la lista de campos requeridos que faltan para poder procesar correctamente la solicitud.
    # Utiliza una lista vacía como valor inicial para cada instancia del modelo.
    campos_faltantes: List[str] = Field(default_factory=list)

# Importa las clases para construir mensajes con roles del sistema y usuario.
from langchain_core.messages import SystemMessage, HumanMessage

# Configura el modelo para devolver respuestas estructuradas según el esquema TriajeOut.
chain_de_triaje = llm.with_structured_output(TriajeOut)

# Define una función que ejecuta el proceso de triaje sobre un mensaje recibido.
def triaje(mensaje: str) -> Dict:
  # Ejecuta la cadena enviando el prompt del sistema y el mensaje del usuario.
  salida: TriajeOut = chain_de_triaje.invoke(
      # Define los mensajes de contexto para el modelo.
      [
          # Envía las instrucciones generales del proceso de triaje.
          SystemMessage(content=PROMPT_TRIAJE),
          # Envía el mensaje que será analizado por el modelo.
          HumanMessage(content=mensaje)
      ]
  )
  # Convierte la respuesta estructurada en un diccionario Python.
  return salida.model_dump()

#RAG
# Carga de Documentos

# Se almacena los documentos .pdf en la lista pdfs
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader

pdfs = []
cantidad_archivos = 0

for documento in Path("documents").glob("*.pdf"):
    try:
        loader = PyMuPDFLoader(str(documento))
        pdfs.extend(loader.load())
        cantidad_archivos += 1
        print(f"Archivo cargado: {documento.name}")
    except Exception as e:
        print(f"Error cargando archivo: {documento.name}: {e}")

print(f"Archivos PDF cargados: {cantidad_archivos}")
print(f"Páginas cargadas: {len(pdfs)}")

from langchain_text_splitters import CharacterTextSplitter
from transformers import AutoTokenizer, AutoModel
# Carga el tokenizador del modelo de embeddings Multilingual E5 Small.
emb_tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-small')
# Carga el modelo de embeddings Multilingual E5 Small.
# emb_model = AutoModel.from_pretrained('intfloat/multilingual-e5-small')
# Crea un divisor de texto basado en la tokenización del modelo.
hf_splitter = CharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer = emb_tokenizer, # Tokenizador utilizado para calcular el tamaño de los fragmentos.
    chunk_size = 512, # Máximo de 512 tokens por fragmento.
    chunk_overlap= 50 # Superposición de 50 tokens entre fragmentos consecutivos.
)
# Divide los documentos en fragmentos respetando el límite de tokens definido.
hf_fragmentos = hf_splitter.split_documents(pdfs)
# Obtiene la cantidad total de fragmentos generados.
print("Cantidad de fragmentos:", len(hf_fragmentos))
texto = hf_fragmentos[0].page_content
cantidad_tokens = len(emb_tokenizer.encode(texto))
print("Cantidad de tokens:", cantidad_tokens)

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

# Modelo de embeddings
modelo_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY
)

# Crear embeddings y almacenarlos en FAISS
# Crea el índice vectorial FAISS generando embeddings de los fragmentos. y configurando
# Algoritmo de similitud elegido: coseno
vectorstore = FAISS.from_documents(
    documents=hf_fragmentos,
    embedding=modelo_embeddings,
    distance_strategy=DistanceStrategy.COSINE
)

# Convierte el almacén vectorial en un retriever para realizar búsquedas semánticas sobre los documentos indexados.
retriever = vectorstore.as_retriever(
    # Define el método de búsqueda basado en similitud semántica, devolviendo únicamente documentos que superen un umbral de relevancia.
    search_type="similarity_score_threshold",
    # Configura los parámetros de búsqueda: establece el mínimo de similitud aceptado y limita la cantidad máxima de fragmentos recuperados.
    search_kwargs={"score_threshold": 0.3, "k": 5}
)

print("Cantidad de vectores:", vectorstore.index.ntotal)

# Importa la clase para construir prompts conversacionales
# utilizando mensajes con diferentes roles (system, human, etc.).
from langchain_core.prompts import ChatPromptTemplate

# Importa la cadena (chain) que concatena todos los documentos
# recuperados por el retriever y los envía al LLM como contexto.
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# ---------------------------------------------------------------------
# Definición del prompt que utilizará el modelo de lenguaje (LLM).
# El prompt contiene:
#   - Un mensaje de sistema con las instrucciones generales.
#   - Un mensaje del usuario que incorpora el contexto recuperado
#     y la pregunta realizada por el empleado.
# ---------------------------------------------------------------------
prompt_rag = ChatPromptTemplate(
    [
        (
            "system",
            """
            Eres un consultor de una empresa e-commerce, llamada BimBam Buy.
            Responde siempre utilizando los conocimientos del contexto que te fue pasado.
            Si no hay información sobre la pregunta en el contexto, responde sólo 'No lo sé'.
            """
        ),
        (
            "human",
            # {context}: documentos recuperados por el retriever.
            # {input}: consulta realizada por el usuario.
            "Contexto: {context}.\nPregunta del empleado: {input}"
        )
    ]
)


# ---------------------------------------------------------------------
# Crea una cadena de procesamiento de documentos (Stuff Documents Chain).
#
# Funcionamiento:
#   1. Recibe los documentos recuperados por el retriever.
#   2. Concatena ("stuff") todos los documentos en una única variable
#      denominada 'context'.
#   3. Inserta el contexto y la pregunta en el prompt.
#   4. Envía el prompt completo al modelo de lenguaje (LLM).
#   5. Devuelve la respuesta generada por el modelo.
# ---------------------------------------------------------------------
document_chain = create_stuff_documents_chain(
    llm,          # Modelo de lenguaje que generará la respuesta.
    prompt_rag    # Prompt utilizado para construir la consulta al modelo.
)

def busqueda_de_respuestas_RAG(pregunta) -> Dict:
    # Recupera los documentos más relevantes para la consulta.
    documentos_relacionados = retriever.invoke(pregunta)

    # Si no se recuperan documentos, devuelve una respuesta por defecto.
    if not documentos_relacionados:
        return {
            "respuesta": "No lo sé.",
            "citaciones": [],
            "documentos_encontrados": False
        }

    # Genera la respuesta utilizando la pregunta y el contexto recuperado.
    answer = document_chain.invoke({
        "input": pregunta,
        "context": documentos_relacionados
    })

    # Si el LLM indica que no conoce la respuesta, no devuelve citaciones.
    if answer.rstrip(".!?") == "No lo sé":
        return {
            "respuesta": "No lo sé.",
            "citaciones": [],
            "documentos_encontrados": False
        }

    # Devuelve la respuesta junto con los documentos utilizados como contexto.
    return {
        "respuesta": answer,
        "citaciones": documentos_relacionados,
        "documentos_encontrados": True
    }

# Agente con LangGraph
from typing import TypedDict, Optional

# Define el estado compartido que utilizan los nodos del agente.
class AgentState(TypedDict, total=False):
    # Pregunta original ingresada por el usuario.
    pregunta: str
    # Resultado del proceso de triaje o clasificación inicial.
    triaje: dict
    # Respuesta generada por el agente.
    respuesta: Optional[str]
    # Lista de fuentes o referencias utilizadas en la respuesta.
    citaciones: Optional[list]
    # Indica si la consulta fue resuelta mediante RAG.
    rag_exito: bool
    # Acción final determinada por el flujo del agente.
    accion_final: str

def nodo_triaje(state: AgentState) -> AgentState:
  print("Ejecutando nodo 'triaje'...")
  return {"triaje": triaje(state["pregunta"])}

def nodo_auto_resolver(state: AgentState) -> AgentState:
  print("Ejecutando nodo 'auto_resolver'...")
  respuesta_RAG = busqueda_de_respuestas_RAG(state["pregunta"])

  update: AgentState = {
      "respuesta": respuesta_RAG["respuesta"],
      "citaciones": respuesta_RAG["citaciones"],
      "rag_exito": respuesta_RAG["documentos_encontrados"]
  }

  if respuesta_RAG["documentos_encontrados"]:
    update["accion_final"] = "AUTO_RESOLVER"

  return update

def nodo_pedir_info(state: AgentState) -> AgentState:
  print("Ejecutando nodo 'pedir_info'...")
  return {
      "respuesta": "Necesito más información sobre tu pedido.",
      "citaciones": [],
      "accion_final": "PEDIR_INFO"
  }

def arista_decision_triaje(state: AgentState) -> str:
  print("Decidiendo el flujo después del nodo 'triaje'...")
  tri = state["triaje"]

  if tri["decision"] == "AUTO_RESOLVER":
    return "rag"
  elif tri["decision"] == "PEDIR_INFO":
    return "info"

from langgraph.graph import START, END, StateGraph

workflow = StateGraph(AgentState)

workflow.add_node("triaje", nodo_triaje)
workflow.add_node("auto_resolver", nodo_auto_resolver)
workflow.add_node("pedir_info", nodo_pedir_info)

workflow.add_edge(START, "triaje")
workflow.add_conditional_edges("triaje", arista_decision_triaje, {
    "rag": "auto_resolver",
    "info": "pedir_info"
})


workflow.add_edge("auto_resolver", END)
workflow.add_edge("pedir_info", END)

grafo = workflow.compile()

from IPython.display import display, Image

graph_bytes = grafo.get_graph().draw_mermaid_png()
display(Image(graph_bytes))

PREGUNTA = "Puedo devolver un producto?"

respuesta = grafo.invoke({"pregunta": PREGUNTA})
print("")
print(f"PREGUNTA: {PREGUNTA}")
print(f"DECISIÓN DE TRIAJE: {respuesta['triaje']['decision']} | ACCIÓN FINAL: {respuesta['accion_final']}")
print(f"RESPUESTA: {respuesta['respuesta']}")
if respuesta['citaciones']:
  for i, citacion in enumerate(respuesta['citaciones']):
    print(f"    - CITACIÓN {i + 1}:")
    print(f"      Camino del documento: {citacion.metadata['file_path']}")
    print(f"      Contenido: {citacion.page_content.replace('\n', '')}")