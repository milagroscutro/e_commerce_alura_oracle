# Descripción general del proyecto
BimBam Buy E-commerce multiplataforma enfocado en la experiencia de compra digital ágil y segura. Se destaca por un modelo de negocio orientado al cliente, con políticas robustas de reembolso, un programa de afiliados dinámico y una infraestructura logística optimizada para garantizar entregas rápidas y soporte constante al usuario final.

### Objetivo: Crear un agente de inteligencia artificial, que cualquier persona colaboradora pueda usar, para hacer preguntas y recibir respuestas directas en lenguaje natural, sin necesidad de abrir ningún documento.  

# Librerias usadas en el proyecto
# =====================================================
## Frameworks para aplicaciones con LLM
# =====================================================
### langchain: Framework principal para desarrollar aplicaciones con LLM.
### langchain-core: Componentes fundamentales (prompts, documentos, mensajes y runnables).
### langchain_community: Proporciona document loaders, vector stores, embeddings y otras integraciones.
### langgraph: Framework para construir agentes de IA y flujos de trabajo basados en grafos de estados.
!pip install -qU langchain langchain-core langchain-community langchain_community langgraph

# =====================================================
## Integración con modelos de lenguaje (LLMs)
# =====================================================
### google-genai: SDK oficial de Google para acceder a los modelos Gemini.
### langchain-google-genai: Integración de los modelos Gemini con LangChain.
### langchain-openai: Integración de modelos compatibles con la API de OpenAI.
### langchain_groq: Integración de modelos Groq con LangChain.
!pip install -qU google-genai langchain-google-genai langchain-openai langchain_groq

# =====================================================
## Carga y procesamiento de documentos
# =====================================================
###  pypdf: Lectura y extracción de texto de archivos PDF.
### pymupdf: Biblioteca basada en MuPDF para leer, analizar y extraer contenido de archivos PDF.
### unstructured: Extracción de texto desde múltiples formatos de documentos.
###  bs4 (BeautifulSoup): Análisis y procesamiento de documentos HTML y XML.
###  lxml: Parser de alto rendimiento para HTML y XML.
!pip install -qU pypdf pymupdf unstructured bs4 lxml

# =====================================================
## Fragmentación de documentos (Chunking)
# =====================================================
### langchain-text-splitters: Implementa distintos algoritmos de fragmentación (CharacterTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter, MarkdownHeaderTextSplitter, etc.).
### langchain-experimental: Componentes experimentales de LangChain, como SemanticChunker para realizar fragmentación semántica basada en embeddings.
!pip install -qU langchain-text-splitters langchain-experimental

# =====================================================
## Embeddings y modelos de Hugging Face
# =====================================================
### transformers: Biblioteca de modelos preentrenados de Hugging Face.
### langchain-huggingface: Integración de modelos y embeddings de Hugging Face con LangChain.
### sentence-transformers: Modelos optimizados para generar embeddings semánticos.
!pip install -qU transformers langchain-huggingface sentence-transformers

# =====================================================
## Bases de datos vectoriales
# =====================================================
### faiss-cpu: Biblioteca de Facebook AI para indexar y realizar búsquedas de similitud sobre embeddings utilizando CPU.
### langchain-pinecone: Integración de LangChain con Pinecone como base de datos vectorial.
!pip install -qU faiss-cpu 

# =====================================================
## Comunicación con APIs y servicios web
# =====================================================
### requests: Biblioteca para realizar solicitudes HTTP a APIs y servicios web.
!pip install requests==2.32.4


## Resumen de la función de cada grupo

| Grupo | Función |
|--------|----------|
| **Frameworks para LLM** | Proporcionan la infraestructura para desarrollar aplicaciones basadas en modelos de lenguaje. **LangChain** permite construir cadenas, herramientas y aplicaciones RAG, mientras que **LangGraph** facilita la creación de agentes inteligentes y flujos de trabajo mediante grafos de estados. |
| **Integración con LLMs** | Permite conectar la aplicación con modelos de lenguaje de distintos proveedores, como **Google Gemini** y **OpenAI**, utilizando las integraciones oficiales de LangChain. |
| **Carga y procesamiento de documentos** | Proporciona herramientas para leer, analizar y extraer texto de documentos en diversos formatos (PDF, HTML, XML, etc.), preparando la información para su posterior procesamiento. |
| **Fragmentación de documentos (Chunking)** | Divide los documentos en fragmentos o *chunks* para facilitar su indexación y recuperación. Incluye estrategias de fragmentación por caracteres, tokens y semántica mediante embeddings. |
| **Embeddings y modelos de Hugging Face** | Convierte el texto en representaciones vectoriales (*embeddings*) utilizando modelos preentrenados de Hugging Face, indispensables para la búsqueda por similitud semántica en sistemas RAG. |
| **Bases de datos vectoriales** | Almacena e indexa los embeddings generados para realizar búsquedas eficientes por similitud. Incluye **FAISS** para almacenamiento local y **Pinecone** como servicio de base de datos vectorial en la nube. |
| **Comunicación con APIs y servicios web** | Permite realizar solicitudes HTTP para consumir APIs externas, descargar información o integrarse con servicios web mediante la biblioteca `requests`. |

## Relación con un sistema RAG

Las bibliotecas instaladas cubren las principales etapas de un sistema **RAG (Retrieval-Augmented Generation)**:

1. **Carga de documentos** → Lectura de archivos PDF, HTML u otros formatos.
2. **Fragmentación** → División de los documentos en *chunks*.
3. **Generación de embeddings** → Conversión de cada fragmento en un vector semántico.
4. **Almacenamiento vectorial** → Indexación de los embeddings en FAISS o Pinecone.
5. **Recuperación de información (Retrieval)** → Búsqueda de los fragmentos más relevantes para una consulta.
6. **Generación de respuestas (Generation)** → Uso de un LLM (Gemini u OpenAI) para responder utilizando el contexto recuperado.
7. **Orquestación** → Coordinación de agentes, herramientas y flujos de trabajo mediante LangGraph cuando la aplicación requiere procesos complejos o multiagente.

# Tecnologías y herramientas utilizadas
- Lenguaje de programación: Python.
- Framework: LangChain.
- Para la orquestación de agentes y flujos de trabajo: LangGraph.
- Modelos de LLM: llama-3.3-70b-versatile.
- Modelos de embeddings: gemini-embedding-001.
- Bases de datos vectoriales: FAISS.
- Tecnologia para la fragmentación de documentos: LangChain Text Splitters.
- Estrategia de fragmentación elegida: fragmentación basada en tokens (token-based chunking) utilizando el tokenizador del modelo de embeddings intfloat/multilingual-e5-small
- Manipulacion de tipos de datos: typing, pydantic.
- Para la manipulación de documentos: PyMuPDF.
- Para la extracción de texto de documentos: unstructured.
- Para la comunicación con APIs y servicios web: requests.
- Para la gestión de dependencias y entornos virtuales: pip, virtualenv.

# Arquitectura de la solución implementada
La solución implementada sigue una arquitectura modular basada en un sistema Retrieval-Augmented Generation (RAG) orquestado mediante LangGraph. El objetivo es responder consultas utilizando información proveniente de una base documental, reduciendo las alucinaciones del modelo de lenguaje y proporcionando respuestas fundamentadas.

La arquitectura está compuesta por las siguientes capas:

**1. Capa de ingesta de documentos:**
    Esta capa se encarga de incorporar la documentación que posteriormente será consultada por el sistema.

    Funciones principales:
        - Carga de documentos PDF.
        - Extracción del contenido textual.
        - Preparación de los documentos para su fragmentación.

Herramientas utilizadas:
- PyMuPDFLoader (LangChain)

**2. Capa de fragmentación (Chunking):**
    Una vez cargados los documentos, estos se dividen en fragmentos de tamaño adecuado para facilitar su recuperación.

    Funciones principales:
    - División del texto en chunks.
    - Conservación del contexto entre fragmentos mediante superposición (overlap).

Herramientas utilizadas:
- CharacterTextSplitter

Modelo utilizado:
- intfloat/multilingual-e5-small

**3. Capa de generación de embeddings:**
    Cada fragmento de texto se transforma en un vector numérico que representa su significado semántico.

    Funciones principales:
    - Conversión de texto a vectores.
    - Representación semántica de cada fragmento.

Modelo utilizado:
- gemini-embedding-001.

**4. Capa de almacenamiento vectorial:**
Los embeddings generados se almacenan en una base de datos vectorial para permitir búsquedas por similitud.

    Funciones principales:
    - Indexación de embeddings.
    - Recuperación eficiente mediante búsqueda vectorial.

Tecnología utilizada:
- FAISS

**5. Capa de recuperación de información (Retriever)**

    Cuando el usuario realiza una consulta:
    La pregunta se convierte en embedding.
    Se calcula la similitud con todos los fragmentos almacenados.
    Se recuperan los fragmentos más relevantes.

Algoritmo utilizado:

- Similitud del coseno.

**6. Capa RAG:**
Los fragmentos recuperados se incorporan al contexto del modelo de lenguaje.

    Proceso:
        Consulta del usuario.
        Recuperación de documentos.
        Construcción del prompt.
        Generación de la respuesta utilizando únicamente la información recuperada.

**7. Capa de orquestación mediante LangGraph:**
LangGraph coordina el flujo completo de ejecución mediante un grafo de estados.

- Cada nodo: representa una tarea específica dentro del proceso. 
- Cada arista: representa la transición entre tareas, permitiendo un flujo de ejecución controlado y eficiente. Una arista conecta dos nodos.
- Estado (State): Durante la ejecución se mantiene un estado compartido que almacena la información generada por cada nodo.

                Estado
                  │
                  ▼
               START
                  │
                  ▼
          Nodo 1 (LLM)
                  │
                  ▼
             Router
          ┌──────┴──────┐
          ▼             ▼
      Tool A        Tool B
          │             │
          └──────┬──────┘
                 ▼
           Nodo Final
                 │
                 ▼
                END

**9. Modelo de lenguaje (LLM)**

    El modelo de lenguaje recibe:
        la consulta del usuario,
        los documentos recuperados por el RAG,
        el prompt construido.
        Con esta información genera la respuesta final.


![img_6.png](img_6.png)
![img_7.png](img_7.png)

# Ejemplos de preguntas que el agente puede responder.
mensajes_de_prueba = [
	"¿Cuántas formas de pago se pueden usar en una compra?",
	"¿Puedo devolver un producto que compre hace 30 días?",
	"Si retiro el producto en el local de venta, ¿tengo costo de envío?",
	"¿Cúal es el propósito de un programa de afiliados?",
	"¿Qué es una politica?",
	"¿Quién fue Napoleón Bonaparte?"
]

El agente de inteligencia artificial puede responder preguntas relacionadas con la plataforma de e-commerce, políticas de reembolso, programas de afiliados, métodos de pago y otros temas relevantes. 
# Ejemplos de respuestas generadas por el agente.

![img_3.png](img_3.png)

![img_1.png](img_1.png)

![img_2.png](img_2.png)

# Instrucciones para ejecutar el proyecto.
- Opción 1: Ejecutar el archivo `main.py` en un entorno de Python 3.9 o superior, asegurándose de tener instaladas todas las dependencias listadas en la sección de librerías. Configurar las credenciales necesarias para acceder a los modelos de lenguaje y a la base de datos vectorial antes de iniciar la ejecución.
- Opción 2: Utilizar un entorno virtual (virtualenv) para aislar las dependencias del proyecto. Crear el entorno, activar el mismo, instalar las librerías necesarias y luego ejecutar `main.py`. Asegurarse de que las variables de entorno para las credenciales estén correctamente configuradas.
- Opción 3: Ejecutar el proyecto en un contenedor Docker. Construir la imagen del proyecto utilizando el `Dockerfile` proporcionado, luego ejecutar un contenedor basado en esa imagen. Configurar las credenciales y variables de entorno dentro del contenedor antes de iniciar la ejecución.
- Opción 4: Desplegar el proyecto en un servicio de nube compatible con Python, como AWS Lambda, Google Cloud Functions o Azure Functions. Configurar las credenciales y variables de entorno necesarias para acceder a los modelos de lenguaje y la base de datos vectorial antes de iniciar la ejecución.
- Opción 5: Utilizar un entorno de desarrollo integrado (IDE) como PyCharm o Visual Studio Code. Abrir el proyecto en el IDE, asegurarse de que las dependencias estén instaladas y configuradas correctamente, y ejecutar `main.py` desde el entorno del IDE. Configurar las credenciales necesarias para acceder a los modelos de lenguaje y a la base de datos vectorial antes de iniciar la ejecución.
- Opción 6: Ejecutar el proyecto en un entorno de notebooks, como Jupyter Notebook o Google Colab. Abrir el notebook correspondiente, asegurarse de que las dependencias estén instaladas y configuradas correctamente, y ejecutar las celdas del notebook en orden. Configurar las credenciales necesarias para acceder a los modelos de lenguaje y a la base de datos vectorial antes de iniciar la ejecución.