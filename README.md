# Busca Semântica com LangChain e PostgreSQL + pgVector

Sistema de ingestão de PDF e busca semântica via CLI usando LangChain, Ollama local e PostgreSQL com extensão pgVector.

## Estrutura do Projeto

```
├── docker-compose.yml      # PostgreSQL + pgVector
├── requirements.txt        # Dependências Python
├── .env.example           # Template de variáveis de ambiente
├── .gitignore             # Ignora segredos e arquivos locais
├── document.pdf           # Tabela de empresas, faturamento e ano de fundação
└── src/
    ├── ingest.py          # Script de ingestão do PDF
    ├── search.py          # Script de busca única
    └── chat.py            # CLI interativo
```

## Pré-requisitos

- Docker e Docker Compose
- Python 3.10+
- Ollama instalado e em execução

## Configuração

### 1. Instalar e iniciar o Ollama

Instale o Ollama para Windows e mantenha o aplicativo em execução. No PowerShell, confirme que o serviço responde e baixe os dois modelos usados pelo projeto:

```powershell
ollama list
ollama pull llama3.2
ollama pull nomic-embed-text-v2-moe
```

`llama3.2` responde às perguntas e `nomic-embed-text-v2-moe` gera embeddings multilíngues. Se escolher outros modelos, ajuste `OLLAMA_LLM_MODEL` e `OLLAMA_EMBEDDING_MODEL` no `.env`.

### 2. Subir o banco de dados

```bash
docker compose up -d
```

Aguarde o healthcheck passar (postgres + extensão vector).

### 3. Criar e ativar ambiente virtual

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 4. Instalar dependências

```bash
pip install -r requirements.txt
```

### 5. Configurar variáveis de ambiente

```bash
# Crie somente se ainda não existir, preservando a configuração atual
[ -f .env ] || cp .env.example .env
```

Configure os modelos locais e os dados de conexão com o PostgreSQL no `.env`:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=llama3.2
OLLAMA_EMBEDDING_MODEL=nomic-embed-text-v2-moe
PGVECTOR_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag
PGVECTOR_COLLECTION=rag_collection_empresas
```

> Os scripts Python rodam no Windows host, então usam `localhost` para acessar a porta 5432 publicada pelo Docker. `host.docker.internal` é necessário apenas quando o próprio cliente roda dentro de outro container.
>
> O Ollama precisa estar aberto e rodando enquanto você usa os scripts.

## Execução

### 1. Ingestão do PDF

```bash
python src/ingest.py
```

Saída esperada:
```
Carregando PDF: .../document.pdf
Páginas carregadas: 34
Páginas com texto incluídas: 34/34
Total de chunks gerados: ...
Processados 20/XXX chunks
...
Documentos carregados: N
Chunks armazenados: XXX
Embeddings salvos no PostgreSQL com sucesso!
```

### 2. Busca única (linha de comando)

```bash
python src/search.py "Qual o faturamento da Empresa SuperTechIABrazil?"
```

### 3. Chat interativo (CLI)

```bash
python src/chat.py
```

Exemplo de uso:
```
============================================================
  Busca Semântica com LangChain + PostgreSQL + pgVector
============================================================

Digite sua pergunta (ou 'sair' para encerrar):

PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: R$ 10.000.000,00.

PERGUNTA: Qual é a população de Marte em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.

PERGUNTA: sair

Encerrando...
```

O PDF contém uma tabela de empresas com as colunas **Nome da empresa**, **Faturamento** e **Ano de fundação**. O arquivo não tem um título editorial; os metadados do PDF identificam a planilha como “Planilha sem título”. Por exemplo, a tabela informa faturamento de R$ 10.000.000,00 para a SuperTechIABrazil e ano de fundação 2025.

Para inspecionar os trechos recuperados antes da resposta do modelo, ative o diagnóstico no Bash:

```bash
DEBUG_RETRIEVAL=1 \
python src/search.py "Qual é o faturamento da SuperTechIABrazil?"
```

O terminal mostra até 1.000 caracteres de cada um dos 10 trechos recuperados, sua página e a distância retornada pela busca. Distâncias menores indicam resultados mais próximos. O arquivo inteiro é ingerido; cada pergunta recebe somente os 10 trechos mais próximos encontrados pelo pgVector.

## Como funciona

1. **Ingestão** (`ingest.py`):
   - Carrega o PDF com `PyPDFLoader`
   - Divide em chunks de 1000 caracteres com overlap de 150 (`RecursiveCharacterTextSplitter`)
   - Gera embeddings localmente com `nomic-embed-text-v2-moe`, usando o prefixo `search_document:`
   - Armazena no PostgreSQL via `PGVector` (pgVector)

2. **Busca** (`search.py` / `chat.py`):
   - Vetoriza a pergunta do usuário com o prefixo `search_query:`
   - Busca os 10 trechos mais relevantes (`similarity_search_with_score`, k=10)
   - Concatena os trechos como contexto
   - Chama o LLM local (`ChatOllama`, modelo `llama3.2`) com prompt restritivo
   - Retorna apenas respostas baseadas no contexto

## Reingestão e modelo de embeddings

Cada execução de `ingest.py` substitui os vetores da collection `rag_collection_empresas` pelos chunks atuais do PDF. A ingestão reutiliza sempre essa collection e não cria collections versionadas. Como a estratégia de embedding foi corrigida para incluir os prefixos exigidos pelo Nomic, rode a ingestão novamente antes de buscar; ela refaz os vetores nessa mesma collection.

Mantenha o mesmo modelo de embeddings entre ingestão e busca. Modelos diferentes podem produzir vetores de dimensões incompatíveis; trocar de modelo exige migrar/recriar o armazenamento vetorial antes de ingerir novamente.

## Licença

Projeto educacional - MBA IA.
