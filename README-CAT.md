# AI Stack

Una plataforma local d'IA, completament autohostada i basada en contenidors, que combina **LibreChat** amb la inferència de **llama.cpp**, la detecció automàtica de les capacitats del sistema amfitrió i una base de coneixement **RAG** (generació augmentada amb recuperació) opcional, amb base de dades vectorial i incrustacions locals.

---

## Índex

- [Visió general](#visió-general)
- [Funcionalitats principals](#funcionalitats-principals)
- [Arquitectura del sistema](#arquitectura-del-sistema)
- [Requisits previs](#requisits-previs)
- [Estructura del projecte](#estructura-del-projecte)
- [Inici ràpid](#inici-ràpid)
- [Punts d'accés dels serveis](#punts-daccés-dels-serveis)
- [Preparació del model](#preparació-del-model)
- [RAG i base de coneixement](#rag-i-base-de-coneixement)
- [Scripts de gestió](#scripts-de-gestió)
- [Configuració](#configuració)
- [Registre i resolució de problemes](#registre-i-resolució-de-problemes)

---

## Visió general

**AI Stack** automatitza el desplegament d'una plataforma local d'IA conversacional basada en LibreChat, `llama.cpp` i Docker. Registra informació sobre la CPU, la memòria, l'emmagatzematge i les GPU de l'amfitrió, i després inicia un servidor local de models GGUF i la interfície de LibreChat. Es recopila informació de diverses marques de GPU, però actualment el servidor del model utilitza NVIDIA CUDA si detecta una GPU NVIDIA; en cas contrari, utilitza la CPU.

---

## Funcionalitats principals

- **Detecció automàtica de les capacitats del sistema**: detecta l'arquitectura de la CPU, el nombre de nuclis, la RAM, l'emmagatzematge i la informació disponible sobre les GPU, i desa una instantània a `config/server-config.yaml`.
- **Paràmetres d'inferència**: selecciona el nombre de fils de la CPU a partir dels nuclis detectats. La configuració actual del servidor fixa el context en 256.000 tokens i la mida del lot en 2.048; aquests valors poden requerir molta memòria i pot ser necessari ajustar-los en equips amb menys recursos.
- **Interfície web de LibreChat**: interfície de xat multimodel amb historial, preconfiguracions, artefactes i agents, i compatibilitat amb models multimodals i locals.
- **RAG local opcional**: pot configurar la interfície Agents de LibreChat, un servidor d'incrustacions, `pgvector` i una API RAG. La compatibilitat real amb els formats de documents depèn de la imatge de l'API RAG.
- **Configuració de proveïdors**: la configuració de LibreChat que es genera inclou un punt final local de `llama.cpp`. Els altres proveïdors s'han de configurar a LibreChat; aquest instal·lador no els configura automàticament.
- **Gestió del cicle de vida**: inclou scripts per instal·lar, iniciar, aturar i eliminar els recursos de la plataforma. L'script de neteja elimina volums de Docker i les dades que contenen; revisa'n el funcionament abans d'utilitzar-lo.

---

## Arquitectura del sistema

```
                                  +-----------------------+
                                  |      Navegador web    |
                                  | (http://localhost:3080)|
                                  +-----------+-----------+
                                              |
                                              v
+-----------------------------------------------------------------------------------+
| Xarxa de Docker / amfitrió                                                        |
|                                                                                   |
|  +--------------------+        +--------------------+        +-----------------+  |
|  |     LibreChat      |------->|     MongoDB        |        |  APIs externes |  |
|  |    (Port 3080)     |        |   (Port 27017)     |        | (OpenAI, Claude,|  |
|  +----+----------+----+        +--------------------+        |  DeepSeek, etc.)|  |
|       |          |                                           +--------+--------+  |
|       |          |                                                    ^           |
|       |          +----------------------------------------------------+           |
|       v                                                                           |
|  +--------------------+         +--------------------+                            |
|  |    llama-server    |         |      rag_api       |                            |
|  |    (Port 8080)     |         |    (Port 8000)     |                            |
|  |   [Model GGUF local]|         +----+----------+----+                            |
|  +--------------------+              |          |                                 |
|                                      v          v                                 |
|                        +------------------+  +------------------+                 |
|                        | llama-embedding  |  |     vectordb     |                 |
|                        |   (Port 8081)    |  | (pgvector:5433)  |                 |
|                        +------------------+  +------------------+                 |
+-----------------------------------------------------------------------------------+
```

---

## Requisits previs

Assegura't que tens instal·lades aquestes eines a l'equip amfitrió:

- **Linux** (x86_64 o aarch64 / ARM64)
- **Docker Engine**, amb la CLI `docker` disponible per al teu usuari i el dimoni en execució. Aquests scripts no utilitzen Docker Compose.
- **Python 3.9 o posterior**, amb `python3-venv`
- **Git**
- **Connexió a Internet** per baixar dependències, imatges base i models d'incrustació.

Per accelerar el càlcul amb NVIDIA, instal·la controladors NVIDIA compatibles i el NVIDIA Container Toolkit perquè Docker pugui executar contenidors amb `--gpus all`. Les altres GPU detectades actualment utilitzen la imatge de `llama.cpp` per a CPU.

---

## Estructura del projecte

```
ai-stack/
├── config/
│   ├── dependencies.yaml     # Obligatori: repositoris Git, referències opcionals i rutes de destinació
│   ├── librechat.yaml        # Configuració generada dels punts finals i dels fitxers de LibreChat
│   ├── librechat_env.txt     # Variables d'entorn i secrets generats per a LibreChat
│   └── server-config.yaml    # Instantània generada de les capacitats del sistema
├── dependencies/             # Repositoris clonats (LibreChat, llama.cpp)
├── logs/
│   └── install.log           # Registre d'execució amb marques de temps
├── models/
│   ├── *.gguf                # Models GGUF LLM proporcionats per l'usuari
│   └── embeddings/           # Models d'incrustació baixats (p. ex., bge-small)
├── clone_deps.py             # Clona les dependències definides al YAML
├── delete.py                 # Elimina recursos de la plataforma i fitxers locals generats
├── install.py                # Script principal d'instal·lació completa
├── logger.py                 # Configuració estandarditzada del registre
├── recognize_host.py         # Detecció del maquinari i del sistema operatiu
├── requirements.txt          # Dependències de Python (pyyaml, psutil)
├── run_librechat.py          # Compila i inicia LibreChat i MongoDB
├── run_llama.py              # Compila i inicia llama-server
├── setup_rag.py              # Desplega les incrustacions, pgvector i RAG de LibreChat
├── start.py                  # Inicia els contenidors aturats en l'ordre necessari
└── stop.py                   # Atura tots els contenidors de la plataforma
```

---

## Inici ràpid

### 1. Afegeix un model GGUF

Baixa [LFM2.5-350M-Q4_K_M.gguf](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/main/LFM2.5-350M-Q4_K_M.gguf?download=true) (uns 229 MB) al directori `models/`:

```bash
mkdir -p models
curl -L 'https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/main/LFM2.5-350M-Q4_K_M.gguf?download=true' \
  -o models/LFM2.5-350M-Q4_K_M.gguf
```

Abans d'utilitzar-lo, consulta la llicència del repositori del model; els pesos poden tenir unes condicions diferents de les d'aquest projecte.

### 2. Configura les dependències

L'instal·lador necessita `config/dependencies.yaml`, però aquest fitxer no forma part d'aquest checkout. Crea'l abans d'instal·lar:

```yaml
dependencies:
  llama.cpp:
    repo: https://github.com/ggml-org/llama.cpp.git
    path: dependencies/llama.cpp
  LibreChat:
    repo: https://github.com/danny-avila/LibreChat.git
    path: dependencies/LibreChat
```

El camp `version` és opcional. Si l'ometes, Git clona la branca predeterminada de cada repositori; per obtenir compilacions reproduïbles, defineix `version` amb una etiqueta o una branca compatible per a cada dependència.

### 3. Executa l'instal·lador

Executa l'instal·lador automatitzat des del directori arrel del repositori:

```bash
python3 install.py
```

Utilitza `python3 install.py`, no pas `./install`: aquest repositori conté `install.py`, però no inclou cap executable `install`.

L'script farà automàticament el següent:
1. Crearà un entorn virtual de Python (`venv/`) i hi instal·larà els paquets necessaris.
2. Detectarà el maquinari del sistema (CPU, RAM i GPU) i generarà `config/server-config.yaml`.
3. Clonarà els repositoris i les referències especificats a `config/dependencies.yaml`.
4. Compilarà el contenidor `llama-server` i l'iniciarà amb paràmetres ajustats.
5. Compilarà el contenidor `librechat` i iniciarà MongoDB.
6. Et preguntarà si vols activar els serveis RAG locals opcionals. Aquesta opció baixa un model d'incrustació i inicia contenidors Docker addicionals.

La configuració generada de LibreChat utilitza per defecte l'àlies de model `LFM2-350M-Q4_K_M`, mentre que l'àlies del servidor correspon al nom del fitxer GGUF seleccionat, sense l'extensió. Per exemple, `LFM2.5-350M-Q4_K_M.gguf` fa servir l'àlies `LFM2.5-350M-Q4_K_M`. Assegura't que `models.default` i `titleModel` de `config/librechat.yaml` coincideixin exactament amb el nom base del model seleccionat i, després, reinicia LibreChat.

### 4. Obre LibreChat

Un cop s'hagi inicialitzat, ves a:

```
http://localhost:3080
```

En el primer inici de sessió, registra un compte d'administrador per començar a xatejar.

---

## Punts d'accés dels serveis

| Servei | Port | Descripció |
|---|---|---|
| **Interfície web de LibreChat** | `3080` | Interfície principal i API de l'aplicació de xat |
| **llama-server** | `8080` | Servidor local d'inferència LLM compatible amb OpenAI |
| **llama-embedding** | `8081` | Servidor local d'incrustacions de text compatible amb OpenAI |
| **API RAG** | `8000` | Servei opcional de processament i recuperació de documents |
| **MongoDB** | `27017` | Emmagatzematge de converses i metadades d'usuaris de LibreChat |
| **pgvector (PostgreSQL)** | `5433` (internament, 5432) | Base de dades vectorial per a les incrustacions dels documents |

---

## Preparació del model

- Es pot utilitzar qualsevol format de model **GGUF** compatible amb `llama.cpp`, sempre que el model sigui compatible i hi hagi prou memòria al sistema.
- Col·loca els fitxers `.gguf` directament a `models/` o en un subdirectori.
- `run_llama.py` selecciona un fitxer `.gguf` i n'utilitza el nom base com a àlies del servidor. Si hi ha diversos models, l'ordre de selecció no està configurat explícitament; consulta `logs/install.log` per saber quin model s'ha seleccionat.
- La configuració generada de LibreChat utilitza per defecte l'àlies `LFM2-350M-Q4_K_M`. Actualitza `models.default` i `titleModel` a `config/librechat.yaml` perquè coincideixin exactament amb el nom base del fitxer del model seleccionat.
- Per canviar de model, deixa el fitxer GGUF desitjat a `models/` i torna a executar:
  ```bash
  python3 run_llama.py
  ```

---

## RAG i base de coneixement

Quan s'activa el RAG (mitjançant `install.py` o `python3 setup_rag.py`):

1. **Model d'incrustació**: baixa `bge-small-en-v1.5-q8_0.gguf` a `models/embeddings/`.
2. **Servidor d'incrustacions**: inicia un contenidor `llama-embedding` dedicat al port `8081`.
3. **Base de dades vectorial**: inicia `pgvector` al port `5433`, amb el volum persistent `pgdata_rag`.
4. **Servei RAG**: inicia la imatge `librechat-rag-api:latest` al port `8000`. Si existeix `dependencies/rag-api/Dockerfile`, l'instal·lador compila aquesta imatge; en cas contrari, la imatge ja ha d'existir localment amb aquest nom. L'script no configura cap registre remot per a la imatge.
5. **Integració amb LibreChat**: activa la interfície **Agents** i configura llistes de tipus MIME per a formats habituals de documents i imatges. La compatibilitat real amb els formats depèn de la imatge de l'API RAG.

---

## Scripts de gestió

Totes les tasques de gestió s'automatitzen amb scripts de Python independents:

### Inicia tots els serveis
Inicia tots els contenidors de la plataforma en l'ordre necessari:
```bash
python3 start.py
```

### Atura tots els serveis
Atura tots els contenidors en execució sense eliminar-ne les dades:
```bash
python3 stop.py
```

### Neteja completa
Atura i elimina els contenidors amb nom de la plataforma, les imatges del projecte i el volum `pgdata_rag`. També elimina les dependències clonades, els registres, els entorns virtuals i la configuració generada de l'amfitrió. Els fitxers de configuració de LibreChat seguits per Git es restauren des de Git; els fitxers de configuració no seguits per Git poden quedar-se:

**Acció destructiva:** elimina els fitxers de models locals de `models/` (inclosos els fitxers GGUF proporcionats per l'usuari) i esborra permanentment les dades RAG del volum Docker `pgdata_rag`. També descarta els canvis als fitxers de configuració de LibreChat seguits per Git en restaurar-los des de `HEAD`. Fes una còpia de seguretat de tot allò que vulguis conservar abans d'executar-ho.

```bash
python3 delete.py
```

### Scripts per a components
- **Inspecciona el maquinari**:
  ```bash
  python3 recognize_host.py
  ```
- **Sincronitza les dependències**:
  ```bash
  python3 clone_deps.py
  ```
- **Reinicia llama-server**:
  ```bash
  python3 run_llama.py
  ```
- **Reinicia LibreChat i MongoDB**:
  ```bash
  python3 run_librechat.py
  ```
- **Configura o torna a configurar RAG**:
  ```bash
  python3 setup_rag.py
  ```

---

## Configuració

- **`config/dependencies.yaml`**: configura els repositoris remots, les versions o etiquetes i els directoris de destinació de les dependències.
- **`config/librechat.yaml`**: es genera amb el punt final de xat local, la configuració del model i les especificacions dels fitxers adjunts. Configura els altres proveïdors i les seves credencials a LibreChat o mitjançant les variables d'entorn compatibles; no es configuren per defecte.
- **`config/librechat_env.txt`**: conté secrets d'autenticació (`JWT_SECRET`, `CREDS_KEY`), cadenes de connexió a la base de dades i URL del servei RAG.
- **`config/server-config.yaml`**: informe generat amb les dades del maquinari detectat (models de CPU, memòria, unitats i especificacions de GPU), utilitzat per calcular els paràmetres.

---

## Registre i resolució de problemes

Els scripts que inicialitzen el sistema de registre escriuen a la sortida estàndard i afegeixen informació a:

```
logs/install.log
```

La creació de l'entorn virtual i la instal·lació de dependències es fan abans d'inicialitzar el sistema de registre; per tant, els errors d'aquests passos poden aparèixer només al terminal.

### Errors d'instal·lació

- Executa `python3 install.py` des del directori arrel del repositori; aquest checkout no inclou `./install`.
- Comprova que existeixi `config/dependencies.yaml` i que contingui URL dels repositoris i rutes de destinació, tal com es mostra a [Inici ràpid](#inici-ràpid).
- Revisa les últimes línies del registre amb `tail -n 80 logs/install.log`. Si el registre acaba a **Pas 2: Clonació de dependències**, comprova la connexió de Git i el manifest de dependències. Els errors posteriors de compilació solen aparèixer al terminal i a la sortida de compilació de Docker.
- Comprova l'accés a Docker amb `docker info`. Si mostra un error de permisos o del dimoni, inicia Docker i assegura't que el teu usuari pugui accedir al seu sòcol.
- Si falla l'inici del model, confirma que hi hagi almenys un fitxer `.gguf` a `models/` i que l'equip tingui prou memòria per al model i la mida de context configurada.

### Estat i registres dels contenidors
```bash
# Mostra els contenidors en execució
docker ps

# Consulta els registres dels serveis
docker logs -f LibreChat
docker logs -f llama-server
docker logs -f rag_api
docker logs -f llama-embedding
```

### Conflictes de ports
Si un port (per exemple, 3080 o 8080) ja està en ús, canvia la constant del port corresponent a `run_llama.py`, `run_librechat.py` o `setup_rag.py`. Actualitza també les URL i les variables d'entorn que en depenguin, i després recrea els contenidors afectats.

### Exposició a la xarxa

Aquesta plataforma està pensada per a ús local, no com a desplegament públic reforçat. MongoDB s'inicia sense autenticació i el seu port es publica a l'amfitrió. No exposis els ports de la plataforma a xarxes no fiables sense afegir les restriccions de xarxa i l'autenticació adequades.
