# Pre-entrega 6: Orquestador multi-agente especializado

**Comisión #102135 · Alexandra Blasetti Kuhn**

Prototipo de un **orquestador multi-agente de análisis e investigación** hecho con LangGraph. Un **Supervisor** recibe la consulta, decide qué especialista interviene, evalúa cada aporte con una rúbrica y, cuando la tarea está completa, pasa a una fase de **síntesis** final.

> **Cómo leer esta entrega**
> - **Si no sos del área técnica:** empezá por [En pocas palabras](#en-pocas-palabras), seguí con [Cómo leer los resultados de la demo](#cómo-leer-los-resultados-de-la-demo) y usá el [Glosario](#glosario) cuando aparezca una sigla.
> - **Si corregís la entrega:** la tabla [Requisitos de la consigna y dónde se cumplen](#requisitos-de-la-consigna-y-dónde-se-cumplen) resume cada punto con su archivo. La evidencia de ejecución está en `trazas/` y en `demo_delegacion.ipynb`.

## En pocas palabras

Imaginá un pequeño equipo de trabajo dentro de un club deportivo:

| Rol en el equipo | En el sistema | Qué hace |
|---|---|---|
| Coordinador | **Supervisor** | Lee la pregunta, reparte el trabajo, revisa lo que le entregan y decide cuándo está listo. No responde él mismo. |
| Bibliotecario | **Investigador** | Busca qué dicen los artículos científicos sobre el tema. Todo lo que afirma lleva la cita del artículo y la página. |
| Estadístico | **Analista** | Revisa la planilla de entrenamientos del jugador, detecta errores de carga y hace las cuentas. |
| Redactor | **Sintetizador** | Junta lo que trajeron los otros dos y escribe una respuesta clara para el preparador físico. |

Cada integrante es un **agente**: un programa que usa un modelo de inteligencia artificial (IA) para razonar y tiene sus propias **herramientas** (buscar en la biblioteca, leer la planilla, calcular). Ninguno puede hacer el trabajo del otro, y el coordinador tiene reglas fijas para no quedarse dando vueltas: un número máximo de pasos y de correcciones por integrante.

**¿Por qué no preguntarle directamente a un chatbot?** Porque un chatbot no conoce la planilla del jugador y puede inventar cifras o citas. Acá las cuentas salen de un programa que se puede verificar, y la evidencia sale de 8 artículos concretos. Si algo no está en esos artículos, el sistema lo dice en vez de inventarlo.

**Además, el sistema recuerda la conversación:** se puede cerrar el programa, volver a abrirlo y repreguntar ("¿y si la semana que viene le bajamos la carga un 30 %?") sin repetir los datos.

> Es un prototipo educativo. Los datos del jugador son de ejemplo y las respuestas no reemplazan el criterio de un profesional.

## El caso de uso

Un preparador físico pregunta, por ejemplo:

> *Para el jugador J07 (archivo cargas_j07.csv): ¿qué dicen los papers sobre cómo se calculan e interpretan la monotonía, el strain y el ACWR? Después calculá esos indicadores para sus últimas 4 semanas y decime si hay alguna señal de alerta según esa evidencia.*

La consulta necesita **dos dominios distintos**:

| Dominio | Especialista | Con qué trabaja |
|---|---|---|
| Evidencia científica | **Investigador** | La biblioteca de 8 papers de ciencias del deporte indexada en **Pinecone en la Pre-entrega 4** (202 chunks). Se reutiliza el índice tal cual, sin volver a indexar. |
| Cálculo sobre datos | **Analista** | El registro diario de cargas del jugador (`data/cargas_j07.csv`): valida el esquema y calcula carga por sesión (session-RPE), carga semanal, monotonía, strain, ACWR y escenarios. |

Las fórmulas que usa el Analista están en los mismos papers que consulta el Investigador: session-RPE, monotonía y strain en Haddad et al. 2017; ACWR y EWMA en Rossi et al. 2018. Así se puede contrastar la evidencia con el cálculo.

## Arquitectura

*En simple: el diagrama es el mapa del trabajo. Todo pasa por el supervisor, que manda a buscar, manda a calcular o da por terminada la tarea.*

Diagrama generado con `graph.get_graph().draw_mermaid()` (`python exportar_grafo.py` guarda `docs/grafo.mmd` y `docs/grafo.png`). Las líneas punteadas son la arista condicional del supervisor.

```mermaid
graph TD;
	__start__([START]):::first
	preparar_turno(preparar_turno)
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintetizador(sintetizador)
	__end__([END]):::last
	__start__ --> preparar_turno;
	analista --> supervisor;
	investigador --> supervisor;
	preparar_turno --> supervisor;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> sintetizador;
	sintetizador --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Adentro de cada especialista hay un ciclo ReAct propio (`docs/grafo_especialista.mmd`), armado con `create_agent`:

```mermaid
graph TD;
	model(model) -.-> tools(tools);
	tools -.-> model;
	start([START]) --> model;
	model -.-> fin([END]);
```

| Nodo | Archivo | Qué hace | Herramientas |
|---|---|---|---|
| `preparar_turno` | `graph.py` | Abre un turno: incrementa `turno` y reinicia los contadores de control. No borra la memoria. | — |
| `supervisor` | `agents/supervisor.py` | Evalúa el último aporte con la rúbrica y decide `investigador`, `analista` o `FINALIZAR`. Las guardas de código pueden cambiar esa decisión. | — |
| `investigador` | `agents/research_agent.py` | Busca evidencia y devuelve hallazgos con citas `[paper p.N]`. | `buscar_evidencia`, `ficha_fuente` |
| `analista` | `agents/analyst_agent.py` | Valida el CSV y calcula los indicadores. Todo número sale de una herramienta. | `validar_registro`, `calcular_indicadores`, `proyectar_semana` |
| `sintetizador` | `agents/synthesizer.py` | Integra los aportes en la respuesta final, con citas y limitaciones. | — |

### Por qué esta topología

Elegí una topología **jerárquica con supervisor** (hub and spoke): los especialistas nunca se hablan entre sí y todo pasa por el supervisor.

- **Un solo punto de decisión.** El flujo lo controla un nodo, con una rúbrica explícita y guardas que se pueden auditar. En una red de agentes que se pasan el control entre ellos (swarm), las condiciones de parada quedan repartidas y es más fácil caer en bucles.
- **Flujo dinámico.** Un pipeline fijo (investigador → analista → síntesis) haría trabajo de más. Con supervisor, una pregunta solo de evidencia no pasa por el Analista, y una repregunta como "¿y si bajamos 30 %?" va directo al Analista y reutiliza la evidencia anterior (se ve en la traza de la fase 2).
- **Especialistas con herramientas acotadas.** El Investigador no puede leer los datos del atleta y el Analista no puede buscar en la biblioteca. Cada uno tiene un prompt corto y una responsabilidad.
- **Síntesis separada.** Redactar la respuesta es un paso propio, así el supervisor no mezcla "decidir" con "responder".

## Estado compartido (`state.py`)

*En simple: es el expediente común del equipo. Cada entrega queda anotada con su autor y nadie puede borrar lo que escribió otro.*

`EstadoOrquestador` es un `TypedDict` que hereda de `MessagesState`:

| Campo | Reducer | Para qué |
|---|---|---|
| `messages` | `add_messages` | **Solo el diálogo**: preguntas del usuario y respuestas del sintetizador. |
| `contribuciones` | `operator.add` | Qué agente aportó qué: `id`, `turno`, `agente`, `instruccion` recibida, `resultado`, `herramientas` (args, estado, intentos, errores previos, resultado), `fuentes`, `estado` (`ok`/`incompleto`/`error`), `nota`, `duracion_s`. |
| `decisiones` | `operator.add` | Bitácora del supervisor: paso, evaluación con la rúbrica, destino, instrucción y `forzado_por` (si una guarda cambió la decisión). |
| `turno`, `pasos_supervisor` | último valor | Contadores de control (el de pasos se reinicia en cada turno). |
| `siguiente`, `instruccion_actual`, `tarea_completa` | último valor | Ruteo y cierre. `siguiente` y `tarea_completa` son los campos `next_agent` y `task_completed` que sugiere la consigna. |

Como `contribuciones` y `decisiones` solo **agregan**, ningún agente puede pisar el aporte de otro y el estado conserva la autoría de cada dato. Todo se guarda por `thread_id` con `AsyncSqliteSaver`.

## El supervisor: rúbrica y condiciones de parada

*En simple: el coordinador revisa cada entrega con una lista de criterios y tiene topes fijos para no quedarse pidiendo correcciones para siempre.*

**Rúbrica** (en el prompt del supervisor, que además recibe *chequeos automáticos* calculados por código para cada aporte):

| Criterio | Se cumple si... | Chequeo automático |
|---|---|---|
| R1 Investigador | Cada afirmación tiene cita de un fragmento recuperado, o declara que no hay evidencia. | cantidad de `fuentes` / `sin_evidencia` |
| R2 Analista | Los números vienen de `calcular_indicadores` o `proyectar_semana` con estado ok, e informa filas excluidas y período. | `calculo_ok` |
| R3 Cobertura | Cada parte de la pregunta tiene un aporte con estado `ok`. | estado de cada aporte |
| R4 Coherencia | Evidencia y cálculo usan las mismas definiciones; si no, se devuelve el trabajo con una instrucción correctiva. | — |

**Condiciones de parada** (evitan el "supervisor infinito"; el LLM no las puede saltear):

1. `MAX_PASOS_SUPERVISOR` (6): al llegar al tope, el supervisor pasa a la síntesis con lo que haya.
2. `MAX_REVISIONES_POR_AGENTE` (1): cada especialista interviene como máximo 2 veces por turno.
3. Si el LLM del supervisor falla dos veces al decidir, se pasa a la síntesis.
4. `RECURSION_LIMIT` (20) es la **red de seguridad**. `config.py` exige que sea mayor que el peor caso de las guardas (`2 × MAX_PASOS + 2`), así las guardas cortan antes. Si igual se alcanza, se repara el hilo (ver abajo).
5. `RECURSION_LIMIT_ESPECIALISTA` (16) limita el ciclo ReAct interno de cada especialista.

## Conflictos entre agentes y contaminación de contexto

*En simple: los especialistas no se pisan entre sí, y cada uno recibe solo lo que necesita para su tarea.*

- **Sin escrituras concurrentes.** Los nodos corren en secuencia y cada especialista escribe solo su propia `Contribucion`. Ningún campo tiene dos dueños.
- **Un solo árbitro.** Si la evidencia y el cálculo no coinciden (por ejemplo, otra definición de ACWR), la regla R4 obliga al supervisor a devolver el trabajo con una instrucción correctiva. Si no se resuelve dentro del tope de revisiones, el sintetizador tiene que **mostrar** la discrepancia, no esconderla.
- **Contexto mínimo por rol.** El especialista recibe **solo** la instrucción autocontenida que escribe el supervisor (archivo, fecha, factor, qué buscar), sin el historial ni la metadata del sistema. Corre en un hilo aislado, y sus tool calls y resultados no entran al hilo persistido. El supervisor ve un resumen acotado (pregunta, diálogo reciente y aportes recortados) y el sintetizador, solo los aportes. El test `test_especialista_recibe_solo_su_instruccion` lo verifica.

## Correcciones de la Pre-entrega 5 aplicadas

*En simple: la entrega anterior tenía tres puntos para mejorar. Ahora la conversación queda en orden aunque se corte, se ve en el registro real cómo el sistema reintenta tras un error, y se demuestra que recuerda la conversación después de cerrar y volver a abrir el programa.*

| Observación | Cómo se resolvió | Dónde se ve |
|---|---|---|
| Reparar el hilo cuando se corta por `recursion_limit` (quedaba una llamada a herramienta sin respuesta). | **Prevención:** los tool calls viven en el hilo aislado de cada especialista, así que el hilo persistido nunca guarda uno. Si un especialista choca con su límite, su aporte queda `incompleto` y se conserva lo que hizo. **Reparación:** `runner.reparar_hilo()` reemplaza (mismo id) cualquier `AIMessage` con tool calls sin respuesta, descarta los nodos pendientes con `aupdate_state(..., as_node="sintetizador")` y deja un aviso. El turno siguiente arranca limpio. | `trazas/fase3_corte_y_reparacion.log` · tests `test_corte_por_recursion_limit_repara_el_hilo` y `test_reparar_hilo_cancela_llamadas_huerfanas` |
| Mostrar en la traza **real** el reintento tras un error. | Middleware `ReintentosHerramientas`: ante una falla transitoria (red, timeout, 429, 5xx) reintenta con espera exponencial y registra cada intento. Ante un error de argumentos, el error vuelve al LLM para que corrija. En la fase 1 la primera búsqueda falla **a propósito** (`InyectorFallas`) para que el reintento sea reproducible con el modelo real: es el mismo camino que toma un 429 de verdad. | `trazas/fase1_delegacion.log` (líneas `intento 1/3 falló ... Reintento` y `OK en el intento 2`) |
| Mostrar en la traza real la **memoria entre reinicios**. | `demo.py --fase 2` es **otro proceso** (otro PID) sobre el mismo `thread_id`. La pregunta no menciona el archivo: el orquestador lo recupera del checkpoint SQLite y reutiliza la evidencia del turno anterior. | `trazas/fase2_memoria_reinicio.log` (PID distinto, checkpoint encontrado y verificaciones) |

Además se mantienen las correcciones anteriores: versiones fijas en `requirements.txt` (Pre-entrega 3) y el umbral de similitud calibrado (0.70) para decir "no hay evidencia" en vez de inventar (Pre-entrega 4).

## Datos

- **Biblioteca de papers** (`data/fuentes.json`): los 8 papers open access (CC BY) de la Pre-entrega 4, ya indexados en Pinecone: Haddad 2017 (session-RPE, monotonía, strain), Rossi 2018 (ACWR, EWMA, predicción de lesiones), Buchheit 2014, Schneider 2018, Rabbani 2019, Torres-Ronda 2022, Beato 2018 y Gómez-Carmona 2020.
- **Registro del jugador J07** (`data/cargas_j07.csv`): 28 días (16/11 al 13/12/2026) con fecha, tipo de sesión, RPE (escala CR-10) y minutos. **Son datos de ejemplo generados para la demo, no de un atleta real.** Las 3 primeras semanas son estables y la cuarta tiene un pico de carga. La línea 11 trae un error a propósito (`rpe = 30`, fuera de la escala 0-10) para que el Analista lo detecte con la validación de esquema (Pydantic) y lo informe.

## Cómo correrlo

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
:: completar GOOGLE_API_KEY y PINECONE_API_KEY en el .env

python -m pytest -q              :: 11 tests sin API (modelos guionados y biblioteca en memoria)
python exportar_grafo.py         :: docs/grafo.mmd y docs/grafo.png
python verificar_entorno.py      :: claves, índice Pinecone, búsqueda de prueba y LLM
python demo.py --fase 1          :: delegación completa + reintento
python demo.py --fase 2          :: memoria entre reinicios (otro proceso)
python demo.py --fase 3          :: corte por recursion_limit + reparación
jupyter nbconvert --to notebook --execute --inplace demo_delegacion.ipynb
python main.py --thread mi-consulta   :: chat por consola con memoria
```

## Evidencia del flujo de delegación

- **`demo_delegacion.ipynb`**: notebook ejecutado con el modelo real. Muestra el grafo, la consulta en vivo con la traza de cada delegación, la tabla de aportes (quién aportó qué), la bitácora del supervisor y la respuesta final.
- **`trazas/`**: un `.log` legible y un `.json` completo por fase. Cada fase termina con verificaciones automáticas (`PASA` / `FALLA`; `AVISO` para lo que depende de la decisión del LLM).

| Fase | Qué demuestra |
|---|---|
| 1 | Supervisor → Investigador → Supervisor → Analista → Supervisor → Sintetizador, con la falla y el reintento de la primera búsqueda, el error de esquema detectado en la línea 11 y la rúbrica aplicada. Ver en [Limitaciones](#limitaciones) por qué la respuesta registrada no encontró las fórmulas de monotonía y strain. |
| 2 | Reinicio real del proceso: el mismo `thread_id` recupera el diálogo, el archivo y los aportes. El supervisor delega solo al Analista (`proyectar_semana` con factor 0.7). |
| 3 | Con `recursion_limit=4` el turno se corta después del Investigador. El hilo se repara (pendientes `['analista'] → []`) y "Continuá con lo que faltó" se completa sin errores. |

### Cómo leer los resultados de la demo

Los archivos `.log` de `trazas/` cuentan, línea por línea, qué hizo cada integrante del equipo. Estas son las líneas más importantes:

| Línea en el log | Qué significa |
|---|---|
| `[supervisor] paso 1 -> investigador` | El coordinador decidió que primero hay que buscar evidencia. |
| `evaluación: ...` | Lo que opinó el coordinador del último trabajo entregado, según su lista de criterios (la rúbrica). |
| `instrucción: ...` | El pedido concreto que le pasó al especialista. Es lo único que el especialista recibe. |
| `-> buscar_evidencia(...) = ok` | El especialista usó una herramienta y funcionó. |
| `intento 1/3 falló ... Reintento` | Una herramienta falló (en la demo, a propósito) y el sistema lo volvió a intentar solo. |
| `GUARDA: ...` | Una regla fija obligó a cerrar, por ejemplo porque se alcanzó el máximo de pasos. |
| `CORTE` y `REPARACIÓN DEL HILO` | Se cortó la ejecución a propósito y el sistema dejó la conversación en orden para poder seguir. |
| `[sintetizador] respuesta final` | La respuesta que recibe el usuario. |

Al final de cada log hay una lista de **verificaciones** automáticas:

- **PASA:** se demostró lo que la fase tenía que demostrar.
- **FALLA:** no se demostró y hay que repetir la fase.
- **AVISO:** algo deseable que depende de cómo decidió el modelo de IA. No es un error.

En el notebook, la misma información aparece en tablas.

## Tests offline

`python -m pytest -q` corre 11 tests sin API keys:

- delegación completa y estado compartido con autoría;
- reintento tras falla transitoria y corrección tras error de argumentos;
- aislamiento del contexto de los especialistas;
- memoria al reabrir la base SQLite;
- guardas de `MAX_REVISIONES` y `MAX_PASOS`;
- corte por `recursion_limit` con reparación;
- llamadas huérfanas canceladas;
- especialista cortado que queda `incompleto` sin contaminar el hilo;
- cálculos verificados a mano (semana 4: 3455 UA, monotonía 2.43, strain 8405.9; ACWR 1.43);
- rechazo de entradas inválidas;
- umbral de "sin evidencia".

## Requisitos de la consigna y dónde se cumplen

| Requisito | Implementación |
|---|---|
| Topología jerárquica con Supervisor como router y controlador de flujo | `graph.py`, `agents/supervisor.py` |
| Agente de Búsqueda/Investigación con herramientas sobre fuentes externas | `agents/research_agent.py` + `tools/evidencia.py` (Vector DB Pinecone de la Pre-entrega 4) |
| Agente de Análisis/Cómputo | `agents/analyst_agent.py` + `tools/cargas.py` (cálculos y validación de esquemas con Pydantic) |
| Estado compartido estructurado que rastrea qué agente aportó qué | `state.py` (`EstadoOrquestador(MessagesState)`, `Contribucion`, `Decision`) |
| El supervisor decide si la tarea está completa o si alguien debe refinar | Rúbrica R1-R4 + chequeos automáticos + `MAX_REVISIONES_POR_AGENTE` |
| `StateGraph`, `add_node`, aristas condicionales con `Literal` | `graph.py` (`enrutar(...) -> Literal["investigador", "analista", "sintetizador"]`) |
| Especialistas con `create_react_agent` | `create_agent` de `langchain.agents`, su reemplazo oficial en LangGraph 1.x (`create_react_agent` está deprecado y redirige ahí) |
| Al menos una herramienta funcional por agente | 2 del Investigador y 3 del Analista |
| Validación antes del END | Rúbrica en el prompt del supervisor + chequeos por código |
| Condición de parada clara (evitar el supervisor infinito) | Contador de pasos, tope de revisiones y `recursion_limit` como red de seguridad |
| Evitar la contaminación de contexto | Hilo aislado por especialista con instrucción autocontenida |
| Prueba de la interacción completa | `demo.py --fase 1` y `demo_delegacion.ipynb` |
| README con diagrama, topología y manejo de conflictos | Este archivo |
| Video corto o notebook | `demo_delegacion.ipynb` |

## Limitaciones

- El registro de cargas es de ejemplo, y 28 días alcanzan apenas para el ACWR. El EWMA crónico necesita más historia, y la herramienta lo advierte.
- La biblioteca tiene 8 papers: lo que no esté ahí se responde como "sin evidencia".
- **El umbral de similitud es estricto para búsquedas por palabras clave.** El umbral de 0.70 se calibró en la Pre-entrega 4 con preguntas completas en español. El Investigador, en cambio, busca con palabras clave cortas en inglés, que dan similitudes más bajas. En la fase 1 los fragmentos recuperados quedaron entre 0.702 y 0.709, y la búsqueda `monotony strain calculation formula foster` quedó toda por debajo del umbral. Por eso la respuesta registrada tiene dos vacíos que no son reales:
  - Dice que la biblioteca no tiene las fórmulas de monotonía y strain, pero están en Haddad 2017.
  - Dice que no hay un umbral para el ACWR, pero Rossi 2018 cita que, en jugadores de cricket, un ACWR mayor a 2 se asoció con un riesgo de lesión de 2 a 4 veces mayor.

  El sistema hizo lo que estaba diseñado para hacer: declaró el vacío en vez de completarlo con conocimiento propio. La mejora pendiente es recalibrar el umbral con consultas como las que genera el Investigador, o pedirle que busque con preguntas completas.
- La calidad de la delegación depende del LLM. Las guardas garantizan que termine, no que cada decisión sea la óptima. Por eso la fase 2 marca como `AVISO`, y no como `FALLA`, si el supervisor vuelve a llamar al Investigador.
- El modelo es Gemini (capa gratuita). Para cambiar a Claude alcanza con `LLM_PROVIDER=anthropic`, un `LLM_MODEL` de Claude y `pip install langchain-anthropic`.

## Glosario

### Ciencias del deporte

| Término | Nombre completo | En palabras simples |
|---|---|---|
| **RPE** | *Rating of Perceived Exertion* (percepción subjetiva del esfuerzo) | Qué tan duro le resultó el entrenamiento al jugador, según él mismo. |
| **CR-10** | *Category-Ratio 10* (escala de Borg modificada por Foster) | La escala de 0 (reposo) a 10 (máximo) con la que se puntúa el RPE. Por eso un valor de 30 es un error de carga. |
| **session-RPE (sRPE)** | Carga de la sesión por percepción del esfuerzo | RPE × minutos de la sesión. Ejemplo: 90 minutos con RPE 8 = 720 UA. |
| **UA** | Unidades arbitrarias (*AU, arbitrary units*) | La unidad de la carga. Sirve para comparar al jugador consigo mismo, no tiene equivalencia física. |
| **Carga semanal** | — | La suma de las cargas de los 7 días. |
| **Monotonía** | *Training monotony* | Qué tan parecidos fueron los días de la semana: carga media diaria ÷ variación de la carga. Alta = casi no hubo días livianos. |
| **Strain** | *Training strain* (tensión del entrenamiento) | Carga semanal × monotonía. Junta en un número cuánto se entrenó y qué tan parejo fue. |
| **Carga aguda** | *Acute load* | Lo que entrenó en la última semana. |
| **Carga crónica** | *Chronic load* | El promedio semanal del último mes. Representa "a qué está acostumbrado". |
| **ACWR** | *Acute:Chronic Workload Ratio* (relación carga aguda : crónica) | Carga aguda ÷ carga crónica. Un valor de 1 es una semana normal para él; por encima de 1, la semana fue más pesada que lo habitual. |
| **EWMA** | *Exponentially Weighted Moving Average* (media móvil exponencial) | Un promedio que les da más peso a los días recientes. Es otra forma de calcular el ACWR. |
| **HRV** | *Heart Rate Variability* (variabilidad de la frecuencia cardíaca) | Indicador de recuperación que aparece en algunos papers de la biblioteca. |
| **GPS / GNSS** | *Global Positioning System* / *Global Navigation Satellite System* | Dispositivos que miden distancia y velocidad del jugador en el campo. |

### Inteligencia artificial y programación

| Término | Nombre completo | En palabras simples |
|---|---|---|
| **IA** | Inteligencia artificial | Programas que realizan tareas que normalmente requieren razonamiento humano. |
| **LLM** | *Large Language Model* (modelo de lenguaje grande) | El "cerebro" que lee y escribe texto. Acá se usa **Gemini**, de Google. |
| **Agente** | — | Un programa que usa un LLM para decidir qué hacer y puede usar herramientas. |
| **Multi-agente** | — | Varios agentes con roles distintos que trabajan coordinados. |
| **Orquestador / Supervisor** | — | El agente coordinador que reparte el trabajo y decide cuándo terminar. |
| **Herramienta** | *Tool* | Una función concreta que un agente puede usar: buscar en la biblioteca, validar la planilla, calcular. |
| **ReAct** | *Reason + Act* (razonar y actuar) | La forma de trabajar de cada especialista: piensa, usa una herramienta, mira el resultado y repite hasta terminar. |
| **Prompt** | — | Las instrucciones escritas que recibe el LLM. |
| **Rúbrica** | — | La lista de criterios con la que el supervisor revisa cada entrega antes de cerrar. |
| **Guarda** | — | Una regla fija del programa que el LLM no puede saltear (por ejemplo, un máximo de pasos). |
| **LangGraph / LangChain** | — | Bibliotecas de Python para construir agentes y conectar sus pasos. |
| **Grafo, nodo, arista** | *Graph, node, edge* | El "mapa" del flujo: los nodos son las etapas (supervisor, investigador...) y las aristas, los caminos posibles entre ellas. |
| **Arista condicional** | *Conditional edge* | Un camino que se elige en el momento según la decisión del supervisor. |
| **Estado compartido** | *Shared state* | El "expediente" común donde queda anotado qué aportó cada agente. |
| **Hilo / thread_id** | *Thread* | Una conversación con su propia memoria. Cada `thread_id` es una conversación distinta. |
| **Checkpoint** | Punto de control | Una copia guardada del estado de la conversación. Permite retomarla después de cerrar el programa. |
| **SQLite** | — | Una base de datos en un archivo, donde se guardan los checkpoints. |
| **recursion_limit** | Límite de pasos | La cantidad máxima de pasos que LangGraph permite en una ejecución antes de cortarla. |
| **Contaminación de contexto** | — | Darle a un agente información que no necesita; lo distrae y gasta recursos. Acá se evita: cada especialista recibe solo su instrucción. |
| **RAG** | *Retrieval-Augmented Generation* (generación aumentada con recuperación) | Que la IA responda a partir de documentos que primero busca, en vez de solo con lo que "sabe". |
| **Embedding** | — | Una lista de números que representa el significado de un texto. Textos parecidos tienen números parecidos. |
| **Base de datos vectorial / Pinecone** | *Vector database* | Una base que guarda embeddings y encuentra los fragmentos más parecidos a una pregunta. Pinecone es el servicio usado, armado en la Pre-entrega 4. |
| **Similitud / umbral** | *Cosine similarity* | Qué tan parecido es un fragmento a la pregunta (de 0 a 1). Debajo de 0.70 se considera que no hay evidencia. |
| **API / API key** | *Application Programming Interface* | La forma en que el programa se conecta con Gemini o Pinecone. La *key* es la contraseña de acceso, y nunca se sube al repositorio. |
| **Error 429** | *Too Many Requests* | El servicio avisa que se hicieron demasiadas consultas seguidas; el sistema espera y reintenta. |
| **Reintento** | *Retry* | Volver a intentar una herramienta que falló por un problema pasajero. |
| **Middleware** | — | Una capa que envuelve cada uso de herramienta; acá se encarga de los reintentos. |
| **CSV** | *Comma-Separated Values* | Una planilla guardada como texto, con columnas separadas por comas. |
| **JSON** | *JavaScript Object Notation* | Un formato de texto ordenado para guardar datos; las trazas completas están en JSON. |
| **Esquema / Pydantic** | — | Las reglas que tiene que cumplir cada fila de la planilla (por ejemplo, RPE entre 0 y 10). Pydantic es la biblioteca que lo controla. |
| **Traza / log** | — | El registro paso a paso de lo que hizo el sistema. |
| **PID** | *Process ID* (identificador de proceso) | El número que la computadora le asigna a cada programa en ejecución. Si cambia, es otro proceso: así se prueba el reinicio. |
| **Test offline** | — | Una prueba automática que corre sin conectarse a Gemini ni a Pinecone, con respuestas simuladas. |
| **Mermaid** | — | Un lenguaje para dibujar diagramas a partir de texto; GitHub lo muestra como imagen. |
| **Notebook (Jupyter)** | — | Un documento que mezcla explicaciones, código y sus resultados. |

## Estructura

```
├── state.py                 esquema del estado compartido
├── graph.py                 StateGraph: nodos, arista condicional (Literal), RetryPolicy
├── runner.py                ejecución con traza, checkpointer SQLite, reparación del hilo
├── config.py                configuración (.env) y límites
├── agents/
│   ├── research_agent.py    Investigador (create_agent + buscar_evidencia, ficha_fuente)
│   ├── analyst_agent.py     Analista (create_agent + validar_registro, calcular_indicadores, proyectar_semana)
│   ├── supervisor.py        rúbrica, salida estructurada y guardas
│   ├── synthesizer.py       síntesis final
│   └── common.py            middleware de reintentos, inyector de fallas, ejecución aislada
├── tools/
│   ├── evidencia.py         búsqueda en Pinecone con umbral de similitud
│   └── cargas.py            esquema Pydantic del registro y cálculos
├── data/                    cargas_j07.csv, fuentes.json
├── docs/                    grafo.mmd, grafo_especialista.mmd, grafo.png
├── trazas/                  logs y JSON de la demo
├── tests/                   tests offline
├── demo.py · main.py · verificar_entorno.py · exportar_grafo.py
└── demo_delegacion.ipynb
```
