# NLP Processing App v2

Sistema de procesamiento de lenguaje natural para español, con API y aplicación web. Usa
Transformers para sentimiento, reconocimiento de entidades y clasificación contextual; el
resumen y las palabras clave usan métodos extractivos reproducibles.

## Qué cambió respecto al MVP original

- Sentimiento contextual con RoBERTuito: positivo, negativo y neutral con confianza.
- NER real para personas, organizaciones, lugares, productos, eventos y fechas.
- Clasificación *zero-shot*: las categorías se deciden en cada petición.
- Textos largos procesados por fragmentos con agregación ponderada.
- Resumen extractivo y palabras clave TF-IDF en español.
- Validación de entradas, lotes limitados, errores explícitos y metadatos de ejecución.
- Pruebas automatizadas, evaluación, Docker y CI.

La aplicación no sustituye reglas por una caja negra: cada resultado informa el modelo o método
que lo produjo.

## Arquitectura

```text
app/
  api/routes.py          Endpoints HTTP
  services/engine.py     Inferencia, agregación y carga diferida de modelos
  services/text_utils.py Segmentación, resumen y keywords
  schemas.py             Contratos y validación
  static/ + templates/   Interfaz web
tests/                   Pruebas sin descargar modelos
scripts/evaluate.py      Evaluación contra un conjunto etiquetado
data/eval/               Datos de evaluación de ejemplo
```

Los modelos se cargan de forma diferida. La API puede iniciar y responder a los endpoints de salud
sin reservar varios GB de memoria; la primera petición de análisis descarga los modelos y tarda más.

## Ejecución local

Requiere Python 3.11 y varios GB libres para los modelos.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-ml.txt
cp .env.example .env
uvicorn app.main:app --reload
```

- Interfaz: <http://127.0.0.1:8000>
- Documentación OpenAPI: <http://127.0.0.1:8000/docs>
- Estado: <http://127.0.0.1:8000/health/ready>

## Docker

```bash
docker compose up --build
```

El volumen `huggingface-cache` conserva los modelos entre reinicios. El contenedor usa CPU por
defecto y un solo proceso para no duplicar los modelos en memoria.

## API

### Analizar un texto

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "El equipo de Acme resolvió el problema en Monterrey y el servicio fue excelente.",
    "labels": ["queja", "felicitación", "consulta", "soporte técnico"],
    "summary_sentences": 2
  }'
```

La respuesta incluye sentimiento, clasificación, entidades con offsets, keywords, resumen,
métricas y nombres de los modelos. `POST /api/analyze` se conserva como alias de compatibilidad.

### Procesar un lote

`POST /api/v1/analyze/batch` recibe `{"items": [...]}`. El límite predeterminado es 16 textos
para evitar que una petición monopolice la CPU o GPU.

### Inspeccionar modelos

`GET /api/v1/models` devuelve los modelos configurados y cuáles ya están cargados.

## Configuración

Las variables usan el prefijo `NLP_`. Las principales están documentadas en `.env.example`:

- `NLP_DEVICE`: `auto`, `cpu`, `mps`, `cuda` o un dispositivo compatible con Transformers.
- `NLP_MAX_TEXT_CHARS`: límite por texto.
- `NLP_CHUNK_CHARS`: tamaño aproximado de cada fragmento.
- `NLP_*_MODEL`: permite reemplazar cada modelo sin cambiar código.
- `NLP_MODEL_REVISION`: revisión del modelo de clasificación; en producción conviene usar un SHA.
- `NLP_CORS_ORIGINS_CSV`: orígenes web permitidos, vacío por defecto.

## Calidad y evaluación

Las pruebas no descargan modelos: sustituyen la inferencia por dobles deterministas y verifican el
contrato HTTP, los límites, los offsets y los métodos extractivos.

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest --cov=app
```

Para una evaluación real —que sí carga los modelos—:

```bash
python scripts/evaluate.py data/eval/spanish_nlp.jsonl
```

El script informa accuracy y macro-F1. El JSONL incluido es una comprobación mínima; antes de usar
el sistema para decisiones reales debe sustituirse por datos representativos del dominio.

## Límites y decisiones conscientes

- RoBERTuito está orientado a contenido social en español; otro dominio exige evaluación y quizá
  ajuste fino.
- La clasificación zero-shot ofrece flexibilidad, pero no reemplaza un clasificador entrenado cuando
  existen suficientes datos etiquetados.
- El resumen es extractivo: conserva frases originales y requiere menos memoria que un modelo
  generativo multilingüe de varios GB.
- Pysentimiento no expone una confianza agregada por entidad; por eso el campo `confidence` de NER
  es `null` en vez de inventar una cifra.
- Deben revisarse las licencias de los modelos y de sus conjuntos de entrenamiento antes de un uso
  comercial.
- Autenticación y rate limiting pertenecen al gateway o proxy de despliegue y no se habilitan por
  defecto en esta aplicación.
