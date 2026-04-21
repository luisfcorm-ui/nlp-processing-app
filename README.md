# NLP Processing App

Aplicación web y API para procesamiento del lenguaje natural construida con FastAPI.

## Funcionalidades
- Análisis de sentimiento
- Clasificación básica de texto
- Extracción de keywords
- Resumen automático
- Detección simple de entidades tipo nombre propio
- Interfaz web moderna
- Endpoint API en JSON

## Estructura

```
app/
  main.py
  nlp_engine.py
  templates/
    index.html
requirements.txt
README.md
```

## Instalación

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
uvicorn app.main:app --reload
```

Luego abre:

- Web: http://127.0.0.1:8000
- Docs API: http://127.0.0.1:8000/docs

## Endpoint API

`POST /api/analyze`

Body:

```json
{
  "text": "OpenAI develops useful AI tools for people and companies."
}
```

## Respuesta ejemplo

```json
{
  "sentiment": {
    "polarity": 0.3,
    "subjectivity": 0.2,
    "label": "positive"
  },
  "classification": "positive_feedback",
  "summary": "OpenAI develops useful AI tools for people and companies.",
  "keywords": ["useful ai tools", "people companies"],
  "entities_like": [{"text": "OpenAI", "count": 1}],
  "length": {
    "characters": 56,
    "words": 9
  }
}
```

## Recomendación para GitHub
Sube este proyecto como repositorio tipo portafolio o MVP técnico. Puedes acompañarlo con capturas, despliegue en Render o Railway y pruebas futuras.
