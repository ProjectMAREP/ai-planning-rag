import os
import json
import math
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI

import psycopg2  # para leer summary_json desde la BD
from psycopg2.extras import Json

# ------------------ CONFIGURACIÓN ------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PORT = int(os.getenv("PORT", "8000"))

if not OPENAI_API_KEY:
    raise RuntimeError("Falta OPENAI_API_KEY en .env")

client = OpenAI(api_key=OPENAI_API_KEY)

# Configuración BD (PostgreSQL)
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


def db_enabled() -> bool:
    return all([DB_HOST, DB_NAME, DB_USER, DB_PASSWORD])


def get_db_conn():
    if not db_enabled():
        raise RuntimeError("BD no configurada (DB_HOST/DB_NAME/DB_USER/DB_PASSWORD).")
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )


app = FastAPI(title="Planning RAG MVP - Python")

# ------------------ CORS ------------------
# Configura orígenes permitidos mediante la variable de entorno `CORS_ORIGINS`.
# Si está vacía o es '*', se permiten todos los orígenes.
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")
if CORS_ORIGINS.strip() == "*" or not CORS_ORIGINS:
    _origins = ["*"]
else:
    _origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ MODELOS ------------------


class Budget(BaseModel):
    total: float
    currency: str = "COP"


class TeamMember(BaseModel):
    name: str
    role: str
    email: str


class GeneratePlanRequest(BaseModel):
    projectName: str
    description: str
    maxDurationDays: Optional[int] = None
    budget: Budget
    teamRoles: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    team: List[TeamMember] = Field(default_factory=list)


# ------------------ CARGA KB Y EMBEDDINGS ------------------

with open("kb.json", "r", encoding="utf-8") as f:
    KB = json.load(f)

KB_EMBEDDINGS = []


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def get_embedding(text: str) -> List[float]:
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return resp.data[0].embedding


def init_kb_embeddings():
    global KB_EMBEDDINGS
    KB_EMBEDDINGS = []
    for doc in KB:
        emb = get_embedding(doc["text"])
        KB_EMBEDDINGS.append(
            {
                "id": doc["id"],
                "text": doc["text"],
                "embedding": emb,
            }
        )
    print(f"KB embeddings inicializados: {len(KB_EMBEDDINGS)} documentos")


def retrieve_context(user_description: str, top_k: int = 3) -> List[str]:
    query_emb = get_embedding(user_description)
    scored = []
    for doc in KB_EMBEDDINGS:
        score = cosine_similarity(query_emb, doc["embedding"])
        scored.append(
            {
                "id": doc["id"],
                "text": doc["text"],
                "score": score,
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    top_docs = scored[:top_k]
    return [d["text"] for d in top_docs]


# ------------------ LECTURA DE summary_json DESDE BD ------------------


def load_summary_from_db(project_id: int) -> dict:
    """
    Lee el JSON de la columna summary_json para el id dado.
    Tabla recomendada:

    CREATE TABLE project_summaries (
        id           SERIAL PRIMARY KEY,
        summary_json JSONB NOT NULL
    );
    """
    if not db_enabled():
        raise HTTPException(
            status_code=500,
            detail="BD no configurada; no se puede leer summary_json desde la BD.",
        )

    try:
        conn = get_db_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT summary_json FROM project_plans WHERE id = %s",
            (project_id,),
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
    except Exception as e:
        print("Error leyendo summary_json desde BD:", e)
        raise HTTPException(
            status_code=500,
            detail="Error leyendo el resumen desde la base de datos.",
        )

    if row is None:
        raise HTTPException(status_code=404, detail="Resumen no encontrado")

    # psycopg2 convierte JSONB → dict automáticamente (si el tipo es json/jsonb)
    summary_json = row[0]

    if not isinstance(summary_json, dict):
        raise HTTPException(
            status_code=500,
            detail="summary_json no tiene formato JSON de objeto.",
        )

    return summary_json
def get_plan_text_for_embedding(plan: dict) -> str:
    """
    Construye un texto representativo del plan generado,
    combinando summary + tareas, para generar el embedding.
    """
    summary = plan.get("summary", "")
    tasks = plan.get("tasks", [])

    tasks_text_parts = []
    if isinstance(tasks, list):
        for t in tasks:
            if not isinstance(t, dict):
                continue
            name = t.get("name", "")
            desc = t.get("description", "")
            cat = t.get("category", "")
            tasks_text_parts.append(f"Tarea: {name}. {desc}. Categoria: {cat}.")

    tasks_text = "\n".join(tasks_text_parts)
    full_text = f"Resumen: {summary}\n\n{tasks_text}"
    return full_text

def save_generated_plan(project_id: int, plan: dict) -> None:
    """
    Actualiza la fila del proyecto con el plan generado y su embedding.
    Requiere columnas:
      - plan_json JSONB
      - embedding vector(1536)
    en la tabla project_plans.
    """
    if not db_enabled():
        print("BD no configurada, no se guarda plan_json/embedding.")
        return

    try:
        # 1. Construir texto del plan y sacar embedding
        plan_text = get_plan_text_for_embedding(plan)
        embedding = get_embedding(plan_text)

        # 2. Guardar en la base
        conn = get_db_conn()
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE project_plans
            SET plan_json = %s,
                embedding = %s
            WHERE id = %s
            """,
            (Json(plan), embedding, project_id),
        )

        if cur.rowcount == 0:
            print(f"Advertencia: no se encontró project_plans.id = {project_id} para actualizar.")
        else:
            print(f"plan_json y embedding (basado en el plan) actualizados para project_id={project_id}")

        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print("Error guardando plan_json/embedding en BD:", e)

# ------------------ LÓGICA INTERNA DE GENERACIÓN ------------------


def generate_plan_internal(req: GeneratePlanRequest) -> dict:
    """Lógica principal que genera el plan a partir de un GeneratePlanRequest."""
    # --- RAG: contexto de kb.json ---
    context_chunks = retrieve_context(req.description, top_k=3)
    context_text = "\n\n".join(
        [f"### Documento {i+1}:\n{c}" for i, c in enumerate(context_chunks)]
    )

    # --- JSON Schema para el LLM ---
    json_schema_description = """
Debes responder UN SOLO objeto JSON con esta estructura EXACTA:

{
  "projectName": "string",
  "summary": "string",
  "budget": {
    "total": number,
    "currency": "string"
  },
  "costAssumptions": {
    "Backend Developer": number,
    "Mobile Developer": number,
    "QA Engineer": number,
    "Project Manager": number
  },
  "team": [
    {
      "name": "string",
      "role": "string",
      "email": "string"
    }
  ],
  "tasks": [
    {
      "id": "string",
      "name": "string",
      "description": "string",
      "estimatedDays": number,
      "priority": "LOW" | "MEDIUM" | "HIGH",
      "category": "string",
      "assignedRole": "string",
      "assignedEmail": "string"
    }
  ]
}

REGLAS IMPORTANTES:
- Usa EXACTAMENTE los miembros del equipo proporcionados en la entrada.
- NO inventes nombres, roles, ni correos nuevos.
- Todas las asignaciones deben usar solo roles y correos del equipo dado.
- No incluyas texto fuera del JSON.
"""

    # --- Construcción del prompt ---
    roles_str = ", ".join(req.teamRoles) if req.teamRoles else "no especificados"
    constraints_str = " | ".join(req.constraints) if req.constraints else "ninguna"

    team_json = json.dumps(
        [m.dict() for m in req.team],
        ensure_ascii=False,
        indent=2,
    )

    user_prompt = (
        f"Quiero que generes un plan de proyecto para:\n"
        f"Nombre: {req.projectName}\n"
        f"Descripción: {req.description}\n"
        f"Presupuesto total: {req.budget.total} {req.budget.currency}\n"
        f"Duración máxima (días): {req.maxDurationDays or 'no especificado'}\n"
        f"Roles disponibles declarados: {roles_str}\n"
        f"Restricciones: {constraints_str}\n\n"
        f"Equipo disponible (USA SOLO ESTOS MIEMBROS, NO INVENTES OTROS):\n{team_json}\n\n"
        f"{json_schema_description}"
    )

    # --- Llamada al modelo ---
    completion = client.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un Project Manager senior especializado en planificación "
                    "de proyectos de software y fintech. Devuelves SIEMPRE JSON válido."
                ),
            },
            {
                "role": "system",
                "content": f"Contexto recuperado (RAG):\n\n{context_text}",
            },
            {"role": "user", "content": user_prompt},
        ],
    )

    raw = completion.choices[0].message.content.strip()

    # --- Limpieza del output ---
    if raw.startswith("```"):
        raw = raw.replace("```json", "").replace("```", "").strip()

    # --- Parseo JSON ---
    try:
        plan = json.loads(raw)
    except Exception:
        print("Error parseando JSON. Respuesta completa del modelo:")
        print(raw)
        raise HTTPException(
            status_code=500,
            detail="El modelo no devolvió JSON válido",
        )

    print(f"Plan generado para {req.projectName}")
    return plan


# ------------------ ENDPOINTS ------------------


# # (Opcional) Endpoint original que recibe el JSON en el body
# @app.post("/plans/generate")
# async def generate_plan(req: GeneratePlanRequest):
#     try:
#         return generate_plan_internal(req)
#     except HTTPException:
#         raise
#     except Exception as e:
#         print("Error general:", e)
#         raise HTTPException(status_code=500, detail="Error generando el plan")


# Nuevo endpoint: genera plan leyendo summary_json desde la BD
@app.post("/plans/generate/{project_id}")
async def generate_plan_from_db(project_id: int):
    try:
        summary_dict = load_summary_from_db(project_id)
        req = GeneratePlanRequest(**summary_dict)

        # 1. Generar el plan con tu lógica actual
        plan = generate_plan_internal(req)

        # 2. Guardar plan_json y embedding en la BD
        try:
            save_generated_plan(project_id, plan)
        except Exception as e:
            # No rompemos la respuesta al cliente si falla solo el guardado
            print("Error al guardar plan_json/embedding:", e)

        # 3. Devolver el plan al caller
        return plan

    except HTTPException:
        raise
    except Exception as e:
        print("Error general en generate-from-db:", e)
        raise HTTPException(
            status_code=500,
            detail="Error generando el plan desde la base de datos",
        )



# ------------------ INICIALIZADOR ------------------

if __name__ == "__main__":
    init_kb_embeddings()
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
else:
    init_kb_embeddings()
