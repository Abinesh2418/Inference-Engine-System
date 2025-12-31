from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from contextlib import asynccontextmanager

from api.routes import router
from core.cache import get_cache_client
from core.clients.groq_client import get_groq_client

# PostgreSQL Integration
from model_object_creation.database import init_db
from model_object_creation.routes import router as model_object_router

# Dynamic Model Registration
from model_registration.model_routes import router as model_registration_router

# Embedding-based Decision Agent
from embeddings import get_embedding_store
from decision_agent import get_decision_agent

# Global cache client
CACHE_CLIENT = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global CACHE_CLIENT
    
    # Initialize Groq client
    groq_client = get_groq_client()
    available_models = groq_client.get_available_models()
    print(f"✅ Groq API initialized")
    
    # Initialize embedding store
    embedding_store = get_embedding_store()
    
    # Initialize Decision Agent
    decision_agent = get_decision_agent()
    print(f"✅ Decision Agent ready")
    
    # Initialize PostgreSQL
    try:
        init_db()
        print(f"✅ PostgreSQL connected")
    except Exception as e:
        print(f"⚠️  PostgreSQL warning: {str(e)}")
    
    yield
    
    print("✓ Shutdown complete")


app = FastAPI(
    title="LLM Inference Engine with Embedding-Based Decision Agent",
    version="2.0.0",
    description="Intelligent model selection using similarity search, elimination filters, and performance scoring",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

app.include_router(router, tags=["inference"])
app.include_router(model_object_router, tags=["Model Objects"])
app.include_router(model_registration_router, tags=["Model Registration"])


@app.get("/")
async def root():
    return RedirectResponse(url="/login")


@app.get("/home")
async def home():
    static_file = Path(__file__).parent / "static" / "index.html"
    if static_file.exists():
        return FileResponse(static_file)
    return {
        "status": "running",
        "service": "LLM Inference Engine",
        "feature": "Feature-1: Model Selection"
    }


@app.get("/login")
async def login_page():
    login_file = Path(__file__).parent / "static" / "User_Login" / "login.html"
    if login_file.exists():
        return FileResponse(login_file)
    return {"error": "Login page not found"}


@app.get("/users.json")
async def get_users():
    users_file = Path(__file__).parent / "static" / "User_Login" / "users.json"
    if users_file.exists():
        return FileResponse(users_file)
    return {"error": "Users file not found"}


@app.get("/health")
async def health():
    return {
        "status": "running",
        "service": "LLM Inference Engine",
        "feature": "Feature-1: Model Selection"
    }


if __name__ == "__main__":
    import uvicorn
    import logging
    
    # Suppress httpx HTTP request logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    
    # Custom log filter to hide favicon.ico 404 errors
    class FaviconFilter(logging.Filter):
        def filter(self, record):
            return "favicon.ico" not in record.getMessage()
    
    uvicorn_access = logging.getLogger("uvicorn.access")
    uvicorn_access.addFilter(FaviconFilter())
    
    uvicorn.run(app, host="127.0.0.1", port=8000)

