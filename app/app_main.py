from fastapi import FastAPI

from app.api.route import router
from app.config import get_settings

settings = get_settings()
__version__ = "0.0.1"

app = FastAPI(title=settings.app_name)
app.include_router(router, prefix="/api/v1")


@app.get("/health")
def health_check():
    return {"Status": "OK", "service": settings.app_name}
