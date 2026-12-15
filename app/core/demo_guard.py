"""
Protects a public demo so strangers cannot burn your free API quota or write to your index.

Enable by setting environment variables (Hugging Face Space -> Settings -> Variables):
    DEMO_MODE=true
    DEMO_MAX_REQUESTS_PER_HOUR=20          (per visitor, default 20)
    DEMO_BLOCKED_PATHS=/api/ingest         (POST paths to disable; matched anywhere in the path)

Wire it up in app/main.py, right after `app = FastAPI(...)`:
    from app.core.demo_guard import DemoGuardMiddleware
    app.add_middleware(DemoGuardMiddleware)

With DEMO_MODE unset, it does nothing, so local development is unchanged.
"""
import os
import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


class DemoGuardMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.enabled = os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
        self.limit = int(os.getenv("DEMO_MAX_REQUESTS_PER_HOUR", "20"))
        raw = os.getenv("DEMO_BLOCKED_PATHS", "/ingest,/upload")
        self.blocked = [p.strip().lower() for p in raw.split(",") if p.strip()]
        self.hits = defaultdict(deque)

    async def dispatch(self, request, call_next):
        if not self.enabled or request.method != "POST":
            return await call_next(request)

        path = request.url.path.lower()
        if any(p in path for p in self.blocked):
            return JSONResponse(
                {"detail": "Document upload is disabled in the public demo."}, status_code=403
            )

        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        visitor = forwarded or (request.client.host if request.client else "unknown")
        now = time.time()
        recent = self.hits[visitor]
        while recent and now - recent[0] > 3600:
            recent.popleft()
        if len(recent) >= self.limit:
            return JSONResponse(
                {"detail": f"Demo limit reached ({self.limit} questions per hour). Please try again later."},
                status_code=429,
            )
        recent.append(now)
        return await call_next(request)