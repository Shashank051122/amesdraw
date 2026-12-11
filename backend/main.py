"""Flask application factory and entry point for AmesDraw."""

from __future__ import annotations

from flask import Flask, send_from_directory

from backend.api import register_api
from backend.config import Settings
from backend.llm.router import LLMRouter
from backend.ml.inference import AmesPredictor
from backend.services.report_service import ReportService
from backend.utils.logging import configure_logging
from backend.utils.ratelimit import RateLimiter


def create_app(settings: Settings | None = None) -> Flask:
    """Create and configure the AmesDraw Flask application."""
    cfg = settings or Settings.from_env()
    configure_logging(cfg.log_level)

    app = Flask(
        __name__,
        static_folder=str(cfg.frontend_dir),
        static_url_path="/static",
    )
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_body_bytes

    app.extensions["settings"] = cfg
    app.extensions["ollama_client"] = LLMRouter(cfg)
    app.extensions["predictor"] = AmesPredictor(cfg.models_dir)
    app.extensions["report_service"] = ReportService(cfg.templates_dir)
    app.extensions["rate_limiter"] = RateLimiter(max_requests=cfg.rate_limit_per_min, window_seconds=60)

    register_api(app)

    @app.get("/")
    def index():
        return send_from_directory(cfg.frontend_dir, "index.html")

    return app


def main() -> None:
    """Run the development server directly."""
    cfg = Settings.from_env()
    app = create_app(cfg)
    print(f"AmesDraw running at http://{cfg.host}:{cfg.port}")
    app.run(host=cfg.host, port=cfg.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
