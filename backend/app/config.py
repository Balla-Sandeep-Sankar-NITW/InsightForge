"""Central configuration. Everything is overridable through environment variables or a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "groq"          # groq | ollama | none
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    ollama_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    llm_min_interval: float = 2.1

    # --- database: Neon PostgreSQL connection string (leave empty to use a local SQLite file) ---
    database_url: str = ""               # e.g. postgresql://user:pass@ep-xxx.region.aws.neon.tech/neondb?sslmode=require
    db_pool_size: int = 5
    db_max_overflow: int = 5

    data_dir: Path = Path("./data")
    max_upload_mb: int = 50
    train_workers: int = 2
    mlflow_enabled: bool = True
    # --- sign-in (email one-time codes sent through Brevo) ---
    auth_enabled: bool = True
    secret_key: str = ""                  # signs nothing sensitive in the clear; used to hash codes. Auto-generated if empty.
    brevo_api_key: str = ""
    brevo_sender_email: str = ""
    brevo_sender_name: str = "InsightForge"
    auth_dev_mode: bool = True            # only honoured when no Brevo key is set: the code is shown in the API response and server log
    otp_ttl_minutes: int = 10
    auth_email_code_login: bool = True   # keep 'email me a sign-in code' next to passwords; set false so email is only used for password resets
    password_min_length: int = 8
    signup_verify_email: bool = True     # new accounts must confirm their address with an emailed code (one email per sign-up); false = create the account straight away
    session_days: int = 30
    allowed_email_domains: str = ""       # optional, comma separated, e.g. "mycompany.com"
    max_datasets_per_user: int = 100
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def root(self) -> Path:
        p = self.data_dir.resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def datasets_dir(self) -> Path:
        p = self.root / "datasets"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def models_dir(self) -> Path:
        p = self.root / "models"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def reports_dir(self) -> Path:
        p = self.root / "reports"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def db_path(self) -> Path:
        return self.root / "insightforge.sqlite3"

    @property
    def sqlalchemy_url(self) -> str:
        """DATABASE_URL normalised for SQLAlchemy + psycopg2; SQLite file when it is empty."""
        url = self.database_url.strip()
        if not url:
            return f"sqlite:///{self.db_path.as_posix()}"
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://"):]
        if url.startswith("postgresql://"):
            url = "postgresql+psycopg2://" + url[len("postgresql://"):]
        return url

    @property
    def libpq_url(self) -> str:
        """The same database as a plain postgresql:// URL (what psycopg expects), or '' when running on SQLite."""
        u = self.sqlalchemy_url
        return "" if u.startswith("sqlite") else u.replace("postgresql+psycopg2://", "postgresql://", 1)

    @property
    def checkpoint_path(self) -> Path:
        return self.db_path          # agent checkpoints share the one SQLite file (or the one Postgres database)

    @property
    def mlflow_uri(self) -> str:
        return self.sqlalchemy_url   # experiment tracking shares it too

    @property
    def secret(self) -> str:
        if self.secret_key:
            return self.secret_key
        if self.database_url.strip():  # no persistent disk needed: derive a stable key from the database the app already depends on
            import hashlib
            return hashlib.sha256(("insightforge-secret:" + self.database_url.strip()).encode()).hexdigest()
        f = self.root / ".secret"
        if not f.exists():
            import secrets
            f.write_text(secrets.token_hex(32))
        return f.read_text().strip()

    @property
    def brevo_ready(self) -> bool:
        return bool(self.brevo_api_key.strip() and self.brevo_sender_email.strip())

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
