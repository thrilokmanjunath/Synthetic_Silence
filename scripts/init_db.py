import os
import sys
from sqlalchemy import create_engine
from database.models import Base

# Add workspace to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def get_database_url() -> str:
    # Use environment variable if present, fallback to local SQLite for unit testing
    default_url = "sqlite:///synthetic_silence.db"
    url = os.environ.get("DATABASE_URL", default_url)
    # Check if we need to convert postgres:// to postgresql:// (common in some platforms)
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url

def init_db(database_url: str = None) -> bool:
    if database_url is None:
        database_url = get_database_url()
        
    print(f"Connecting to database: {database_url.split('@')[-1] if '@' in database_url else database_url}")
    
    try:
        engine = create_engine(database_url, echo=False)
        Base.metadata.create_all(bind=engine)
        print("Database initialized successfully: all tables created.")
        return True
    except Exception as e:
        print(f"Error initializing database: {e}", file=sys.stderr)
        return False

if __name__ == "__main__":
    init_db()
