from configs.env_helpers import env_str

ACTIVE_MODEL = str(env_str("ACTIVE_MODEL", "lgbm_swing_1h"))

DB_PATH = str(env_str("DB_PATH", "./data"))
SIMULATION_DB_PATH = DB_PATH

EXECUTION_DB_PATH = env_str("EXECUTION_DB_PATH")
EXECUTION_DB_TYPE = str(env_str("EXECUTION_DB_TYPE", "sqlite")).lower()
SUPABASE_URL = env_str("SUPABASE_URL", "https://jjuatlyxubeglxkrpaji.supabase.co")
SUPABASE_KEY = env_str("SUPABASE_KEY") or env_str("SUPABASE_SERVICE_KEY")
